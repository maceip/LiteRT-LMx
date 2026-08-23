// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Benchmarks the product feature LiteRT-LMx adds: deterministic durable
// memory. One LiteRT-LM Engine remains resident for the complete run. Every
// measured DPM turn is paired with a direct execution of the exact physical
// prefill request captured at the DPM-to-Engine boundary. The paired
// difference therefore excludes model initialization and identical model
// work, while retaining reduction, authenticated catalog, durable log, and
// receipt publication in the DPM arm.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "absl/base/log_severity.h"     // from @com_google_absl
#include "absl/flags/flag.h"            // from @com_google_absl
#include "absl/flags/parse.h"           // from @com_google_absl
#include "absl/log/globals.h"           // from @com_google_absl
#include "absl/status/status.h"         // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"       // from @com_google_absl
#include "absl/strings/str_cat.h"       // from @com_google_absl
#include "absl/strings/string_view.h"   // from @com_google_absl
#include "nlohmann/json.hpp"            // from @nlohmann_json
#include "runtime/dpm/canonical_replay_catalog.h"
#include "runtime/dpm/deterministic_dpm_fact_map_projector.h"
#include "runtime/dpm/dpm_agent_replay_runtime.h"
#include "runtime/dpm/dpm_engine.h"
#include "runtime/dpm/dpm_fact_map.h"
#include "runtime/dpm/engine_dpm_agent.h"
#include "runtime/dpm/filesystem_dpm_event_log.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_factory.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/platform/hash/sha256_hasher.h"
#include "runtime/platform/runtime_artifact_identity.h"

ABSL_FLAG(std::string, model_path, "",
          "Path to the unchanged published Gemma 4 .litertlm artifact.");
ABSL_FLAG(std::string, storage_root, "",
          "Existing empty private directory used for benchmark lineages.");
ABSL_FLAG(std::string, output, "",
          "Path for the complete machine-readable JSON receipt.");
ABSL_FLAG(std::string, backend, "cpu",
          "Standard LiteRT-LM model-inference backend.");
ABSL_FLAG(std::string, runtime_library_dir, "",
          "Optional standard LiteRT accelerator-library directory.");
ABSL_FLAG(int, num_cpu_threads, 4, "LiteRT CPU worker count.");
ABSL_FLAG(bool, enable_ynnpack, false,
          "Delegate supported CPU operations to YNNPACK.");
ABSL_FLAG(int, max_output_tokens, 16,
          "Maximum deterministic tokens for each memory turn.");
ABSL_FLAG(double, duration_seconds, 600.0,
          "Target resident-engine DPM/direct measurement window in seconds.");
ABSL_FLAG(bool, quick_smoke, false,
          "Run one minimal cell from every sweep instead of the full suite.");

namespace litert::lm {
namespace {

using Clock = std::chrono::steady_clock;

constexpr absl::string_view kExpectedGemma4Sha256 =
    "181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c";
constexpr uint64_t kExpectedGemma4Size = 2588147712;
constexpr absl::string_view kCatalogKey = "dpm-memory-benchmark-key-00000000";
constexpr absl::string_view kCatalogKeyId = "dpm-memory-benchmark-key";
constexpr absl::string_view kLogId = "dpm-memory-benchmark-log";
constexpr absl::string_view kCaseId = "dpm-memory-benchmark-case";
constexpr absl::string_view kImplementationProfile =
    "LITERT_LMX_DPM_MEMORY_BENCHMARK_IMAGE_V1";
constexpr int kReducerRepetitions = 100;
constexpr int64_t kTimestampBase = 1'800'000'000'000'000;
constexpr absl::string_view kAnchorId = "benchmark.anchor";
constexpr absl::string_view kAnchorValue = "Ada Lovelace";
constexpr absl::string_view kRecallPrompt =
    "What is the value of benchmark.anchor in MEMORY? Answer with only the "
    "value.";

void DPMMemoryBenchmarkImageAnchor() {}

double Milliseconds(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

Hash256 Digest(absl::string_view bytes) {
  Sha256Hasher hasher;
  hasher.Update(bytes);
  return hasher.Finalize();
}

absl::StatusOr<Hash256> HashFile(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream.is_open()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unable to open file for SHA-256: ", path.string()));
  }
  Sha256Hasher hasher;
  std::vector<char> buffer(8 * 1024 * 1024);
  while (stream) {
    stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const std::streamsize count = stream.gcount();
    if (count > 0) {
      hasher.Update(
          absl::string_view(buffer.data(), static_cast<size_t>(count)));
    }
  }
  if (!stream.eof() || stream.bad()) {
    return absl::DataLossError(
        absl::StrCat("Unable to hash complete file: ", path.string()));
  }
  return hasher.Finalize();
}

absl::Status EnsurePrivateDirectory(const std::filesystem::path& path,
                                    bool require_empty) {
  std::error_code error;
  if (!std::filesystem::exists(path, error)) {
    if (error || !std::filesystem::create_directories(path, error) || error) {
      return absl::InternalError(
          absl::StrCat("Unable to create benchmark directory: ", path.string(),
                       ": ", error.message()));
    }
  }
  if (error || !std::filesystem::is_directory(path)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Benchmark path is not a directory: ", path.string()));
  }
  std::filesystem::permissions(path, std::filesystem::perms::owner_all,
                               std::filesystem::perm_options::replace, error);
  if (error) {
    return absl::PermissionDeniedError(absl::StrCat(
        "Unable to make benchmark directory private: ", path.string(), ": ",
        error.message()));
  }
  if (require_empty && !std::filesystem::is_empty(path, error)) {
    if (error) {
      return absl::InternalError(absl::StrCat(
          "Unable to inspect benchmark directory: ", error.message()));
    }
    return absl::FailedPreconditionError(
        "--storage_root must be empty so benchmark lineages cannot collide.");
  }
  return absl::OkStatus();
}

absl::StatusOr<Hash256> MeasureBenchmarkImplementation() {
  auto anchor_function = &DPMMemoryBenchmarkImageAnchor;
  uintptr_t code_anchor = 0;
  static_assert(sizeof(anchor_function) == sizeof(code_anchor));
  std::memcpy(&code_anchor, &anchor_function, sizeof(code_anchor));
  if (code_anchor == 0) {
    return absl::FailedPreconditionError(
        "Memory benchmark composition image has no live code anchor.");
  }
  return MeasureLoadedRuntimeArtifactForReproducibility(
      SessionHandoffRuntimeProfile{
          .runtime_class = SessionHandoffRuntimeClass::kLiteRtCpu,
          .canonical_profile = std::string(kImplementationProfile),
          .runtime_code_anchor = code_anchor,
      });
}

std::string FactId(int index) {
  std::ostringstream output;
  output << "fact." << std::setfill('0') << std::setw(3) << index;
  return output.str();
}

std::string FactValue(int index) {
  std::ostringstream output;
  output << "memory-value-" << std::setfill('0') << std::setw(3) << index;
  return output.str();
}

struct FactAssignment {
  std::string id;
  std::string value;
};

std::string BuildTypedFactPayload(
    const std::vector<FactAssignment>& assignments, uint64_t source_event) {
  nlohmann::ordered_json facts = nlohmann::ordered_json::array();
  for (const FactAssignment& assignment : assignments) {
    nlohmann::ordered_json fact = nlohmann::ordered_json::object();
    fact["id"] = assignment.id;
    fact["value"] = assignment.value;
    fact["source_event"] = source_event;
    fact["valid_from"] = source_event;
    fact["retracted_at"] = nullptr;
    fact["prev"] = nullptr;
    facts.push_back(std::move(fact));
  }
  nlohmann::ordered_json delta = nlohmann::ordered_json::object();
  delta["schema_id"] = kDPMToolDeltaSchemaId;
  delta["facts"] = std::move(facts);
  delta["retract"] = nlohmann::ordered_json::array();
  return delta.dump();
}

std::string TrimAsciiWhitespace(std::string value) {
  while (!value.empty() && (value.back() == ' ' || value.back() == '\n' ||
                            value.back() == '\r' || value.back() == '\t')) {
    value.pop_back();
  }
  size_t start = 0;
  while (start < value.size() &&
         (value[start] == ' ' || value[start] == '\n' || value[start] == '\r' ||
          value[start] == '\t')) {
    ++start;
  }
  return value.substr(start);
}

bool SamePrefillChunk(const DPMAgentGenerationRequest::PrefillChunk& lhs,
                      const DPMAgentGenerationRequest::PrefillChunk& rhs) {
  return lhs.encoding == rhs.encoding && lhs.text == rhs.text &&
         lhs.token_ids == rhs.token_ids;
}

bool SameGenerationRequest(const DPMAgentGenerationRequest& lhs,
                           const DPMAgentGenerationRequest& rhs) {
  if (lhs.logical_agent_request_hash != rhs.logical_agent_request_hash ||
      lhs.restore_checkpoint_id != rhs.restore_checkpoint_id ||
      lhs.restored_state_witness != rhs.restored_state_witness ||
      lhs.capsule_restore_operation.has_value() !=
          rhs.capsule_restore_operation.has_value() ||
      lhs.max_output_tokens != rhs.max_output_tokens ||
      lhs.canonical_prefill_chunks.size() !=
          rhs.canonical_prefill_chunks.size()) {
    return false;
  }
  // This benchmark disables capsules. Comparing their presence above keeps a
  // future accidental restore from being mislabeled as the same request.
  if (lhs.capsule_restore_operation.has_value()) return false;
  for (size_t index = 0; index < lhs.canonical_prefill_chunks.size(); ++index) {
    if (!SamePrefillChunk(lhs.canonical_prefill_chunks[index],
                          rhs.canonical_prefill_chunks[index])) {
      return false;
    }
  }
  return true;
}

struct CapturedGeneration {
  DPMAgentGenerationRequest request;
  double session_create_ms = 0.0;
  double model_generate_ms = 0.0;
  int session_create_calls = 0;
  int generate_calls = 0;
};

class RecordingDPMAgentRuntime final : public DPMAgentRuntime {
 public:
  explicit RecordingDPMAgentRuntime(EngineDPMAgentRuntime* delegate)
      : delegate_(delegate) {}

  const Hash256& GetModelArtifactHash() const override {
    return delegate_->GetModelArtifactHash();
  }

  std::optional<SessionHandoffIdentity> GetQualifiedBackendIdentity()
      const override {
    return delegate_->GetQualifiedBackendIdentity();
  }

  absl::Status ValidateSupport() const override {
    return delegate_->ValidateSupport();
  }

  bool HasDeterministicCpuTokenSelection() const override {
    return delegate_->HasDeterministicCpuTokenSelection();
  }

  absl::Status ValidateSessionHandoffSupport() const override {
    return delegate_->ValidateSessionHandoffSupport();
  }

  absl::StatusOr<std::optional<AuthenticatedCapsuleRestoreAdmission>>
  GetAuthenticatedCapsuleRestoreAdmission() const override {
    return delegate_->GetAuthenticatedCapsuleRestoreAdmission();
  }

  absl::StatusOr<std::unique_ptr<Engine::Session>> CreateSession() override {
    const Clock::time_point start = Clock::now();
    absl::StatusOr<std::unique_ptr<Engine::Session>> result =
        delegate_->CreateSession();
    captured_.session_create_ms += Milliseconds(start, Clock::now());
    ++captured_.session_create_calls;
    return result;
  }

  absl::StatusOr<DPMAgentGenerationOutcome> Generate(
      Engine::Session* session,
      const DPMAgentGenerationRequest& request) override {
    captured_.request = request;
    const Clock::time_point start = Clock::now();
    absl::StatusOr<DPMAgentGenerationOutcome> result =
        delegate_->Generate(session, request);
    captured_.model_generate_ms += Milliseconds(start, Clock::now());
    ++captured_.generate_calls;
    return result;
  }

  void Reset() { captured_ = CapturedGeneration{}; }

  const CapturedGeneration& captured() const { return captured_; }

 private:
  EngineDPMAgentRuntime* const delegate_;
  CapturedGeneration captured_;
};

struct DirectExecution {
  DPMAgentGenerationOutcome outcome;
  double total_ms = 0.0;
  double session_create_ms = 0.0;
  double model_generate_ms = 0.0;
};

absl::StatusOr<DirectExecution> RunDirect(
    EngineDPMAgentRuntime* runtime, const DPMAgentGenerationRequest& request) {
  const Clock::time_point total_start = Clock::now();
  const Clock::time_point session_start = Clock::now();
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Engine::Session> session,
                        runtime->CreateSession());
  const Clock::time_point session_end = Clock::now();
  const Clock::time_point generate_start = Clock::now();
  ABSL_ASSIGN_OR_RETURN(DPMAgentGenerationOutcome outcome,
                        runtime->Generate(session.get(), request));
  const Clock::time_point generate_end = Clock::now();
  return DirectExecution{
      .outcome = std::move(outcome),
      .total_ms = Milliseconds(total_start, generate_end),
      .session_create_ms = Milliseconds(session_start, session_end),
      .model_generate_ms = Milliseconds(generate_start, generate_end),
  };
}

DPMAgentGenerationRequest PlainRequest(absl::string_view prompt,
                                       int max_output_tokens) {
  DPMAgentGenerationRequest request;
  request.canonical_prefill_chunks.push_back(
      DPMAgentGenerationRequest::PrefillChunk{
          .encoding =
              DPMAgentGenerationRequest::PrefillChunk::Encoding::kUtf8Text,
          .text = std::string(prompt),
      });
  request.logical_agent_request_hash =
      Digest(absl::StrCat("DPM_MEMORY_BENCHMARK_PLAIN\0", prompt));
  request.max_output_tokens = max_output_tokens;
  return request;
}

struct TurnExecution {
  DPMTurnResult result;
  CapturedGeneration captured;
  double total_ms = 0.0;
};

struct MemoryContext {
  std::filesystem::path root;
  std::unique_ptr<FilesystemDPMEventLog> log;
  std::unique_ptr<LocalFilesystemCanonicalWinnerReplayCatalog> catalog;
  std::unique_ptr<RecordingDPMAgentRuntime> recording_runtime;
  std::unique_ptr<CanonicalWinnerDPMAgentRuntime> agent_runtime;
  std::unique_ptr<DeterministicDPMFactMapProjector> projector;
  std::unique_ptr<DPMEngine> engine;

  ~MemoryContext() {
    engine.reset();
    projector.reset();
    agent_runtime.reset();
    recording_runtime.reset();
    catalog.reset();
    log.reset();
    std::error_code error;
    std::filesystem::remove_all(root, error);
  }
};

absl::StatusOr<std::unique_ptr<MemoryContext>> CreateMemoryContext(
    const std::filesystem::path& root, EngineDPMAgentRuntime* inference,
    const Hash256& implementation_hash, int max_output_tokens) {
  if (std::filesystem::exists(root)) {
    return absl::AlreadyExistsError(
        absl::StrCat("Benchmark lineage already exists: ", root.string()));
  }
  ABSL_RETURN_IF_ERROR(EnsurePrivateDirectory(root / "log", false));
  ABSL_RETURN_IF_ERROR(EnsurePrivateDirectory(root / "catalog", false));

  auto context = std::make_unique<MemoryContext>();
  context->root = root;
  ABSL_ASSIGN_OR_RETURN(context->log, FilesystemDPMEventLog::Create(
                                          root / "log", std::string(kLogId),
                                          std::string(kCaseId)));
  ABSL_ASSIGN_OR_RETURN(context->catalog,
                        LocalFilesystemCanonicalWinnerReplayCatalog::Create(
                            root / "catalog",
                            CanonicalReplayAuthentication{
                                .key_id = std::string(kCatalogKeyId),
                                .authentication_key = std::string(kCatalogKey),
                            },
                            DPMReplayMode::kCanonicalWinnerReplay));
  context->recording_runtime =
      std::make_unique<RecordingDPMAgentRuntime>(inference);
  ABSL_ASSIGN_OR_RETURN(
      context->agent_runtime,
      CanonicalWinnerDPMAgentRuntime::Create(context->recording_runtime.get(),
                                             context->catalog.get()));
  ABSL_ASSIGN_OR_RETURN(
      context->projector,
      DeterministicDPMFactMapProjector::Create(
          context->log.get(), context->catalog.get(),
          inference->GetModelArtifactHash(),
          DeterministicDPMFactMapProjectorConfig{
              .implementation_artifact_hash = implementation_hash,
              .replay_token_bound = static_cast<uint32_t>(max_output_tokens),
          }));
  context->engine = std::make_unique<DPMEngine>(
      context->log.get(), context->projector.get(),
      context->agent_runtime.get(), /*checkpoint_repository=*/nullptr,
      DPMEngineConfig{.max_decision_tokens = max_output_tokens});
  ABSL_RETURN_IF_ERROR(context->engine->ValidateConfiguration());
  return context;
}

absl::StatusOr<TurnExecution> RunDPMTurn(MemoryContext* context,
                                         const DPMTurnRequest& request) {
  context->recording_runtime->Reset();
  const Clock::time_point start = Clock::now();
  ABSL_ASSIGN_OR_RETURN(DPMTurnResult result,
                        context->engine->RunTurn(request));
  const double total_ms = Milliseconds(start, Clock::now());
  const CapturedGeneration captured = context->recording_runtime->captured();
  if (captured.session_create_calls != 1 || captured.generate_calls != 1 ||
      captured.request.canonical_prefill_chunks.empty()) {
    return absl::FailedPreconditionError(
        "A measured DPM turn did not execute exactly one live model request.");
  }
  return TurnExecution{
      .result = std::move(result),
      .captured = captured,
      .total_ms = total_ms,
  };
}

absl::Status ValidateParity(const TurnExecution& dpm,
                            const DirectExecution& direct) {
  if (dpm.result.decision_output != direct.outcome.decision_output ||
      dpm.result.decision_token_ids != direct.outcome.decision_token_ids) {
    return absl::DataLossError(
        "DPM and direct identical-request executions returned different "
        "output bytes or exact processed token IDs.");
  }
  return absl::OkStatus();
}

struct RecoveryExecution {
  double total_ms = 0.0;
  DPMTurnResult result;
};

absl::StatusOr<RecoveryExecution> RecoverCommittedTurn(
    const std::filesystem::path& log_root, const DPMTurnRequest& request,
    const DPMTurnResult& expected) {
  const Clock::time_point start = Clock::now();
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<FilesystemDPMEventLog> reopened,
      FilesystemDPMEventLog::Create(log_root, std::string(kLogId),
                                    std::string(kCaseId)));
  DPMEngine recovery(reopened.get(), /*projection_provider=*/nullptr,
                     /*agent_runtime=*/nullptr,
                     /*checkpoint_repository=*/nullptr, DPMEngineConfig{});
  ABSL_ASSIGN_OR_RETURN(DPMTurnResult result, recovery.RunTurn(request));
  const double total_ms = Milliseconds(start, Clock::now());
  if (!result.recovered_committed_turn ||
      result.projected_memory != expected.projected_memory ||
      result.decision_output != expected.decision_output ||
      result.decision_token_ids != expected.decision_token_ids) {
    return absl::DataLossError(
        "Model-free recovery did not reproduce the committed memory turn.");
  }
  return RecoveryExecution{.total_ms = total_ms, .result = std::move(result)};
}

struct ReducerExecution {
  double mean_microseconds = 0.0;
  std::string canonical_memory;
};

absl::StatusOr<ReducerExecution> BenchmarkReducer(
    const DPMLogSnapshot& snapshot, absl::string_view expected_memory) {
  std::string output;
  const Clock::time_point start = Clock::now();
  for (int iteration = 0; iteration < kReducerRepetitions; ++iteration) {
    ABSL_ASSIGN_OR_RETURN(
        DPMFactMapProjectionFold fold,
        FoldDeterministicDPMEvents(EmptyDPMFactMap(), snapshot,
                                   /*range_start=*/0,
                                   /*range_end=*/snapshot.events.size(),
                                   DPMFactMapLimits{}));
    const std::string empty_delta = EmptyDPMFactMap();
    const std::optional<absl::string_view> model_delta =
        fold.llm_event_indices.empty()
            ? std::nullopt
            : std::optional<absl::string_view>(empty_delta);
    ABSL_ASSIGN_OR_RETURN(output, FinalizeDPMFactMapProjection(
                                      fold, model_delta, snapshot.events.size(),
                                      DPMFactMapLimits{}));
  }
  const double total_us =
      std::chrono::duration<double, std::micro>(Clock::now() - start).count();
  if (output != expected_memory) {
    return absl::DataLossError(
        "Cold full-log reducer did not reproduce committed projected memory.");
  }
  return ReducerExecution{
      .mean_microseconds = total_us / kReducerRepetitions,
      .canonical_memory = std::move(output),
  };
}

size_t TextBytes(const DPMAgentGenerationRequest& request) {
  size_t total = 0;
  for (const auto& chunk : request.canonical_prefill_chunks) {
    total += chunk.text.size();
  }
  return total;
}

size_t ExactTokenCount(const DPMAgentGenerationRequest& request) {
  size_t total = 0;
  for (const auto& chunk : request.canonical_prefill_chunks) {
    total += chunk.token_ids.size();
  }
  return total;
}

absl::StatusOr<std::string> CurrentCanonicalInput(
    const DPMAgentGenerationRequest& request) {
  if (request.canonical_prefill_chunks.empty()) {
    return absl::DataLossError("Captured request has no canonical input.");
  }
  const DPMAgentGenerationRequest::PrefillChunk& current =
      request.canonical_prefill_chunks.back();
  if (current.encoding !=
          DPMAgentGenerationRequest::PrefillChunk::Encoding::kUtf8Text ||
      current.text.empty() || !current.token_ids.empty()) {
    return absl::DataLossError(
        "Captured current DPM input is not one nonempty UTF-8 text chunk.");
  }
  return current.text;
}

absl::StatusOr<uint64_t> DirectoryBytes(const std::filesystem::path& root) {
  std::error_code error;
  uint64_t bytes = 0;
  for (std::filesystem::recursive_directory_iterator iterator(root, error), end;
       iterator != end; iterator.increment(error)) {
    if (error) {
      return absl::InternalError(absl::StrCat(
          "Unable to inspect durable DPM bytes: ", error.message()));
    }
    if (!iterator->is_regular_file(error)) {
      if (error) {
        return absl::InternalError(absl::StrCat(
            "Unable to inspect durable DPM entry: ", error.message()));
      }
      continue;
    }
    const uintmax_t size = iterator->file_size(error);
    if (error || size > (std::numeric_limits<uint64_t>::max)() - bytes) {
      return absl::ResourceExhaustedError(
          "Durable DPM byte accounting overflowed or failed.");
    }
    bytes += static_cast<uint64_t>(size);
  }
  if (error) {
    return absl::InternalError(absl::StrCat(
        "Unable to enumerate durable DPM bytes: ", error.message()));
  }
  return bytes;
}

struct TurnDefinition {
  std::string id;
  std::string operation_id;
  std::string operation;
  std::vector<FactAssignment> facts;
  std::string prompt;
  std::optional<std::string> measure_cell_id;
  int axis_value = 0;
  bool require_anchor_recall = false;
};

struct ScenarioDefinition {
  std::string id;
  std::string sweep;
  std::string axis_name;
  std::vector<TurnDefinition> turns;
};

struct CalibratedTurn {
  DPMAgentGenerationRequest request;
  std::string canonical_input;
  std::string decision_output;
  std::vector<int> decision_token_ids;
  Hash256 projected_memory_hash;
  size_t projected_memory_bytes = 0;
  size_t model_visible_memory_bytes = 0;
};

absl::StatusOr<std::vector<ScenarioDefinition>> BuildScenarios(bool quick) {
  std::vector<ScenarioDefinition> scenarios;

  // Journey one holds structured memory fixed and lets ordinary conversation
  // history grow. The two checkpoints answer the visceral question: how much
  // slower is recall now than immediately after remembering the fact?
  const std::vector<int> history_checkpoints =
      quick ? std::vector<int>{1} : std::vector<int>{1, 8};
  ScenarioDefinition history{
      .id = "fixed-memory-history",
      .sweep = "fixed_memory_growing_history",
      .axis_name = "prior_committed_turns",
  };
  history.turns.push_back(TurnDefinition{
      .id = "remember",
      .operation_id = "history-remember",
      .operation = "remember_fact",
      .facts = {{std::string(kAnchorId), std::string(kAnchorValue)}},
  });
  for (int prior_turns = 1; prior_turns <= history_checkpoints.back();
       ++prior_turns) {
    const bool measured =
        std::find(history_checkpoints.begin(), history_checkpoints.end(),
                  prior_turns) != history_checkpoints.end();
    history.turns.push_back(TurnDefinition{
        .id = absl::StrCat("recall-", prior_turns),
        .operation_id = absl::StrCat("history-recall-", prior_turns),
        .operation = "recall_fixed_memory",
        .prompt = std::string(kRecallPrompt),
        .measure_cell_id =
            measured ? std::optional<std::string>(absl::StrCat(
                           "fixed-memory/recall-after-", prior_turns, "-turns"))
                     : std::nullopt,
        .axis_value = prior_turns,
        .require_anchor_recall = true,
    });
  }
  scenarios.push_back(std::move(history));

  // Journey two is the normal product story: remember useful facts over time
  // and recall the original fact immediately and again after memory has grown.
  const std::vector<int> fact_checkpoints =
      quick ? std::vector<int>{1} : std::vector<int>{1, 8};
  ScenarioDefinition growing{
      .id = "growing-memory",
      .sweep = "growing_structured_memory",
      .axis_name = "fact_count",
  };
  for (int fact_count = 1; fact_count <= fact_checkpoints.back();
       ++fact_count) {
    const bool measured =
        std::find(fact_checkpoints.begin(), fact_checkpoints.end(),
                  fact_count) != fact_checkpoints.end();
    std::vector<FactAssignment> facts;
    if (fact_count == 1) {
      facts.push_back({std::string(kAnchorId), std::string(kAnchorValue)});
    } else {
      facts.push_back({absl::StrCat("memory.", FactId(fact_count - 1)),
                       FactValue(fact_count - 1)});
    }
    growing.turns.push_back(TurnDefinition{
        .id = absl::StrCat("remember-", fact_count),
        .operation_id = absl::StrCat("growing-remember-", fact_count),
        .operation = "remember_fact",
        .facts = std::move(facts),
        .measure_cell_id =
            measured ? std::optional<std::string>(absl::StrCat(
                           "growing-memory/remember-", fact_count, "-facts"))
                     : std::nullopt,
        .axis_value = fact_count,
    });
    if (measured) {
      growing.turns.push_back(TurnDefinition{
          .id = absl::StrCat("recall-", fact_count),
          .operation_id = absl::StrCat("growing-recall-", fact_count),
          .operation = "recall_growing_memory",
          .prompt = std::string(kRecallPrompt),
          .measure_cell_id =
              absl::StrCat("growing-memory/recall-", fact_count, "-facts"),
          .axis_value = fact_count,
          .require_anchor_recall = true,
      });
    }
  }
  scenarios.push_back(std::move(growing));
  return scenarios;
}

double Percentile(std::vector<double> values, double quantile) {
  std::sort(values.begin(), values.end());
  if (values.size() == 1) return values.front();
  const double position = quantile * static_cast<double>(values.size() - 1);
  const size_t lower = static_cast<size_t>(std::floor(position));
  const size_t upper = static_cast<size_t>(std::ceil(position));
  const double fraction = position - static_cast<double>(lower);
  return values[lower] + (values[upper] - values[lower]) * fraction;
}

nlohmann::ordered_json Summary(const std::vector<double>& values) {
  if (values.empty()) return nullptr;
  double sum = 0.0;
  for (double value : values) sum += value;
  const double mean = sum / static_cast<double>(values.size());
  double variance = 0.0;
  for (double value : values) {
    const double difference = value - mean;
    variance += difference * difference;
  }
  variance /= static_cast<double>(values.size());
  return {
      {"samples", values.size()},
      {"minimum", *std::min_element(values.begin(), values.end())},
      {"median", Percentile(values, 0.5)},
      {"mean", mean},
      {"p95", Percentile(values, 0.95)},
      {"maximum", *std::max_element(values.begin(), values.end())},
      {"population_stddev", std::sqrt(variance)},
  };
}

void AddMetric(
    std::map<std::string, std::map<std::string, std::vector<double>>>* data,
    absl::string_view cell_id, absl::string_view name, double value) {
  (*data)[std::string(cell_id)][std::string(name)].push_back(value);
}

absl::StatusOr<std::unique_ptr<Engine>> CreateEngine(
    const std::filesystem::path& model_path, Backend backend,
    absl::string_view runtime_library_dir, int num_cpu_threads,
    bool enable_ynnpack) {
  ABSL_ASSIGN_OR_RETURN(ModelAssets assets,
                        ModelAssets::Create(model_path.string()));
  ABSL_ASSIGN_OR_RETURN(
      EngineSettings settings,
      EngineSettings::CreateDefault(std::move(assets), backend));
  auto& executor = settings.GetMutableMainExecutorSettings();
  executor.SetCacheDir(":nocache");
  executor.SetDisableWeightCache(true);
  executor.SetDisableProgramCache(true);
  if (!runtime_library_dir.empty()) {
    executor.SetLitertRuntimeLibDir(std::string(runtime_library_dir));
  }
  if (backend == Backend::CPU) {
    ABSL_ASSIGN_OR_RETURN(CpuConfig cpu,
                          executor.MutableBackendConfig<CpuConfig>());
    cpu.number_of_threads = num_cpu_threads;
    cpu.enable_ynnpack = enable_ynnpack;
    executor.SetBackendConfig(cpu);
  } else if (num_cpu_threads != 0 || enable_ynnpack) {
    return absl::InvalidArgumentError(
        "CPU tuning flags require --backend=cpu.");
  }
  return EngineFactory::CreateDefault(std::move(settings));
}

absl::Status MainHelper(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::SetMinLogLevel(absl::LogSeverityAtLeast::kError);
  absl::SetStderrThreshold(absl::LogSeverityAtLeast::kError);

  const std::filesystem::path model_path = absl::GetFlag(FLAGS_model_path);
  const std::filesystem::path storage_root = absl::GetFlag(FLAGS_storage_root);
  const std::filesystem::path output_path = absl::GetFlag(FLAGS_output);
  if (model_path.empty() || storage_root.empty() || output_path.empty()) {
    return absl::InvalidArgumentError(
        "--model_path, --storage_root, and --output are required.");
  }
  const double duration_seconds = absl::GetFlag(FLAGS_duration_seconds);
  const int max_output_tokens = absl::GetFlag(FLAGS_max_output_tokens);
  const int num_cpu_threads = absl::GetFlag(FLAGS_num_cpu_threads);
  if (duration_seconds <= 0.0 || max_output_tokens <= 0 ||
      max_output_tokens > static_cast<int>(kMaximumDPMGenerationTokens) ||
      num_cpu_threads < 0) {
    return absl::InvalidArgumentError(
        "Benchmark duration, token limit, or CPU thread count is invalid.");
  }
  if (!std::filesystem::is_regular_file(model_path)) {
    return absl::InvalidArgumentError("--model_path is not a regular file.");
  }
  ABSL_RETURN_IF_ERROR(EnsurePrivateDirectory(storage_root, true));

  const uint64_t model_size = std::filesystem::file_size(model_path);
  if (model_size != kExpectedGemma4Size) {
    return absl::FailedPreconditionError(
        "Memory benchmark requires the admitted published Gemma 4 size.");
  }
  std::cerr << "Hashing unchanged Gemma 4 before setup..." << std::endl;
  ABSL_ASSIGN_OR_RETURN(const Hash256 model_hash_before, HashFile(model_path));
  if (model_hash_before.ToHex() != kExpectedGemma4Sha256) {
    return absl::FailedPreconditionError(
        "Memory benchmark requires the admitted published Gemma 4 SHA-256.");
  }
  ABSL_ASSIGN_OR_RETURN(const Hash256 implementation_hash,
                        MeasureBenchmarkImplementation());
  ABSL_ASSIGN_OR_RETURN(const Backend backend,
                        GetBackendFromString(absl::GetFlag(FLAGS_backend)));

  std::cerr << "Loading one resident LiteRT-LM Engine (excluded)..."
            << std::endl;
  const Clock::time_point engine_start = Clock::now();
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<Engine> engine,
      CreateEngine(model_path, backend,
                   absl::GetFlag(FLAGS_runtime_library_dir), num_cpu_threads,
                   absl::GetFlag(FLAGS_enable_ynnpack)));
  const double engine_create_ms = Milliseconds(engine_start, Clock::now());
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<EngineDPMAgentRuntime> inference,
                        EngineDPMAgentRuntime::Create(
                            engine.get(), SessionConfig::CreateDefault()));
  if (inference->GetModelArtifactHash() != model_hash_before) {
    return absl::DataLossError(
        "Loaded Engine reported a different model artifact hash.");
  }

  const bool quick_smoke = absl::GetFlag(FLAGS_quick_smoke);
  ABSL_ASSIGN_OR_RETURN(const std::vector<ScenarioDefinition> scenarios,
                        BuildScenarios(quick_smoke));

  std::map<std::string, CalibratedTurn> calibrated;
  std::map<std::string, std::map<std::string, std::vector<double>>> metrics;
  nlohmann::ordered_json samples = nlohmann::ordered_json::array();
  nlohmann::ordered_json workload_scenarios = nlohmann::ordered_json::array();

  // Warm the already-resident Engine with one real DPM update, one recall, and
  // the matching full-replay diagnostic. Model loading remains outside every
  // measured turn.
  std::cerr << "Resident memory-path warmup (excluded)..." << std::endl;
  {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<MemoryContext> warmup,
        CreateMemoryContext(storage_root / "warmup", inference.get(),
                            implementation_hash, max_output_tokens));
    DPMTurnRequest update{
        .operation_id = "warmup-update",
        .case_id = std::string(kCaseId),
        .payload = BuildTypedFactPayload(
            {{std::string(kAnchorId), std::string(kAnchorValue)}},
            /*source_event=*/0),
        .kind = DPMEvent::Kind::kTool,
        .timestamp_us = kTimestampBase,
        .response_timestamp_us = kTimestampBase + 1,
    };
    ABSL_ASSIGN_OR_RETURN(TurnExecution update_dpm,
                          RunDPMTurn(warmup.get(), update));
    ABSL_ASSIGN_OR_RETURN(
        DirectExecution update_direct,
        RunDirect(inference.get(), update_dpm.captured.request));
    ABSL_RETURN_IF_ERROR(ValidateParity(update_dpm, update_direct));

    DPMTurnRequest recall{
        .operation_id = "warmup-recall",
        .case_id = std::string(kCaseId),
        .payload = std::string(kRecallPrompt),
        .kind = DPMEvent::Kind::kUser,
        .timestamp_us = kTimestampBase + 4,
        .response_timestamp_us = kTimestampBase + 5,
    };
    ABSL_ASSIGN_OR_RETURN(TurnExecution recall_dpm,
                          RunDPMTurn(warmup.get(), recall));
    ABSL_ASSIGN_OR_RETURN(
        DirectExecution recall_direct,
        RunDirect(inference.get(), recall_dpm.captured.request));
    ABSL_RETURN_IF_ERROR(ValidateParity(recall_dpm, recall_direct));
    if (TrimAsciiWhitespace(recall_dpm.result.decision_output) !=
        kAnchorValue) {
      return absl::FailedPreconditionError(
          absl::StrCat("Gemma 4 warmup did not recall structured memory: ",
                       recall_dpm.result.decision_output));
    }
  }

  const Clock::time_point measurement_start = Clock::now();
  int completed_cycles = 0;
  int measured_cells = 0;
  int measured_turns = 0;
  double first_cycle_seconds = 0.0;

  while (true) {
    const Clock::time_point cycle_start = Clock::now();
    for (size_t scenario_index = 0; scenario_index < scenarios.size();
         ++scenario_index) {
      const ScenarioDefinition& scenario = scenarios[scenario_index];
      const std::filesystem::path scenario_root =
          storage_root /
          absl::StrCat("cycle-", completed_cycles, "-", scenario.id);
      ABSL_ASSIGN_OR_RETURN(
          std::unique_ptr<MemoryContext> context,
          CreateMemoryContext(scenario_root, inference.get(),
                              implementation_hash, max_output_tokens));
      double dpm_scenario_cumulative_ms = 0.0;
      std::optional<Hash256> stable_memory_hash;
      nlohmann::ordered_json workload_scenario =
          nlohmann::ordered_json::object();
      if (completed_cycles == 0) {
        workload_scenario["id"] = scenario.id;
        workload_scenario["sweep"] = scenario.sweep;
        workload_scenario["axis_name"] = scenario.axis_name;
        workload_scenario["turns"] = nlohmann::ordered_json::array();
      }

      for (size_t turn_index = 0; turn_index < scenario.turns.size();
           ++turn_index) {
        const TurnDefinition& turn = scenario.turns[turn_index];
        ABSL_ASSIGN_OR_RETURN(DPMLogSnapshot before, context->log->Snapshot());
        const uint64_t source_event = before.generation;
        const int64_t timestamp =
            kTimestampBase + static_cast<int64_t>(source_event) * 2;
        DPMTurnRequest request{
            .operation_id = turn.operation_id,
            .case_id = std::string(kCaseId),
            .payload = turn.facts.empty()
                           ? turn.prompt
                           : BuildTypedFactPayload(turn.facts, source_event),
            .kind = turn.facts.empty() ? DPMEvent::Kind::kUser
                                       : DPMEvent::Kind::kTool,
            .timestamp_us = timestamp,
            .response_timestamp_us = timestamp + 1,
        };

        const std::string calibration_key =
            absl::StrCat(scenario.id, "/", turn.id);
        const bool is_measured = turn.measure_cell_id.has_value();
        const bool direct_first = is_measured && completed_cycles % 2 == 1 &&
                                  calibrated.contains(calibration_key);
        std::optional<DirectExecution> direct;
        if (direct_first) {
          ABSL_ASSIGN_OR_RETURN(
              direct, RunDirect(inference.get(),
                                calibrated.at(calibration_key).request));
        }

        ABSL_ASSIGN_OR_RETURN(TurnExecution dpm,
                              RunDPMTurn(context.get(), request));
        dpm_scenario_cumulative_ms += dpm.total_ms;
        ABSL_ASSIGN_OR_RETURN(const std::string current_input,
                              CurrentCanonicalInput(dpm.captured.request));
        ABSL_ASSIGN_OR_RETURN(
            const std::string model_visible_memory,
            RenderDPMFactValues(
                dpm.result.projected_memory,
                /*source_event_count=*/dpm.result.input_event_index + 1,
                DPMFactMapLimits{}));
        const Hash256 memory_hash = Digest(dpm.result.projected_memory);

        if (scenario.sweep == "fixed_memory_growing_history") {
          if (stable_memory_hash.has_value() &&
              *stable_memory_hash != memory_hash) {
            return absl::DataLossError(
                "The fixed-memory journey mutated structured memory while "
                "only conversation history was growing.");
          }
          stable_memory_hash = memory_hash;
        }

        if (calibrated.contains(calibration_key)) {
          const CalibratedTurn& expected = calibrated.at(calibration_key);
          if (!SameGenerationRequest(expected.request, dpm.captured.request) ||
              expected.canonical_input != current_input ||
              expected.decision_output != dpm.result.decision_output ||
              expected.decision_token_ids != dpm.result.decision_token_ids ||
              expected.projected_memory_hash != memory_hash ||
              expected.projected_memory_bytes !=
                  dpm.result.projected_memory.size() ||
              expected.model_visible_memory_bytes !=
                  model_visible_memory.size()) {
            return absl::DataLossError(
                "An independent DPM store produced different memory, request, "
                "output, or exact decision tokens.");
          }
        } else {
          calibrated.emplace(
              calibration_key,
              CalibratedTurn{
                  .request = dpm.captured.request,
                  .canonical_input = current_input,
                  .decision_output = dpm.result.decision_output,
                  .decision_token_ids = dpm.result.decision_token_ids,
                  .projected_memory_hash = memory_hash,
                  .projected_memory_bytes = dpm.result.projected_memory.size(),
                  .model_visible_memory_bytes = model_visible_memory.size(),
              });
        }

        if (turn.require_anchor_recall &&
            TrimAsciiWhitespace(dpm.result.decision_output) != kAnchorValue) {
          return absl::DataLossError(absl::StrCat(
              "Gemma 4 failed structured-memory recall in ", scenario.id,
              " at turn ", turn.id, ": ", dpm.result.decision_output));
        }

        if (completed_cycles == 0) {
          nlohmann::ordered_json workload_turn = {
              {"id", turn.id},
              {"operation", turn.operation},
              {"axis_value", turn.axis_value},
              {"prior_committed_turns", turn_index},
              {"canonical_agent_input", current_input},
              {"expected_output", dpm.result.decision_output},
              {"dpm_exact_token_ids", dpm.result.decision_token_ids},
              {"projected_memory_bytes", dpm.result.projected_memory.size()},
              {"model_visible_memory_bytes", model_visible_memory.size()},
              {"projected_memory_sha256", memory_hash.ToHex()},
              {"require_anchor_recall", turn.require_anchor_recall},
          };
          workload_turn["measure_cell_id"] =
              is_measured ? nlohmann::ordered_json(*turn.measure_cell_id)
                          : nlohmann::ordered_json(nullptr);
          workload_scenario["turns"].push_back(std::move(workload_turn));
        }

        if (!is_measured) continue;
        if (!direct.has_value()) {
          ABSL_ASSIGN_OR_RETURN(
              direct, RunDirect(inference.get(), dpm.captured.request));
        }
        ABSL_RETURN_IF_ERROR(ValidateParity(dpm, *direct));
        ABSL_ASSIGN_OR_RETURN(
            RecoveryExecution recovery,
            RecoverCommittedTurn(context->root / "log", request, dpm.result));
        ABSL_ASSIGN_OR_RETURN(DPMLogSnapshot after, context->log->Snapshot());
        ABSL_ASSIGN_OR_RETURN(
            ReducerExecution reducer,
            BenchmarkReducer(after, dpm.result.projected_memory));
        ABSL_ASSIGN_OR_RETURN(const uint64_t durable_log_bytes,
                              DirectoryBytes(context->root / "log"));

        const double framework_ms = dpm.total_ms -
                                    dpm.captured.session_create_ms -
                                    dpm.captured.model_generate_ms;
        const double bookkeeping_ms = dpm.total_ms - direct->total_ms;
        nlohmann::ordered_json sample = {
            {"cell_id", *turn.measure_cell_id},
            {"cycle", completed_cycles},
            {"scenario", scenario.id},
            {"sweep", scenario.sweep},
            {"axis_name", scenario.axis_name},
            {"axis_value", turn.axis_value},
            {"operation", turn.operation},
            {"prior_committed_turns", turn_index},
            {"event_count_after", dpm.result.response_event_index + 1},
            {"canonical_memory_bytes", dpm.result.projected_memory.size()},
            {"model_visible_memory_bytes", model_visible_memory.size()},
            {"canonical_memory_sha256", memory_hash.ToHex()},
            {"current_input_text_bytes", current_input.size()},
            {"full_replay_text_bytes", TextBytes(dpm.captured.request)},
            {"full_replay_exact_token_ids",
             ExactTokenCount(dpm.captured.request)},
            {"durable_log_bytes", durable_log_bytes},
            {"execution_order",
             direct_first ? "direct_then_dpm" : "dpm_then_direct"},
            {"dpm_durable_turn_ms", dpm.total_ms},
            {"dpm_session_create_ms", dpm.captured.session_create_ms},
            {"dpm_model_generate_ms", dpm.captured.model_generate_ms},
            {"dpm_framework_excluding_runtime_ms", framework_ms},
            {"lmx_direct_full_replay_turn_ms", direct->total_ms},
            {"lmx_direct_session_create_ms", direct->session_create_ms},
            {"lmx_direct_model_generate_ms", direct->model_generate_ms},
            {"dpm_minus_direct_full_replay_ms", bookkeeping_ms},
            {"dpm_scenario_cumulative_ms", dpm_scenario_cumulative_ms},
            {"recover_committed_without_model_ms", recovery.total_ms},
            {"cold_full_log_reduce_mean_us", reducer.mean_microseconds},
            {"decision_output", dpm.result.decision_output},
            {"dpm_exact_token_ids", dpm.result.decision_token_ids},
            {"exact_dpm_direct_output_and_tokens_equal", true},
            {"model_free_recovery_equal", true},
            {"anchor_recall_correct", turn.require_anchor_recall},
        };
        samples.push_back(std::move(sample));
        AddMetric(&metrics, *turn.measure_cell_id, "dpm_durable_turn_ms",
                  dpm.total_ms);
        AddMetric(&metrics, *turn.measure_cell_id,
                  "lmx_direct_full_replay_turn_ms", direct->total_ms);
        AddMetric(&metrics, *turn.measure_cell_id,
                  "dpm_minus_direct_full_replay_ms", bookkeeping_ms);
        AddMetric(&metrics, *turn.measure_cell_id,
                  "dpm_framework_excluding_runtime_ms", framework_ms);
        AddMetric(&metrics, *turn.measure_cell_id, "dpm_scenario_cumulative_ms",
                  dpm_scenario_cumulative_ms);
        AddMetric(&metrics, *turn.measure_cell_id,
                  "recover_committed_without_model_ms", recovery.total_ms);
        AddMetric(&metrics, *turn.measure_cell_id, "cold_full_log_reduce_us",
                  reducer.mean_microseconds);
        ++measured_turns;
        std::cerr << "cycle=" << completed_cycles
                  << " cell=" << *turn.measure_cell_id
                  << " dpm_ms=" << std::fixed << std::setprecision(1)
                  << dpm.total_ms << " replay_ms=" << direct->total_ms
                  << " bookkeeping_ms=" << bookkeeping_ms << std::endl;
      }

      if (completed_cycles == 0) {
        workload_scenarios.push_back(std::move(workload_scenario));
      }
    }

    ++completed_cycles;
    measured_cells = static_cast<int>(metrics.size());
    const double cycle_seconds =
        std::chrono::duration<double>(Clock::now() - cycle_start).count();
    if (first_cycle_seconds == 0.0) first_cycle_seconds = cycle_seconds;
    const double elapsed_seconds =
        std::chrono::duration<double>(Clock::now() - measurement_start).count();
    if (quick_smoke) break;
    // Two independent stores are the minimum determinism check. Beyond that,
    // start another complete balanced suite only when the first-cycle cost
    // predicts it will fit inside this arm's target window.
    if (completed_cycles < 2) continue;
    if (elapsed_seconds >= duration_seconds ||
        elapsed_seconds + first_cycle_seconds > duration_seconds) {
      break;
    }
  }

  const double measured_window_seconds =
      std::chrono::duration<double>(Clock::now() - measurement_start).count();
  if (measured_cells == 0 || measured_turns == 0 ||
      (!quick_smoke && completed_cycles < 2)) {
    return absl::FailedPreconditionError(
        "Memory benchmark did not complete its required independent suites.");
  }

  std::cerr << "Hashing unchanged Gemma 4 after measurement..." << std::endl;
  ABSL_ASSIGN_OR_RETURN(const Hash256 model_hash_after, HashFile(model_path));
  if (model_hash_after != model_hash_before ||
      std::filesystem::file_size(model_path) != model_size) {
    return absl::DataLossError(
        "Gemma 4 artifact changed during the memory benchmark.");
  }

  nlohmann::ordered_json grouped_summary = nlohmann::ordered_json::object();
  for (const auto& [cell_id, named_metrics] : metrics) {
    nlohmann::ordered_json cell_summary = nlohmann::ordered_json::object();
    for (const auto& [name, values] : named_metrics) {
      cell_summary[name] = Summary(values);
    }
    grouped_summary[cell_id] = std::move(cell_summary);
  }

  nlohmann::ordered_json workload = {
      {"schema", "litert-lmx.dpm-memory-workload"},
      {"format_version", 1},
      {"model_sha256", model_hash_before.ToHex()},
      {"backend", GetBackendString(backend)},
      {"max_output_tokens", max_output_tokens},
      {"sampler", "cpu_greedy_min_index"},
      {"prompt_template_applied", false},
      {"quick_smoke", quick_smoke},
      {"scenarios", std::move(workload_scenarios)},
  };
  nlohmann::ordered_json receipt = {
      {"schema", "litert-lmx.dpm-memory-benchmark"},
      {"format_version", 1},
      {"status", "passed"},
      {"measurement",
       {
           {"target_duration_seconds", duration_seconds},
           {"actual_duration_seconds", measured_window_seconds},
           {"quick_smoke", quick_smoke},
           {"resident_engine", true},
           {"engine_initialization_excluded", true},
           {"engine_initialization_ms", engine_create_ms},
           {"completed_independent_cycles", completed_cycles},
           {"measured_cells", measured_cells},
           {"measured_dpm_turns", measured_turns},
           {"reducer_repetitions_per_cell", kReducerRepetitions},
       }},
      {"arms",
       {
           {"dpm_durable",
            "Production DPM RunTurn with deterministic reducer, durable event "
            "log, authenticated winner catalog, and committed receipt."},
           {"lmx_direct_full_replay",
            "Fresh LMX session executing the exact full physical request "
            "captured at the DPM-to-Engine boundary, without DPM persistence "
            "or receipt work."},
       }},
      {"sweep_contract",
       {
           {"fixed_memory_growing_history",
            "One remembered fact stays byte-identical while recall is measured "
            "immediately and after eight committed turns."},
           {"growing_structured_memory",
            "The user remembers eight small facts and recalls the original "
            "fact at one and eight facts."},
       }},
      {"artifacts",
       {
           {"model_path", model_path.string()},
           {"model_size", model_size},
           {"model_sha256", model_hash_before.ToHex()},
           {"model_unchanged_before_after", true},
           {"dpm_implementation_sha256", implementation_hash.ToHex()},
           {"backend", GetBackendString(backend)},
           {"num_cpu_threads", num_cpu_threads},
           {"enable_ynnpack", absl::GetFlag(FLAGS_enable_ynnpack)},
       }},
      {"verification",
       {
           {"all_dpm_direct_outputs_and_exact_tokens_equal", true},
           {"all_required_memory_recalls_correct", true},
           {"all_independent_store_requests_memory_outputs_and_tokens_equal",
            completed_cycles >= 2},
           {"all_model_free_recoveries_equal", true},
           {"model_file_unchanged", true},
       }},
      {"summary_by_cell", std::move(grouped_summary)},
      {"workload", std::move(workload)},
      {"samples", std::move(samples)},
  };

  std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
  if (!output.is_open()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unable to open --output: ", output_path.string()));
  }
  output << receipt.dump(2) << '\n';
  if (!output) {
    return absl::DataLossError("Unable to write complete benchmark receipt.");
  }

  nlohmann::ordered_json compact = {
      {"status", "passed"},
      {"actual_duration_seconds", measured_window_seconds},
      {"completed_independent_cycles", completed_cycles},
      {"measured_cells", measured_cells},
      {"measured_dpm_turns", measured_turns},
      {"model_unchanged", true},
      {"receipt", output_path.string()},
  };
  std::cout << compact.dump(2) << std::endl;
  return absl::OkStatus();
}

}  // namespace
}  // namespace litert::lm

int main(int argc, char** argv) {
  const absl::Status status = litert::lm::MainHelper(argc, argv);
  if (!status.ok()) {
    std::cerr << "DPM memory benchmark error: " << status << std::endl;
    return 1;
  }
  return 0;
}

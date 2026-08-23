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

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/status/status.h"             // from @com_google_absl
#include "absl/status/status_macros.h"      // from @com_google_absl
#include "absl/status/statusor.h"           // from @com_google_absl
#include "absl/strings/string_view.h"       // from @com_google_absl
#include "gtest/gtest.h"                    // from @com_google_googletest
#include "runtime/dpm/canonical_replay_catalog.h"
#include "runtime/dpm/deterministic_dpm_fact_map_projector.h"
#include "runtime/dpm/dpm_agent_replay_runtime.h"
#include "runtime/dpm/dpm_engine.h"
#include "runtime/dpm/filesystem_dpm_event_log.h"
#include "runtime/dpm/engine_dpm_agent.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/platform/hash/hasher.h"
#include "runtime/platform/hash/sha256_hasher.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {
namespace {

Hash256 Digest(absl::string_view bytes) {
  Sha256Hasher hasher;
  hasher.Update(bytes);
  return hasher.Finalize();
}

class FixedTokenizer final : public support::Tokenizer {
 public:
  support::TokenizerType GetTokenizerType() const override {
    return support::TokenizerType::kSentencePiece;
  }

  absl::StatusOr<support::TokenIds> TextToTokenIds(
      absl::string_view text) override {
    if (text.empty()) return absl::InvalidArgumentError("empty test text");
    return support::TokenIds{1};
  }

  absl::StatusOr<int> TokenToId(absl::string_view) override { return 1; }

  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int>, bool) override {
    return std::string("token");
  }

  std::vector<std::string> GetTokens() const override {
    return std::vector<std::string>(128, "token");
  }

  int GetVocabSize() const override { return 128; }
};

class OrdinaryTextSession final : public SessionInterface {
 public:
  OrdinaryTextSession(SessionConfig config, int* identity_call_count)
      : config_(std::move(config)),
        identity_call_count_(identity_call_count) {}

  absl::StatusOr<Responses> GenerateContent(
      const std::vector<InputData>&) override {
    return absl::UnimplementedError("unused test API");
  }

  absl::Status GenerateContentStream(
      const std::vector<InputData>&,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)>) override {
    return absl::UnimplementedError("unused test API");
  }

  absl::Status GenerateContentStream(
      const std::vector<InputData>&,
      absl::AnyInvocable<void(absl::StatusOr<Responses>)>,
      const DecodeConfig&) override {
    return absl::UnimplementedError("unused test API");
  }

  absl::StatusOr<Responses> RunTextScoring(
      const std::vector<absl::string_view>&, bool) override {
    return absl::UnimplementedError("unused test API");
  }

  absl::Status RunPrefill(const std::vector<InputData>& contents) override {
    if (contents.empty()) {
      return absl::InvalidArgumentError("empty ordinary prefill");
    }
    processed_token_ids_.push_back(1);
    return absl::OkStatus();
  }

  absl::StatusOr<Responses> RunDecode() override {
    return RunDecode(DecodeConfig::CreateDefault());
  }

  absl::StatusOr<Responses> RunDecode(const DecodeConfig&) override {
    processed_token_ids_.push_back(7);
    return Responses(TaskState::kDone, {"Ada Lovelace"});
  }

  absl::StatusOr<BenchmarkInfo> GetBenchmarkInfo() override {
    return absl::UnimplementedError("benchmarking is disabled");
  }

  absl::StatusOr<BenchmarkInfo*> GetMutableBenchmarkInfo() override {
    return absl::UnimplementedError("benchmarking is disabled");
  }

  absl::Status WaitUntilDone() override { return absl::OkStatus(); }

  const SessionConfig& GetSessionConfig() const override { return config_; }

  absl::StatusOr<SessionHandoffIdentity> GetSessionHandoffIdentity()
      const override {
    ++*identity_call_count_;
    return absl::UnimplementedError(
        "ordinary test backend has no session-handoff identity");
  }

  absl::StatusOr<std::vector<std::vector<int>>>
  GetExactProcessedTokenHistory() const override {
    return std::vector<std::vector<int>>{processed_token_ids_};
  }

 private:
  const SessionConfig config_;
  int* const identity_call_count_;
  std::vector<int> processed_token_ids_;
};

class OrdinaryTextEngine final : public Engine {
 public:
  static absl::StatusOr<std::unique_ptr<OrdinaryTextEngine>> Create(
      Backend backend) {
    ABSL_ASSIGN_OR_RETURN(ModelAssets assets,
                          ModelAssets::Create("ordinary-test.litertlm"));
    ABSL_ASSIGN_OR_RETURN(
        EngineSettings settings,
        EngineSettings::CreateDefault(std::move(assets), backend));
    return std::unique_ptr<OrdinaryTextEngine>(
        new OrdinaryTextEngine(std::move(settings)));
  }

  absl::StatusOr<std::unique_ptr<Session>> CreateSession(
      const SessionConfig& config) override {
    ++created_session_count_;
    return std::unique_ptr<Session>(
        new OrdinaryTextSession(config, &session_identity_call_count_));
  }

  const EngineSettings& GetEngineSettings() const override {
    return settings_;
  }

  const support::Tokenizer& GetTokenizer() const override {
    return tokenizer_;
  }

  absl::StatusOr<Hash256> GetModelArtifactHash() const override {
    return model_artifact_hash_;
  }

  absl::StatusOr<SessionHandoffIdentity> ResolveSessionHandoffIdentity(
      const SessionConfig&) const override {
    ++resolve_backend_identity_call_count_;
    return absl::UnimplementedError(
        "ordinary test backend cannot qualify session handoff");
  }

  absl::StatusOr<AudioExecutorProperties> GetAudioExecutorProperties()
      const override {
    return absl::UnimplementedError("text-only test engine");
  }

  absl::StatusOr<VisionExecutorProperties> GetVisionExecutorProperties()
      const override {
    return absl::UnimplementedError("text-only test engine");
  }

  int created_session_count() const { return created_session_count_; }
  int session_identity_call_count() const {
    return session_identity_call_count_;
  }
  int resolve_backend_identity_call_count() const {
    return resolve_backend_identity_call_count_;
  }

 private:
  explicit OrdinaryTextEngine(EngineSettings settings)
      : settings_(std::move(settings)) {}

  const EngineSettings settings_;
  const Hash256 model_artifact_hash_ = Digest("ordinary-model-artifact");
  FixedTokenizer tokenizer_;
  mutable int resolve_backend_identity_call_count_ = 0;
  int created_session_count_ = 0;
  int session_identity_call_count_ = 0;
};

class TemporaryPrivateTree {
 public:
  TemporaryPrivateTree() {
    const int64_t nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    root_ = std::filesystem::path(::testing::TempDir()) /
            ("backend-independent-dpm-" + std::to_string(nonce));
    std::filesystem::create_directories(root_ / "log");
    std::filesystem::create_directories(root_ / "catalog");
    for (const std::filesystem::path& path :
         {root_, root_ / "log", root_ / "catalog"}) {
      std::filesystem::permissions(
          path, std::filesystem::perms::owner_all,
          std::filesystem::perm_options::replace);
    }
  }

  ~TemporaryPrivateTree() {
    std::error_code error;
    std::filesystem::remove_all(root_, error);
  }

  const std::filesystem::path& root() const { return root_; }

 private:
  std::filesystem::path root_;
};

TEST(BackendIndependentDPMTest,
     StructuredMemoryContinuesAcrossUnqualifiedOrdinaryBackends) {
  // These engines are interface-level test doubles, not claims that physical
  // GPU or NPU hardware executed in this test. They prove that DPM neither
  // asks an ordinary backend for session-handoff identity nor keys durable
  // structured memory to a delegate when only model identity is available.
  TemporaryPrivateTree storage;
  ASSERT_TRUE(std::filesystem::is_directory(storage.root()));

  auto engine_or = OrdinaryTextEngine::Create(Backend::GPU);
  ASSERT_TRUE(engine_or.ok()) << engine_or.status();
  std::unique_ptr<OrdinaryTextEngine> engine = std::move(*engine_or);
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.GetMutableStopTokenIds() = {{2}};
  auto inference_or = EngineDPMAgentRuntime::Create(
      engine.get(), std::move(session_config));
  ASSERT_TRUE(inference_or.ok()) << inference_or.status();
  std::unique_ptr<EngineDPMAgentRuntime> inference =
      std::move(*inference_or);
  EXPECT_EQ(inference->GetModelArtifactHash(),
            Digest("ordinary-model-artifact"));
  EXPECT_FALSE(inference->GetQualifiedBackendIdentity().has_value());
  EXPECT_FALSE(inference->ValidateSessionHandoffSupport().ok());

  auto log_or = FilesystemDPMEventLog::Create(
      storage.root() / "log", "backend-independent-log", "case-1");
  ASSERT_TRUE(log_or.ok()) << log_or.status();
  std::unique_ptr<FilesystemDPMEventLog> log = std::move(*log_or);
  auto catalog_or = LocalFilesystemCanonicalWinnerReplayCatalog::Create(
      storage.root() / "catalog",
      CanonicalReplayAuthentication{
          .key_id = "test-key",
          .authentication_key =
              "0123456789abcdef0123456789abcdef",
      },
      DPMReplayMode::kCanonicalWinnerReplay);
  ASSERT_TRUE(catalog_or.ok()) << catalog_or.status();
  std::unique_ptr<LocalFilesystemCanonicalWinnerReplayCatalog> catalog =
      std::move(*catalog_or);
  auto agent_or = CanonicalWinnerDPMAgentRuntime::Create(
      inference.get(), catalog.get());
  ASSERT_TRUE(agent_or.ok()) << agent_or.status();
  std::unique_ptr<CanonicalWinnerDPMAgentRuntime> agent =
      std::move(*agent_or);
  auto projector_or = DeterministicDPMFactMapProjector::Create(
      log.get(), catalog.get(), inference->GetModelArtifactHash(),
      DeterministicDPMFactMapProjectorConfig{
          .implementation_artifact_hash = Digest("dpm-implementation"),
          .replay_token_bound = 32,
      });
  ASSERT_TRUE(projector_or.ok()) << projector_or.status();
  std::unique_ptr<DeterministicDPMFactMapProjector> projector =
      std::move(*projector_or);

  DPMTurnRequest fact_request{
      .operation_id = "remember-name",
      .case_id = "case-1",
      .payload =
          R"({"schema_id":"dpm.factmap.delta","facts":[{"id":"profile.name","value":"Ada Lovelace","source_event":0,"valid_from":0,"retracted_at":null,"prev":null}],"retract":[]})",
      .kind = DPMEvent::Kind::kTool,
      .timestamp_us = 1,
      .response_timestamp_us = 2,
  };
  DPMTurnRequest recall_request{
      .operation_id = "recall-name",
      .case_id = "case-1",
      .payload = "What is the name in memory?",
      .kind = DPMEvent::Kind::kUser,
      .timestamp_us = 3,
      .response_timestamp_us = 4,
  };
  DPMTurnResult recall_result;
  {
    DPMEngine dpm(log.get(), projector.get(), agent.get(),
                  /*checkpoint_repository=*/nullptr,
                  DPMEngineConfig{.max_decision_tokens = 32});
    auto capabilities_or = dpm.GetCapabilities();
    ASSERT_TRUE(capabilities_or.ok()) << capabilities_or.status();
    EXPECT_TRUE(capabilities_or->projection.deterministic_structured_memory);
    EXPECT_FALSE(
        capabilities_or->agent.qualified_backend_identity.has_value());

    auto fact_result_or = dpm.RunTurn(fact_request);
    ASSERT_TRUE(fact_result_or.ok()) << fact_result_or.status();
  }
  EXPECT_EQ(engine->created_session_count(), 1);
  EXPECT_EQ(engine->resolve_backend_identity_call_count(), 1);
  EXPECT_EQ(engine->session_identity_call_count(), 0);

  agent.reset();
  inference.reset();
  engine.reset();
  auto second_engine_or = OrdinaryTextEngine::Create(Backend::NPU);
  ASSERT_TRUE(second_engine_or.ok()) << second_engine_or.status();
  std::unique_ptr<OrdinaryTextEngine> second_engine =
      std::move(*second_engine_or);
  SessionConfig second_session_config = SessionConfig::CreateDefault();
  second_session_config.GetMutableStopTokenIds() = {{2}};
  auto second_inference_or = EngineDPMAgentRuntime::Create(
      second_engine.get(), std::move(second_session_config));
  ASSERT_TRUE(second_inference_or.ok()) << second_inference_or.status();
  std::unique_ptr<EngineDPMAgentRuntime> second_inference =
      std::move(*second_inference_or);
  auto second_agent_or = CanonicalWinnerDPMAgentRuntime::Create(
      second_inference.get(), catalog.get());
  ASSERT_TRUE(second_agent_or.ok()) << second_agent_or.status();
  std::unique_ptr<CanonicalWinnerDPMAgentRuntime> second_agent =
      std::move(*second_agent_or);
  {
    DPMEngine dpm(log.get(), projector.get(), second_agent.get(),
                  /*checkpoint_repository=*/nullptr,
                  DPMEngineConfig{.max_decision_tokens = 32});
    auto recall_result_or = dpm.RunTurn(recall_request);
    ASSERT_TRUE(recall_result_or.ok()) << recall_result_or.status();
    recall_result = std::move(*recall_result_or);
  }
  EXPECT_NE(recall_result.projected_memory.find("Ada Lovelace"),
            std::string::npos);
  EXPECT_EQ(recall_result.decision_output, "Ada Lovelace");
  EXPECT_EQ(second_engine->created_session_count(), 1);
  EXPECT_EQ(second_engine->resolve_backend_identity_call_count(), 1);
  EXPECT_EQ(second_engine->session_identity_call_count(), 0);

  projector.reset();
  second_agent.reset();
  second_inference.reset();
  catalog.reset();
  log.reset();
  auto reopened_log_or = FilesystemDPMEventLog::Create(
      storage.root() / "log", "backend-independent-log", "case-1");
  ASSERT_TRUE(reopened_log_or.ok()) << reopened_log_or.status();
  std::unique_ptr<FilesystemDPMEventLog> reopened_log =
      std::move(*reopened_log_or);
  DPMEngine recovery(reopened_log.get(), /*projection_provider=*/nullptr,
                     /*agent_runtime=*/nullptr,
                     /*checkpoint_repository=*/nullptr, DPMEngineConfig{});
  auto recovered_or = recovery.RunTurn(recall_request);
  ASSERT_TRUE(recovered_or.ok()) << recovered_or.status();
  EXPECT_EQ(recovered_or->projected_memory, recall_result.projected_memory);
  EXPECT_EQ(recovered_or->decision_output, recall_result.decision_output);
  EXPECT_EQ(second_engine->created_session_count(), 1);
  EXPECT_EQ(second_engine->session_identity_call_count(), 0);
}

}  // namespace
}  // namespace litert::lm

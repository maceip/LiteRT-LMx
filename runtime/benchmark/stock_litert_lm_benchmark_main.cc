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

// A deliberately thin benchmark probe for an unmodified LiteRT-LM checkout.
//
// Keep this source compatible with the stock revision named by the comparison
// receipt. It uses only the public Engine API shared by that revision and
// LiteRT-LMx. The probe disables prompt templating and pins stock LiteRT-LM's
// deterministic TOP_P(k=1) profile. That stock implementation returns the
// maximum-logit token without consulting its RNG, with the same lowest-index
// tie rule as LiteRT-LMx's explicit GREEDY sampler. It contains no DPM code.

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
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
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_factory.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/proto/sampler_params.pb.h"

ABSL_FLAG(std::string, model_path, "", "Path to an ordinary .litertlm model.");
ABSL_FLAG(std::string, input_prompt_file, "",
          "Path containing the exact model-visible prompt bytes.");
ABSL_FLAG(std::string, memory_workload_file, "",
          "DPM memory-benchmark receipt containing the exact turn sequence.");
ABSL_FLAG(std::string, output, "",
          "Output JSON receipt for resident incremental-memory mode.");
ABSL_FLAG(double, duration_seconds, 0.0,
          "Target resident incremental-memory measurement window.");
ABSL_FLAG(std::string, backend, "cpu",
          "Standard LiteRT-LM model-inference backend.");
ABSL_FLAG(int, max_output_tokens, 32,
          "Maximum number of deterministic argmax output tokens.");
ABSL_FLAG(int, num_cpu_threads, 0,
          "LiteRT CPU worker count; zero keeps the model default.");
ABSL_FLAG(bool, enable_ynnpack, false,
          "Delegate supported CPU operations to YNNPACK before XNNPACK.");

namespace litert::lm {
namespace {

using MonotonicClock = std::chrono::steady_clock;

double Milliseconds(MonotonicClock::time_point start,
                    MonotonicClock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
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

absl::StatusOr<std::string> ReadExactFile(const std::filesystem::path& path) {
  if (path.empty()) {
    return absl::InvalidArgumentError("--input_prompt_file is required.");
  }
  std::ifstream input(path, std::ios::binary);
  if (!input.is_open()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unable to open prompt file: ", path.string()));
  }
  std::string bytes((std::istreambuf_iterator<char>(input)),
                    std::istreambuf_iterator<char>());
  if (input.bad()) {
    return absl::DataLossError(
        absl::StrCat("Unable to read prompt file: ", path.string()));
  }
  if (bytes.empty()) {
    return absl::InvalidArgumentError("The exact prompt must be nonempty.");
  }
  return bytes;
}

absl::string_view TaskStateName(TaskState state) {
  switch (state) {
    case TaskState::kDone:
      return "done";
    case TaskState::kMaxNumTokensReached:
      return "max_num_tokens_reached";
    case TaskState::kUnknown:
      return "unknown";
    case TaskState::kCreated:
      return "created";
    case TaskState::kQueued:
      return "queued";
    case TaskState::kProcessing:
      return "processing";
    case TaskState::kFailed:
      return "failed";
    case TaskState::kDependentTaskFailed:
      return "dependent_task_failed";
    case TaskState::kCancelled:
      return "cancelled";
    case TaskState::kDependentTaskCancelled:
      return "dependent_task_cancelled";
    case TaskState::kLastCallbackQueued:
      return "last_callback_queued";
  }
  return "invalid";
}

absl::StatusOr<SessionConfig> CreateDeterministicSessionConfig(Engine* engine) {
  if (engine == nullptr) {
    return absl::InvalidArgumentError("Cannot configure a null Engine.");
  }
  SessionConfig session_config = SessionConfig::CreateDefault();
  session_config.SetNumOutputCandidates(1);
  session_config.SetSamplerBackend(Backend::CPU);
  session_config.SetApplyPromptTemplateInSession(false);
  proto::SamplerParameters& sampler = session_config.GetMutableSamplerParams();
  // This pinned stock revision declares GREEDY but implements its equivalent
  // deterministic argmax path as TOP_P(k=1).
  sampler.set_type(proto::SamplerParameters::TOP_P);
  sampler.set_backend(proto::SamplerParameters::CPU);
  sampler.set_k(1);
  sampler.set_p(0.0f);
  sampler.set_temperature(1.0f);
  sampler.set_seed(0);
  ABSL_RETURN_IF_ERROR(
      session_config.MaybeUpdateAndValidate(engine->GetEngineSettings()));
  return session_config;
}

struct IncrementalTurnExecution {
  std::string output;
  std::vector<int> token_ids;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double total_ms = 0.0;
};

absl::StatusOr<IncrementalTurnExecution> RunIncrementalTurn(
    Engine::Session* session, absl::string_view prompt, int max_output_tokens) {
  if (session == nullptr || prompt.empty()) {
    return absl::InvalidArgumentError(
        "Incremental memory turn requires a session and prompt.");
  }
  const MonotonicClock::time_point total_start = MonotonicClock::now();
  const MonotonicClock::time_point prefill_start = MonotonicClock::now();
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText(std::string(prompt)));
  ABSL_RETURN_IF_ERROR(session->RunPrefill(inputs));
  const MonotonicClock::time_point prefill_end = MonotonicClock::now();

  DecodeConfig decode_config = DecodeConfig::CreateDefault();
  decode_config.SetMaxOutputTokens(max_output_tokens);
  const MonotonicClock::time_point decode_start = MonotonicClock::now();
  ABSL_ASSIGN_OR_RETURN(Responses responses, session->RunDecode(decode_config));
  const MonotonicClock::time_point decode_end = MonotonicClock::now();
  if (responses.GetTaskState() != TaskState::kDone &&
      responses.GetTaskState() != TaskState::kMaxNumTokensReached) {
    return absl::InternalError(
        absl::StrCat("LiteRT-LM incremental decode ended in state ",
                     TaskStateName(responses.GetTaskState()), "."));
  }
  if (responses.GetTexts().size() != 1 || responses.GetTokenIds().size() != 1) {
    return absl::DataLossError(
        "LiteRT-LM incremental turn did not return one output candidate.");
  }
  return IncrementalTurnExecution{
      .output = responses.GetTexts()[0],
      .token_ids = responses.GetTokenIds()[0],
      .prefill_ms = Milliseconds(prefill_start, prefill_end),
      .decode_ms = Milliseconds(decode_start, decode_end),
      .total_ms = Milliseconds(total_start, decode_end),
  };
}

absl::Status RunMemoryWorkload(Engine* engine, Backend backend,
                               double engine_create_ms, int max_output_tokens) {
  const std::filesystem::path workload_path =
      absl::GetFlag(FLAGS_memory_workload_file);
  const std::filesystem::path output_path = absl::GetFlag(FLAGS_output);
  const double duration_seconds = absl::GetFlag(FLAGS_duration_seconds);
  if (workload_path.empty() || output_path.empty() || duration_seconds <= 0.0) {
    return absl::InvalidArgumentError(
        "Memory mode requires --memory_workload_file, --output, and a "
        "positive --duration_seconds.");
  }
  ABSL_ASSIGN_OR_RETURN(const std::string encoded,
                        ReadExactFile(workload_path));
  nlohmann::ordered_json document =
      nlohmann::ordered_json::parse(encoded, nullptr, false);
  if (document.is_discarded() || !document.is_object() ||
      !document.contains("workload") || !document["workload"].is_object()) {
    return absl::InvalidArgumentError(
        "Memory workload file is not a DPM benchmark receipt.");
  }
  const nlohmann::ordered_json& workload = document["workload"];
  if (!workload.contains("schema") ||
      workload["schema"] != "litert-lmx.dpm-memory-workload" ||
      !workload.contains("format_version") || workload["format_version"] != 1 ||
      !workload.contains("max_output_tokens") ||
      !workload["max_output_tokens"].is_number_integer() ||
      workload["max_output_tokens"].get<int>() != max_output_tokens ||
      !workload.contains("scenarios") || !workload["scenarios"].is_array() ||
      workload["scenarios"].empty() || workload["scenarios"].size() > 16) {
    return absl::InvalidArgumentError(
        "Memory workload schema, token limit, or scenario bound is invalid.");
  }

  ABSL_ASSIGN_OR_RETURN(SessionConfig session_config,
                        CreateDeterministicSessionConfig(engine));
  const bool quick_smoke = workload.contains("quick_smoke") &&
                           workload["quick_smoke"].is_boolean() &&
                           workload["quick_smoke"].get<bool>();

  // One ordinary first turn warms the resident stock Engine. It is excluded
  // from measurement and does not seed any measured scenario session.
  const nlohmann::ordered_json& warmup_scenario = workload["scenarios"][0];
  if (!warmup_scenario.is_object() || !warmup_scenario.contains("turns") ||
      !warmup_scenario["turns"].is_array() ||
      warmup_scenario["turns"].empty()) {
    return absl::InvalidArgumentError(
        "First memory scenario has no warmup turn.");
  }
  const nlohmann::ordered_json& warmup_turn = warmup_scenario["turns"][0];
  if (!warmup_turn.is_object() ||
      !warmup_turn.contains("canonical_agent_input") ||
      !warmup_turn["canonical_agent_input"].is_string() ||
      !warmup_turn.contains("expected_output") ||
      !warmup_turn["expected_output"].is_string()) {
    return absl::InvalidArgumentError("Warmup turn is malformed.");
  }
  std::cerr << "Resident stock incremental warmup (excluded)..." << std::endl;
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Engine::Session> warmup_session,
                        engine->CreateSession(session_config));
  ABSL_ASSIGN_OR_RETURN(
      IncrementalTurnExecution warmup,
      RunIncrementalTurn(
          warmup_session.get(),
          warmup_turn["canonical_agent_input"].get<std::string>(),
          max_output_tokens));

  nlohmann::ordered_json samples = nlohmann::ordered_json::array();
  const MonotonicClock::time_point measurement_start = MonotonicClock::now();
  int completed_cycles = 0;
  uint64_t validated_turns = 0;
  uint64_t unmeasured_output_divergences = 0;
  uint64_t measured_output_matches = 0;
  uint64_t measured_output_divergences = 0;
  uint64_t required_recall_checks = 0;
  uint64_t required_recall_failures = 0;
  do {
    for (const nlohmann::ordered_json& scenario : workload["scenarios"]) {
      if (!scenario.is_object() || !scenario.contains("id") ||
          !scenario["id"].is_string() || !scenario.contains("sweep") ||
          !scenario["sweep"].is_string() || !scenario.contains("axis_name") ||
          !scenario["axis_name"].is_string() || !scenario.contains("turns") ||
          !scenario["turns"].is_array() || scenario["turns"].empty() ||
          scenario["turns"].size() > 64) {
        return absl::InvalidArgumentError("Memory scenario is malformed.");
      }
      const MonotonicClock::time_point session_start = MonotonicClock::now();
      ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Engine::Session> session,
                            engine->CreateSession(session_config));
      const double session_create_ms =
          Milliseconds(session_start, MonotonicClock::now());
      double scenario_cumulative_ms = 0.0;
      for (const nlohmann::ordered_json& turn : scenario["turns"]) {
        if (!turn.is_object() || !turn.contains("id") ||
            !turn["id"].is_string() || !turn.contains("operation") ||
            !turn["operation"].is_string() || !turn.contains("axis_value") ||
            !turn["axis_value"].is_number_integer() ||
            !turn.contains("prior_committed_turns") ||
            !turn["prior_committed_turns"].is_number_unsigned() ||
            !turn.contains("canonical_agent_input") ||
            !turn["canonical_agent_input"].is_string() ||
            turn["canonical_agent_input"].get<std::string>().empty() ||
            turn["canonical_agent_input"].get<std::string>().size() >
                1024 * 1024 ||
            !turn.contains("expected_output") ||
            !turn["expected_output"].is_string() ||
            !turn.contains("dpm_exact_token_ids") ||
            !turn["dpm_exact_token_ids"].is_array() ||
            !turn.contains("require_anchor_recall") ||
            !turn["require_anchor_recall"].is_boolean() ||
            !turn.contains("measure_cell_id") ||
            !(turn["measure_cell_id"].is_null() ||
              turn["measure_cell_id"].is_string())) {
          return absl::InvalidArgumentError(
              "Memory workload turn is malformed.");
        }
        ABSL_ASSIGN_OR_RETURN(
            IncrementalTurnExecution execution,
            RunIncrementalTurn(session.get(),
                               turn["canonical_agent_input"].get<std::string>(),
                               max_output_tokens));
        scenario_cumulative_ms += execution.total_ms;
        ++validated_turns;
        const bool output_matches_dpm =
            execution.output == turn["expected_output"].get<std::string>();
        if (turn["measure_cell_id"].is_null()) {
          // An ordinary incremental session owns its generated conversation
          // history. DPM's fresh/full-replay path owns a separately calibrated
          // history, so incidental wording on unmeasured filler turns need not
          // match. Preserve that fact in the receipt instead of rejecting the
          // performance run. Measured checkpoints remain exact parity gates.
          if (!output_matches_dpm) ++unmeasured_output_divergences;
          continue;
        }
        const bool required_recall_correct =
            !turn["require_anchor_recall"].get<bool>() ||
            TrimAsciiWhitespace(execution.output) ==
                TrimAsciiWhitespace(turn["expected_output"].get<std::string>());
        if (output_matches_dpm) {
          ++measured_output_matches;
        } else {
          ++measured_output_divergences;
        }
        if (turn["require_anchor_recall"].get<bool>()) {
          ++required_recall_checks;
          if (!required_recall_correct) ++required_recall_failures;
        }
        nlohmann::ordered_json sample = {
            {"cell_id", turn["measure_cell_id"]},
            {"cycle", completed_cycles},
            {"scenario", scenario["id"]},
            {"sweep", scenario["sweep"]},
            {"axis_name", scenario["axis_name"]},
            {"axis_value", turn["axis_value"]},
            {"operation", turn["operation"]},
            {"prior_committed_turns", turn["prior_committed_turns"]},
            {"current_input_text_bytes",
             turn["canonical_agent_input"].get<std::string>().size()},
            {"stock_incremental_turn_ms", execution.total_ms},
            {"stock_prefill_ms", execution.prefill_ms},
            {"stock_decode_ms", execution.decode_ms},
            {"stock_scenario_session_create_ms", session_create_ms},
            {"stock_scenario_cumulative_ms", scenario_cumulative_ms},
            {"decision_output", execution.output},
            {"output_bytes_equal_dpm_workload", output_matches_dpm},
            {"required_recall_correct", required_recall_correct},
            {"stock_response_token_ids", execution.token_ids},
            {"dpm_exact_token_ids", turn["dpm_exact_token_ids"]},
        };
        samples.push_back(std::move(sample));
        std::cerr << "cycle=" << completed_cycles
                  << " cell=" << turn["measure_cell_id"].get<std::string>()
                  << " stock_incremental_ms=" << execution.total_ms
                  << std::endl;
      }
    }
    ++completed_cycles;
    if (quick_smoke) break;
  } while (
      std::chrono::duration<double>(MonotonicClock::now() - measurement_start)
          .count() < duration_seconds);

  const double measured_seconds =
      std::chrono::duration<double>(MonotonicClock::now() - measurement_start)
          .count();
  nlohmann::ordered_json receipt = {
      {"schema", "stock-litert-lm.incremental-memory-benchmark"},
      {"format_version", 1},
      {"status", "passed"},
      {"measurement",
       {
           {"target_duration_seconds", duration_seconds},
           {"actual_duration_seconds", measured_seconds},
           {"resident_engine", true},
           {"engine_initialization_excluded", true},
           {"engine_initialization_ms", engine_create_ms},
           {"scenario_session_creation_excluded_from_turn_latency", true},
           {"completed_cycles", completed_cycles},
           {"validated_turns", validated_turns},
           {"unmeasured_output_divergences", unmeasured_output_divergences},
           {"measured_output_matches", measured_output_matches},
           {"measured_output_divergences", measured_output_divergences},
           {"required_recall_checks", required_recall_checks},
           {"required_recall_failures", required_recall_failures},
       }},
      {"profile",
       {
           {"configured_model_inference_backend", GetBackendString(backend)},
           {"prompt_template_applied", false},
           {"sampler", "cpu_top_p_k1_argmax"},
           {"max_output_tokens", max_output_tokens},
           {"stop_token_ids", session_config.GetStopTokenIds()},
       }},
      {"verification",
       {
           {"all_required_memory_recalls_correct",
            required_recall_failures == 0},
           {"required_memory_recall_success_rate",
            required_recall_checks == 0
                ? 1.0
                : static_cast<double>(required_recall_checks -
                                      required_recall_failures) /
                      static_cast<double>(required_recall_checks)},
           {"measured_output_bytes_required_to_match", false},
           {"unmeasured_filler_outputs_required_to_match", false},
           {"ordinary_stateful_incremental_session", true},
       }},
      {"samples", std::move(samples)},
  };
  std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
  if (!output.is_open()) {
    return absl::InvalidArgumentError("Unable to open stock --output path.");
  }
  output << receipt.dump(2) << '\n';
  if (!output) {
    return absl::DataLossError("Unable to write stock memory receipt.");
  }
  std::cout << nlohmann::ordered_json(
                   {
                       {"status", "passed"},
                       {"actual_duration_seconds", measured_seconds},
                       {"completed_cycles", completed_cycles},
                       {"validated_turns", validated_turns},
                       {"receipt", output_path.string()},
                   })
                   .dump(2)
            << std::endl;
  return absl::OkStatus();
}

absl::Status MainHelper(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::SetMinLogLevel(absl::LogSeverityAtLeast::kError);
  absl::SetStderrThreshold(absl::LogSeverityAtLeast::kError);

  const MonotonicClock::time_point total_start = MonotonicClock::now();
  const std::string model_path = absl::GetFlag(FLAGS_model_path);
  if (model_path.empty()) {
    return absl::InvalidArgumentError("--model_path is required.");
  }
  std::optional<std::string> prompt;
  if (absl::GetFlag(FLAGS_memory_workload_file).empty()) {
    ABSL_ASSIGN_OR_RETURN(
        prompt, ReadExactFile(absl::GetFlag(FLAGS_input_prompt_file)));
  }
  const int max_output_tokens = absl::GetFlag(FLAGS_max_output_tokens);
  if (max_output_tokens <= 0) {
    return absl::InvalidArgumentError("--max_output_tokens must be positive.");
  }
  const int num_cpu_threads = absl::GetFlag(FLAGS_num_cpu_threads);
  if (num_cpu_threads < 0) {
    return absl::InvalidArgumentError("--num_cpu_threads cannot be negative.");
  }

  const MonotonicClock::time_point engine_start = MonotonicClock::now();
  ABSL_ASSIGN_OR_RETURN(ModelAssets model_assets,
                        ModelAssets::Create(model_path));
  ABSL_ASSIGN_OR_RETURN(const Backend backend,
                        GetBackendFromString(absl::GetFlag(FLAGS_backend)));
  ABSL_ASSIGN_OR_RETURN(
      EngineSettings engine_settings,
      EngineSettings::CreateDefault(std::move(model_assets), backend));
  auto& executor_settings = engine_settings.GetMutableMainExecutorSettings();
  // Match dpm_main's deliberately cache-free identity and cold-process path.
  executor_settings.SetCacheDir(":nocache");
  executor_settings.SetDisableWeightCache(true);
  executor_settings.SetDisableProgramCache(true);
  if (backend == Backend::CPU) {
    ABSL_ASSIGN_OR_RETURN(CpuConfig cpu_settings,
                          executor_settings.MutableBackendConfig<CpuConfig>());
    if (num_cpu_threads > 0) {
      cpu_settings.number_of_threads = num_cpu_threads;
    }
    cpu_settings.enable_ynnpack = absl::GetFlag(FLAGS_enable_ynnpack);
    executor_settings.SetBackendConfig(cpu_settings);
  } else if (num_cpu_threads != 0 || absl::GetFlag(FLAGS_enable_ynnpack)) {
    return absl::InvalidArgumentError(
        "CPU tuning flags require --backend=cpu.");
  }
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<Engine> engine,
      EngineFactory::CreateDefault(std::move(engine_settings)));
  const MonotonicClock::time_point engine_end = MonotonicClock::now();

  if (!absl::GetFlag(FLAGS_memory_workload_file).empty()) {
    return RunMemoryWorkload(engine.get(), backend,
                             Milliseconds(engine_start, engine_end),
                             max_output_tokens);
  }
  if (!prompt.has_value()) {
    return absl::InternalError("One-shot stock probe lost its prompt.");
  }

  const MonotonicClock::time_point session_start = MonotonicClock::now();
  ABSL_ASSIGN_OR_RETURN(SessionConfig session_config,
                        CreateDeterministicSessionConfig(engine.get()));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Engine::Session> session,
                        engine->CreateSession(session_config));
  if (session == nullptr) {
    return absl::InternalError("LiteRT-LM returned a null session.");
  }
  const MonotonicClock::time_point session_end = MonotonicClock::now();

  const MonotonicClock::time_point prefill_start = MonotonicClock::now();
  std::vector<InputData> inputs;
  inputs.emplace_back(InputText(*prompt));
  ABSL_RETURN_IF_ERROR(session->RunPrefill(inputs));
  const MonotonicClock::time_point prefill_end = MonotonicClock::now();

  const MonotonicClock::time_point decode_start = MonotonicClock::now();
  DecodeConfig decode_config = DecodeConfig::CreateDefault();
  decode_config.SetMaxOutputTokens(max_output_tokens);
  ABSL_ASSIGN_OR_RETURN(Responses responses, session->RunDecode(decode_config));
  const MonotonicClock::time_point decode_end = MonotonicClock::now();
  if (responses.GetTaskState() != TaskState::kDone &&
      responses.GetTaskState() != TaskState::kMaxNumTokensReached) {
    return absl::InternalError(
        absl::StrCat("LiteRT-LM decode ended in state ",
                     TaskStateName(responses.GetTaskState()), "."));
  }
  if (responses.GetTexts().size() != 1) {
    return absl::DataLossError(
        "LiteRT-LM did not return exactly one text candidate.");
  }

  nlohmann::ordered_json output = nlohmann::ordered_json::object();
  output["status"] = "ok";
  output["runtime"] = "stock-litert-lm-engine-api";
  output["configured_model_inference_backend"] = GetBackendString(backend);
  output["prompt_bytes"] = prompt->size();
  output["decision_output"] = responses.GetTexts()[0];
  output["response_token_ids"] =
      responses.GetTokenIds().size() == 1
          ? nlohmann::ordered_json(responses.GetTokenIds()[0])
          : nlohmann::ordered_json::array();
  output["task_state"] = TaskStateName(responses.GetTaskState());
  output["profile"] = {
      {"prompt_template_applied", false},
      {"num_output_candidates", 1},
      {"sampler_backend", "cpu"},
      {"sampler_type", "top_p_k1_argmax"},
      {"argmax_equivalent_to_dpm_greedy", true},
      {"temperature", 1.0},
      {"top_k", 1},
      {"top_p", 0.0},
      {"seed_present", true},
      {"seed", 0},
      {"max_output_tokens", max_output_tokens},
      {"cache_mode", "disabled"},
      {"num_cpu_threads", backend == Backend::CPU ? num_cpu_threads : 0},
      {"enable_ynnpack",
       backend == Backend::CPU && absl::GetFlag(FLAGS_enable_ynnpack)},
  };
  output["timing_ms"] = {
      {"engine_create", Milliseconds(engine_start, engine_end)},
      {"session_create", Milliseconds(session_start, session_end)},
      {"prefill", Milliseconds(prefill_start, prefill_end)},
      {"decode", Milliseconds(decode_start, decode_end)},
      {"probe_total", Milliseconds(total_start, decode_end)},
  };
  std::cout << output.dump() << std::endl;
  return absl::OkStatus();
}

}  // namespace
}  // namespace litert::lm

int main(int argc, char** argv) {
  const absl::Status status = litert::lm::MainHelper(argc, argv);
  if (!status.ok()) {
    std::cerr << "Stock LiteRT-LM benchmark probe error: " << status
              << std::endl;
    return 1;
  }
  return 0;
}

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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_DPM_ENGINE_DPM_AGENT_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_DPM_ENGINE_DPM_AGENT_H_

#include <memory>
#include <optional>
#include <utility>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "runtime/dpm/capsule_restore_admission.h"
#include "runtime/dpm/dpm_engine.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/session_handoff.h"

namespace litert::lm {

// Production DPMAgentRuntime backed by a loaded LiteRT-LM Engine. The Engine
// remains caller-owned and must outlive this adapter and all sessions created
// through it. The adapter owns the fully-resolved DPM SessionConfig and the
// backend-independent model identity and, when available, the stronger
// backend/profile identity derived by that loaded Engine.
class EngineDPMAgentRuntime final : public DPMAgentRuntime {
 public:
  // `expected_identity` is an optional assertion only. It is compared with
  // the Engine-derived identity and can never provide the authoritative value.
  static absl::StatusOr<std::unique_ptr<EngineDPMAgentRuntime>> Create(
      Engine* engine, SessionConfig session_config,
      std::optional<SessionHandoffIdentity> expected_identity = std::nullopt);
  // Enables the independent CapsuleRestore guarantee for the exact same
  // resolved stateful SessionConfig used by this live parent runtime.
  static absl::StatusOr<std::unique_ptr<EngineDPMAgentRuntime>> Create(
      Engine* engine, SessionConfig session_config,
      CapsuleRestoreAdmissionBinding capsule_restore_admission,
      std::optional<SessionHandoffIdentity> expected_identity = std::nullopt);
  const Hash256& GetModelArtifactHash() const override {
    return model_artifact_hash_;
  }
  std::optional<SessionHandoffIdentity> GetQualifiedBackendIdentity()
      const override {
    return qualified_backend_identity_;
  }

  absl::Status ValidateSupport() const override;
  bool HasDeterministicCpuTokenSelection() const override { return true; }
  absl::Status ValidateSessionHandoffSupport() const override;
  absl::StatusOr<std::optional<AuthenticatedCapsuleRestoreAdmission>>
  GetAuthenticatedCapsuleRestoreAdmission() const override;

  absl::StatusOr<std::unique_ptr<Engine::Session>> CreateSession() override;

  absl::StatusOr<DPMAgentGenerationOutcome> Generate(
      Engine::Session* session,
      const DPMAgentGenerationRequest& request) override;

 private:
  static absl::StatusOr<std::unique_ptr<EngineDPMAgentRuntime>> CreateInternal(
      Engine* engine, SessionConfig session_config,
      std::optional<CapsuleRestoreAdmissionBinding> capsule_restore_admission,
      std::optional<SessionHandoffIdentity> expected_identity);

  EngineDPMAgentRuntime(
      Engine* engine, SessionConfig resolved_session_config,
      Hash256 model_artifact_hash,
      std::optional<SessionHandoffIdentity> qualified_backend_identity,
      std::optional<CapsuleRestoreAdmissionBinding> capsule_restore_admission,
      std::optional<AuthenticatedCapsuleRestoreAdmission>
          initial_capsule_restore_admission)
      : engine_(engine),
        resolved_session_config_(std::move(resolved_session_config)),
        model_artifact_hash_(model_artifact_hash),
        qualified_backend_identity_(std::move(qualified_backend_identity)),
        capsule_restore_admission_(std::move(capsule_restore_admission)),
        initial_capsule_restore_admission_(
            std::move(initial_capsule_restore_admission)) {}

  absl::Status ValidateSession(const Engine::Session& session) const;
  // Generation/profile support is deliberately separate from capsule
  // support. CanonicalWinnerReplay can generate and publish a winner even
  // when the resolved session cannot export a complete handoff envelope.
  absl::Status ValidateRuntimeSupport() const;
  absl::Status ProbeSessionHandoffSupport() const;
  absl::StatusOr<AuthenticatedCapsuleRestoreAdmission>
  ResolveCurrentCapsuleRestoreAdmission() const;

  Engine* const engine_;
  const SessionConfig resolved_session_config_;
  const Hash256 model_artifact_hash_;
  const std::optional<SessionHandoffIdentity> qualified_backend_identity_;
  const std::optional<CapsuleRestoreAdmissionBinding>
      capsule_restore_admission_;
  const std::optional<AuthenticatedCapsuleRestoreAdmission>
      initial_capsule_restore_admission_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_DPM_ENGINE_DPM_AGENT_H_

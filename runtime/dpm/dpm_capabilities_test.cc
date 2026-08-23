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

#include "runtime/dpm/dpm_capabilities.h"

#include <cstdint>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "gtest/gtest.h"               // from @com_google_googletest
#include "runtime/platform/hash/hasher.h"
#include "runtime/platform/hash/sha256_hasher.h"

namespace litert::lm {
namespace {

Hash256 Digest(absl::string_view value) {
  Sha256Hasher hasher;
  hasher.Update(value);
  return hasher.Finalize();
}

DPMStageCapabilities ValidCapabilities(DPMCapabilityStage stage) {
  return DPMStageCapabilities{
      .stage = stage,
      .replay_mode = DPMReplayMode::kCanonicalWinnerReplay,
      .model_artifact_hash = Digest("model"),
      .max_output_tokens = 32,
  };
}

TEST(DPMCapabilitiesTest,
     WinnerReplayDoesNotRequireQualifiedBackendIdentity) {
  DPMStageCapabilities capabilities =
      ValidCapabilities(DPMCapabilityStage::kAgentDecision);
  EXPECT_TRUE(ValidateDPMStageCapabilities(capabilities).ok());

  capabilities.qualified_backend_identity = SessionHandoffIdentity{
      .model_artifact_hash = capabilities.model_artifact_hash,
      .runtime_artifact_hash = Digest("runtime"),
      .inference_profile_hash = Digest("profile"),
  };
  EXPECT_TRUE(ValidateDPMStageCapabilities(capabilities).ok());
}

TEST(DPMCapabilitiesTest, ProductPropertiesRemainStageSpecific) {
  DPMStageCapabilities projection =
      ValidCapabilities(DPMCapabilityStage::kProjection);
  projection.deterministic_structured_memory = true;
  EXPECT_TRUE(ValidateDPMStageCapabilities(projection).ok());

  projection.deterministic_cpu_token_selection = true;
  EXPECT_FALSE(ValidateDPMStageCapabilities(projection).ok());

  DPMStageCapabilities agent =
      ValidCapabilities(DPMCapabilityStage::kAgentDecision);
  agent.deterministic_cpu_token_selection = true;
  EXPECT_TRUE(ValidateDPMStageCapabilities(agent).ok());

  agent.deterministic_structured_memory = true;
  EXPECT_FALSE(ValidateDPMStageCapabilities(agent).ok());
}

TEST(DPMCapabilitiesTest,
     PendingEmbeddingsBlockCapsulesButNotOrdinaryAgentInference) {
  const DPMFeatureRestriction* pending_embeddings = nullptr;
  for (const DPMFeatureRestriction& restriction : GetDPMFeatureRestrictions()) {
    if (restriction.feature == DPMRestrictedFeature::kPendingEmbeddings) {
      pending_embeddings = &restriction;
      break;
    }
  }
  ASSERT_NE(pending_embeddings, nullptr);

  EXPECT_EQ(pending_embeddings->blocked_scopes &
                DPMCapabilityScopeBit(DPMCapabilityScope::kAgentDecision),
            0u);
  EXPECT_NE(pending_embeddings->blocked_scopes &
                DPMCapabilityScopeBit(DPMCapabilityScope::kExactRegeneration),
            0u);
  EXPECT_NE(pending_embeddings->blocked_scopes &
                DPMCapabilityScopeBit(DPMCapabilityScope::kCapsuleRestore),
            0u);
}

}  // namespace
}  // namespace litert::lm

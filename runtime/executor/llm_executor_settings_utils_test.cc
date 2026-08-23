// Copyright 2025 The ODML Authors.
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

#include "runtime/executor/llm_executor_settings_utils.h"

#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/c/options/litert_gpu_options.h"  // from @litert
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/util/file_util.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::StrEq;
using ::testing::status::IsOkAndHolds;
using ::testing::status::StatusIs;

TEST(LlmExecutorSettingsUtilsTest,
     ExplicitSessionCpuSamplerOverridesGpuModelBackend) {
  auto model_assets = ModelAssets::Create("ordinary-gpu-model.litertlm");
  ASSERT_TRUE(model_assets.ok()) << model_assets.status();
  auto settings =
      LlmExecutorSettings::CreateDefault(*model_assets, Backend::GPU);
  ASSERT_TRUE(settings.ok()) << settings.status();
  proto::SamplerParameters sampler_params;
  sampler_params.set_backend(proto::SamplerParameters::CPU);

  EXPECT_THAT(GetSamplerBackend(*settings, sampler_params),
              IsOkAndHolds(Backend::CPU));
}

TEST(LlmExecutorSettingsUtilsTest,
     UnspecifiedSessionSamplerUsesConfiguredModelDefault) {
  auto model_assets = ModelAssets::Create("ordinary-gpu-model.litertlm");
  ASSERT_TRUE(model_assets.ok()) << model_assets.status();
  auto settings =
      LlmExecutorSettings::CreateDefault(*model_assets, Backend::GPU);
  ASSERT_TRUE(settings.ok()) << settings.status();
  proto::SamplerParameters sampler_params;

  EXPECT_THAT(GetSamplerBackend(*settings, sampler_params),
              IsOkAndHolds(Backend::GPU));
}

}  // namespace
}  // namespace litert::lm

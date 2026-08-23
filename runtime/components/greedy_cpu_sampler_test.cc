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

#include "runtime/components/greedy_cpu_sampler.h"

#include <array>
#include <cstdint>

#include "absl/types/span.h"  // from @com_google_absl
#include "gtest/gtest.h"      // from @com_google_googletest
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/convert_tensor_buffer.h"

namespace litert::lm {
namespace {

TEST(GreedyCpuSamplerTest, ReadsLogicalBytesFromStridedGpuStyleLogits) {
  // The physical allocation has padding between vocabulary elements, but a
  // TensorBuffer read lock exposes its logical packed payload to the host.
  auto logits = TensorBuffer::CreateManagedHostMemory(
      RankedTensorType(
          ElementType::Float32,
          Layout(Dimensions{1, 1, 4}, Strides{8, 8, 2})),
      /*buffer_size=*/7 * sizeof(float));
  ASSERT_TRUE(logits.HasValue()) << logits.Error();
  const std::array<float, 4> values = {0.25f, 3.0f, 9.0f, 4.0f};
  ASSERT_TRUE(logits->Write<float>(absl::MakeConstSpan(values)).HasValue());

  const std::array<int32_t, 1> initial_id = {-1};
  auto ids = CopyToTensorBuffer<int32_t>(absl::MakeConstSpan(initial_id),
                                         Dimensions{1});
  ASSERT_TRUE(ids.HasValue()) << ids.Error();
  proto::SamplerParameters parameters;
  parameters.set_type(proto::SamplerParameters::GREEDY);
  parameters.set_backend(proto::SamplerParameters::CPU);
  auto sampler = GreedyCpuSampler::Create(/*batch_size=*/1,
                                          /*sequence_size=*/1, parameters);
  ASSERT_TRUE(sampler.ok()) << sampler.status();

  EXPECT_TRUE((*sampler)
                  ->SampleToIdAndScoreBuffer(*logits, *ids,
                                             /*scores_tensor=*/nullptr)
                  .ok());
  auto selected = CopyFromTensorBuffer<int32_t>(*ids);
  ASSERT_TRUE(selected.HasValue()) << selected.Error();
  ASSERT_EQ(selected->size(), 1);
  EXPECT_EQ((*selected)[0], 2);
}

}  // namespace
}  // namespace litert::lm

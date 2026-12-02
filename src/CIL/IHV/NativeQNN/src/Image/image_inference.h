/* Copyright (c) 2026 Qualcomm Innovation Center, Inc. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "../../../IHV.h"
#include "../base_inference.h"
#include "Genie/GenieCommon.h"
#include "Genie/GenieNode.h"
#include "Genie/GeniePipeline.h"

namespace cil {
namespace IHV {
namespace infer {

// NativeQNN txt2img (Flux.2-Klein-4B): 3-node Genie pipeline
// (Qwen3 text encoder -> diffuser -> image decoder). NPU-only.
class ImageInference : public BaseInference {
 public:
  ImageInference(const std::string& model_path, const std::string& model_name,
                 const NativeQnnExecutionProviderSettings& ep_settings,
                 cil::Logger logger, const std::string& deps_dir);
  ~ImageInference();

  void Init(const nlohmann::json& model_config,
            std::optional<API_IHV_DeviceID_t> device_id);

  void Prepare() override;

  void Run(const std::string& prompt_json,
           std::function<void(unsigned, unsigned)> step_callback);

  void Reset() override;

  void Deinit() override;

  const uint8_t* GetOutputData() const;
  size_t GetOutputSize() const;
  uint32_t GetWidth() const;
  uint32_t GetHeight() const;
  uint32_t GetNumImages() const;

 private:
  static void ImageOutputCallback(const uint32_t* dimensions, uint32_t rank,
                                  size_t buffer_size, const void* buffer,
                                  const void* user_data);

  // Genie allocates the event buffer via the alloc callback; ProgressCallback frees it.
  static void ProgressAllocCallback(size_t size, const char** data);
  static void ProgressCallback(const char* event_json, const void* user_data);

  void FreeNodes();

  std::string model_folder_;

  std::function<void(unsigned, unsigned)> step_callback_;

  uint32_t width_ = 1024;
  uint32_t height_ = 1024;
  uint32_t steps_ = 4;
  int64_t seed_ = 0;
  // Authoritative image count (not seeds_.size()).
  uint32_t num_images_per_prompt_ = 1;
  // Cycled across images; empty => seed_ for all.
  std::vector<int64_t> seeds_;

  GeniePipeline_Handle_t pipeline_handle_ = nullptr;
  GenieNode_Handle_t qwen3_handle_ = nullptr;
  GenieNode_Handle_t diffuser_handle_ = nullptr;
  GenieNode_Handle_t image_decoder_handle_ = nullptr;
  bool pipeline_built_ = false;

  // GetNumImages() images back-to-back, each width_*height_*3 bytes.
  std::vector<uint8_t> output_buffer_;
  uint32_t num_generated_images_ = 0;
};

}  // namespace infer
}  // namespace IHV
}  // namespace cil

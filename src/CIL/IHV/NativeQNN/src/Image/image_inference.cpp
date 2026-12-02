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

#include "image_inference.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>

namespace fs = std::filesystem;

namespace cil {
namespace IHV {
namespace infer {

namespace {

std::string ReadFileToString(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return "";
  std::string contents((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
  return contents;
}

// Replaces "${MODEL_FOLDER}" in every string scalar with model_folder.
void SubstituteModelFolder(nlohmann::json& node, const std::string& model_folder) {
  if (node.is_object()) {
    for (auto& [_, v] : node.items()) SubstituteModelFolder(v, model_folder);
  } else if (node.is_array()) {
    for (auto& v : node) SubstituteModelFolder(v, model_folder);
  } else if (node.is_string()) {
    std::string s = node.get<std::string>();
    const std::string key = "${MODEL_FOLDER}";
    size_t pos = 0;
    bool replaced = false;
    while ((pos = s.find(key, pos)) != std::string::npos) {
      s.replace(pos, key.size(), model_folder);
      pos += model_folder.size();
      replaced = true;
    }
    if (replaced) node = std::move(s);
  }
}

}  // namespace

ImageInference::ImageInference(
    const std::string& model_path, const std::string& model_name,
    const NativeQnnExecutionProviderSettings& ep_settings,
    cil::Logger logger, const std::string& /*deps_dir*/)
    : BaseInference(model_path, model_name, ep_settings, logger) {
  model_folder_ =
      fs::absolute(model_path).parent_path().string();
  SetDeviceType(ep_settings.GetDeviceType());
}

ImageInference::~ImageInference() { FreeNodes(); }

void ImageInference::ImageOutputCallback(const uint32_t* dimensions,
                                         uint32_t rank, size_t buffer_size,
                                         const void* buffer,
                                         const void* user_data) {
  if (buffer == nullptr || buffer_size == 0) return;
  auto* self = const_cast<ImageInference*>(
      static_cast<const ImageInference*>(user_data));

  // Width/height come from the output tensor (NHWC: [..., h, w, c]).
  uint32_t channels = 3;
  if (rank >= 3 && dimensions != nullptr) {
    self->height_ = dimensions[rank - 3];
    self->width_ = dimensions[rank - 2];
    channels = dimensions[rank - 1];
  }

  // float32 [-1,1] -> uint8 [0,255]. Appended: Run() executes once per seed.
  const size_t pixel_count =
      static_cast<size_t>(self->width_) * self->height_ * channels;
  if (pixel_count > 0 && buffer_size == pixel_count * sizeof(float)) {
    const auto* src = static_cast<const float*>(buffer);
    const size_t offset = self->output_buffer_.size();
    self->output_buffer_.resize(offset + pixel_count);
    for (size_t i = 0; i < pixel_count; ++i) {
      const float norm = (src[i] + 1.0f) * 0.5f;
      const float clamped = norm < 0.0f ? 0.0f : (norm > 1.0f ? 1.0f : norm);
      self->output_buffer_[offset + i] =
          static_cast<uint8_t>(clamped * 255.0f + 0.5f);
    }
    return;
  }

  const auto* src = static_cast<const uint8_t*>(buffer);
  self->output_buffer_.insert(self->output_buffer_.end(), src,
                              src + buffer_size);
}

void ImageInference::ProgressAllocCallback(size_t size, const char** data) {
  *data = new char[size];
}

// Event: {"node":"diffuser","signal":"begin"|"continue"|"end","step":N,"num-steps":N}
// "begin" carries no step and is not forwarded.
void ImageInference::ProgressCallback(const char* event_json,
                                      const void* user_data) {
  auto* self = const_cast<ImageInference*>(
      static_cast<const ImageInference*>(user_data));
  if (self->step_callback_) {
    try {
      const auto event = nlohmann::json::parse(event_json);
      if (event.value("signal", "") != "begin") {
        const unsigned step = event.value("step", 0u);
        const unsigned num_steps = event.value("num-steps", self->steps_);
        self->step_callback_(step, num_steps);
      }
    } catch (const std::exception&) {
      // Malformed event: drop it.
    }
  }
  delete[] event_json;
}

void ImageInference::Init(const nlohmann::json& model_config,
                          std::optional<API_IHV_DeviceID_t> /*device_id*/) {
  if (model_config.contains("image_generation")) {
    const auto& cfg = model_config["image_generation"];
    width_ = cfg.value("width", width_);
    height_ = cfg.value("height", height_);
    steps_ = cfg.value("num_inference_steps", steps_);
    if (cfg.contains("seed")) {
      seed_ = cfg["seed"].get<int64_t>();
    }
    num_images_per_prompt_ = cfg.value("num_images_per_prompt", num_images_per_prompt_);
    seeds_.clear();
    if (cfg.contains("seeds")) {
      seeds_ = cfg["seeds"].get<std::vector<int64_t>>();
    }
  }

  if (device_type_ != "NPU") {
    error_message_ =
        "Unsupported device_type '" + device_type_ + "' for txt2img; only "
        "NPU is supported";
    logger_(cil::LogLevel::kFatal, error_message_);
    return;
  }

  if (pipeline_built_) return;

  GeniePipelineConfig_Handle_t pipeline_config = nullptr;
  if (GENIE_STATUS_SUCCESS !=
      GeniePipelineConfig_createFromJson("", &pipeline_config)) {
    error_message_ = "Failed to create pipeline config";
    logger_(cil::LogLevel::kFatal, error_message_);
    return;
  }
  if (GENIE_STATUS_SUCCESS !=
      GeniePipeline_create(pipeline_config, &pipeline_handle_)) {
    GeniePipelineConfig_free(pipeline_config);
    error_message_ = "Failed to create pipeline";
    logger_(cil::LogLevel::kFatal, error_message_);
    return;
  }
  GeniePipelineConfig_free(pipeline_config);

  // Node configs live beside the model file.
  struct NodeSpec {
    const char* config_filename;
    GenieNode_Handle_t* handle;
  };
  const NodeSpec node_specs[] = {
      {"qwen3-text-encoder.json", &qwen3_handle_},
      {"diffuser-inference.json", &diffuser_handle_},
      {"image-decoder.json", &image_decoder_handle_},
  };

  for (const auto& spec : node_specs) {
    const fs::path config_path = fs::path(model_folder_) / spec.config_filename;
    const std::string config_str = ReadFileToString(config_path);
    if (config_str.empty()) {
      error_message_ = std::string(spec.config_filename) + " not found in " +
                       model_folder_;
      logger_(cil::LogLevel::kFatal, error_message_);
      FreeNodes();
      return;
    }

    std::string substituted_config_str;
    try {
      nlohmann::json node_config_json = nlohmann::json::parse(config_str);
      SubstituteModelFolder(node_config_json, model_folder_);
      substituted_config_str = node_config_json.dump();
    } catch (const std::exception& e) {
      error_message_ = std::string("Failed to parse ") + spec.config_filename +
                       ": " + e.what();
      logger_(cil::LogLevel::kFatal, error_message_);
      FreeNodes();
      return;
    }

    GenieNodeConfig_Handle_t node_config = nullptr;
    if (GENIE_STATUS_SUCCESS !=
        GenieNodeConfig_createFromJson(substituted_config_str.c_str(),
                                       &node_config)) {
      error_message_ =
          std::string("Failed to create node config from ") +
          spec.config_filename;
      logger_(cil::LogLevel::kFatal, error_message_);
      FreeNodes();
      return;
    }
    const Genie_Status_t create_status =
        GenieNode_create(node_config, spec.handle);
    GenieNodeConfig_free(node_config);
    if (GENIE_STATUS_SUCCESS != create_status) {
      error_message_ =
          std::string("Failed to create node from ") + spec.config_filename;
      logger_(cil::LogLevel::kFatal, error_message_);
      FreeNodes();
      return;
    }
  }

  if (GENIE_STATUS_SUCCESS !=
      GenieNode_setEmbeddingCallback(image_decoder_handle_,
                                     GENIE_NODE_IMAGE_DECODER_IMAGE_OUTPUT,
                                     &ImageInference::ImageOutputCallback)) {
    error_message_ = "Failed to set image decoder output callback";
    logger_(cil::LogLevel::kFatal, error_message_);
    FreeNodes();
    return;
  }

  if (GENIE_STATUS_SUCCESS !=
      GenieNode_setProgressCallback(diffuser_handle_,
                                    &ImageInference::ProgressAllocCallback,
                                    &ImageInference::ProgressCallback)) {
    error_message_ = "Failed to set diffuser progress callback";
    logger_(cil::LogLevel::kFatal, error_message_);
    FreeNodes();
    return;
  }

  // qwen3 -> diffuser -> imageDecoder
  if (GENIE_STATUS_SUCCESS != GeniePipeline_addNode(pipeline_handle_, qwen3_handle_) ||
      GENIE_STATUS_SUCCESS != GeniePipeline_addNode(pipeline_handle_, diffuser_handle_) ||
      GENIE_STATUS_SUCCESS !=
          GeniePipeline_addNode(pipeline_handle_, image_decoder_handle_)) {
    error_message_ = "Failed to add nodes to pipeline";
    logger_(cil::LogLevel::kFatal, error_message_);
    FreeNodes();
    return;
  }

  if (GENIE_STATUS_SUCCESS !=
      GeniePipeline_connect(pipeline_handle_, qwen3_handle_, GENIE_NODE_WILDCARD,
                            diffuser_handle_, GENIE_NODE_WILDCARD)) {
    error_message_ = "Failed to connect qwen3 -> diffuser";
    logger_(cil::LogLevel::kFatal, error_message_);
    FreeNodes();
    return;
  }
  if (GENIE_STATUS_SUCCESS != GeniePipeline_connect(
                                  pipeline_handle_, diffuser_handle_,
                                  GENIE_NODE_DIFFUSER_IMAGE_EMBEDDING_OUTPUT,
                                  image_decoder_handle_,
                                  GENIE_NODE_IMAGE_DECODER_EMBEDDING_INPUT)) {
    error_message_ = "Failed to connect diffuser -> imageDecoder";
    logger_(cil::LogLevel::kFatal, error_message_);
    FreeNodes();
    return;
  }

  pipeline_built_ = true;
  logger_(cil::LogLevel::kInfo, "NativeQNN txt2img pipeline initialized ("
                                    + std::to_string(steps_) + " steps)");
}

void ImageInference::Prepare() {
  output_buffer_.clear();
  num_generated_images_ = 0;
}

void ImageInference::Run(
    const std::string& prompt_json,
    std::function<void(unsigned, unsigned)> step_callback) {
  if (!pipeline_built_) {
    error_message_ = "Pipeline not initialized";
    return;
  }

  step_callback_ = step_callback;

  try {
    const nlohmann::json input = nlohmann::json::parse(prompt_json);
    const std::string prompt = input.value("prompt", "");

    // Text encoder runs synchronously here; its output is reused for every seed.
    if (GENIE_STATUS_SUCCESS !=
        GenieNode_setData(qwen3_handle_, GENIE_NODE_TEXT_ENCODER_TEXT_INPUT,
                          prompt.data(), prompt.size(), nullptr)) {
      error_message_ = "Failed to set qwen3 text input";
      return;
    }

    // seeds_ cycles across images; falls back to seed_ when empty.
    const uint32_t num_images = std::max(1u, num_images_per_prompt_);

    for (uint32_t i = 0; i < num_images; ++i) {
      const int64_t seed =
          seeds_.empty() ? seed_ : seeds_[i % seeds_.size()];

      Genie_Value_t seed_value;
      seed_value.uint64Value = static_cast<uint64_t>(seed);
      if (GENIE_STATUS_SUCCESS !=
          GenieNode_setValue(diffuser_handle_,
                             GENIE_NODE_PARAM_DIFFUSER_RANDOM_SEED,
                             seed_value)) {
        error_message_ = "Failed to set diffuser random seed " +
                         std::to_string(seed);
        return;
      }

      Genie_Value_t steps_value;
      steps_value.uint32Value = steps_;
      if (GENIE_STATUS_SUCCESS !=
          GenieNode_setValue(diffuser_handle_,
                             GENIE_NODE_PARAM_DIFFUSER_NUM_INFERENCE_STEPS,
                             steps_value)) {
        error_message_ = "Failed to set diffuser num-inference-steps";
        return;
      }

      if (GENIE_STATUS_SUCCESS !=
          GeniePipeline_execute(pipeline_handle_, /*userData=*/this)) {
        error_message_ = "Pipeline execute failed for seed " +
                         std::to_string(seed);
        return;
      }
    }

    if (output_buffer_.empty()) {
      error_message_ = "Image generation produced no output";
      return;
    }

    const size_t bytes_per_image =
        static_cast<size_t>(width_) * height_ * 3;
    const size_t expected_size = bytes_per_image * num_images;
    if (output_buffer_.size() != expected_size) {
      error_message_ = "Unexpected output buffer size: got " +
                       std::to_string(output_buffer_.size()) + ", expected " +
                       std::to_string(expected_size) + " (" +
                       std::to_string(num_images) + " image(s) of " +
                       std::to_string(width_) + "x" + std::to_string(height_) +
                       "x3)";
      return;
    }
    num_generated_images_ = num_images;
  } catch (const std::exception& e) {
    error_message_ = std::string("Image generation failed: ") + e.what();
  }
}

void ImageInference::Reset() {
  // Nothing to reset
}

void ImageInference::FreeNodes() {
  if (qwen3_handle_) {
    GenieNode_free(qwen3_handle_);
    qwen3_handle_ = nullptr;
  }
  if (diffuser_handle_) {
    GenieNode_free(diffuser_handle_);
    diffuser_handle_ = nullptr;
  }
  if (image_decoder_handle_) {
    GenieNode_free(image_decoder_handle_);
    image_decoder_handle_ = nullptr;
  }
  if (pipeline_handle_) {
    GeniePipeline_free(pipeline_handle_);
    pipeline_handle_ = nullptr;
  }
  pipeline_built_ = false;
}

void ImageInference::Deinit() {
  FreeNodes();
  output_buffer_.clear();
  num_generated_images_ = 0;
}

const uint8_t* ImageInference::GetOutputData() const {
  return output_buffer_.empty() ? nullptr : output_buffer_.data();
}

size_t ImageInference::GetOutputSize() const { return output_buffer_.size(); }

uint32_t ImageInference::GetWidth() const { return width_; }

uint32_t ImageInference::GetHeight() const { return height_; }

uint32_t ImageInference::GetNumImages() const { return num_generated_images_; }

}  // namespace infer
}  // namespace IHV
}  // namespace cil

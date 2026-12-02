#include "vlm_inference.h"

#include <cstring>
#include <filesystem>
#include <format>
#include <openvino/genai/visual_language/pipeline.hpp>
#include <openvino/openvino.hpp>
#include <openvino/runtime/intel_gpu/properties.hpp>
#include <stdexcept>
#include <vector>

#include "../LLM/llm_inference.h"

namespace cil::IHV::infer {

namespace {

constexpr size_t kDefaultNumAssistantTokens = 5;

}  // namespace

struct VLMInference::PipelineImpl {
  std::unique_ptr<ov::genai::VLMPipeline> pipeline;
  std::shared_ptr<CallbackStreamer> streamer =
      std::make_shared<CallbackStreamer>();
};

VLMInference::VLMInference(
    const std::string& model_path, const std::string& model_name,
    const NativeOpenVINOExecutionProviderSettings& ep_settings,
    cil::Logger logger, const std::string& deps_dir)
    : BaseInference(model_path, model_name, ep_settings, logger, deps_dir),
      config_(logger) {}

VLMInference::~VLMInference() = default;

void VLMInference::Init(const nlohmann::json& model_config,
                        std::optional<API_IHV_DeviceID_t> device_id) {
  if (!error_message_.empty()) return;
  if (!config_.LoadFromJson(model_config)) {
    SetErrorMessage("Failed to load VLM model configuration");
    return;
  }
  if (device_id && static_cast<size_t>(*device_id) >= devices_.size()) {
    SetErrorMessage("Invalid NativeOpenVINO device ID");
    return;
  }

  const std::string& device =
      device_id ? devices_[*device_id] : default_device_;
  const auto model_dir = std::filesystem::path(model_path_).parent_path();
  const std::string cache_dir = (model_dir / "vlm_cache").string();

  ov::AnyMap pipeline_config;
  if (device.find("GPU") != std::string::npos) {
    pipeline_config.emplace(ov::cache_dir(cache_dir));
    pipeline_config.emplace(
        ov::intel_gpu::hint::enable_large_allocations(true));
    pipeline_config.emplace("ATTENTION_BACKEND", std::string("PA"));

    enable_mtp_ = ep_settings_.GetMtp();
    if (enable_mtp_) {
      pipeline_config.insert(ov::genai::draft_model(model_dir, device));
      logger_(LogLevel::kInfo,
              std::format("MTP enabled: draft={}, num_assistant_tokens={}",
                          model_dir.string(),
                          ep_settings_.GetNumAssistantTokens().value_or(
                              kDefaultNumAssistantTokens)));
    }
    ov::genai::SchedulerConfig scheduler_config;
    scheduler_config.max_num_batched_tokens =
        std::numeric_limits<size_t>::max();
    scheduler_config.enable_prefix_caching = ep_settings_.GetIsAgentic().value_or(false) && !enable_mtp_;
    pipeline_config.emplace(ov::genai::scheduler_config.name(), scheduler_config);
  
  } else if (device.find("NPU") != std::string::npos) {
    pipeline_config.emplace("NPUW_LLM_PREFILL_CHUNK_SIZE", 1024);
    pipeline_config.emplace("NPUW_DEVICES", std::string("NPU"));
    pipeline_config.emplace("MAX_PROMPT_LEN", config_.search.max_total_length -
                                                   config_.search.max_length);
    pipeline_config.emplace("NPUW_PARALLEL_COMPILE", std::string("YES"));
    pipeline_config.emplace("NPUW_LLM_PREFILL_ATTENTION_HINT",
                            std::string("HFA"));
    pipeline_config.emplace("NPUW_ATTN_HFA_FUSED", std::string("YES"));
    pipeline_config.emplace("NPUW_LLM_GENERATE_PYRAMID", std::string("YES"));
    pipeline_config.emplace("NPUW_LLM_ENABLE_BLOCK_BASED_KV_CACHE",
                            std::string("YES"));
    pipeline_config.emplace("NPUW_LLM_GENERATE_HINT", std::string("BEST_PERF"));
    pipeline_config.emplace("NPU_TURBO", std::string("YES"));
    pipeline_config.emplace("NPU_COMPILER_TYPE", std::string("DRIVER"));
    pipeline_config.emplace("NPU_BYPASS_UMD_CACHING", std::string("YES"));
    pipeline_config.emplace(ov::cache_dir(cache_dir));
  } else {
    SetErrorMessage("Unsupported device: " + device);
    return;
  }

  try {
    auto impl = std::make_unique<PipelineImpl>();
    impl->pipeline = std::make_unique<ov::genai::VLMPipeline>(
        model_dir, device, pipeline_config);
    pipeline_impl_ = std::move(impl);
    error_message_.clear();
    logger_(LogLevel::kInfo,
            std::format("NativeOpenVINO VLMPipeline initialized on {}", device));
  } catch (const std::exception& e) {
    pipeline_impl_.reset();
    SetErrorMessage(std::string("Failed to create VLMPipeline: ") + e.what());
  }
}

void VLMInference::Prepare() { error_message_.clear(); }

void VLMInference::Run(std::string_view prompt,
                       std::span<const API_IHV_Image_t> images,
                       std::function<void(uint32_t)> token_callback) {
  if (!pipeline_impl_ || !pipeline_impl_->pipeline) {
    SetErrorMessage("VLMPipeline not initialized");
    return;
  }
  if (prompt.empty() || !token_callback) {
    SetErrorMessage("VLMPipeline requires a prompt and token callback");
    return;
  }

  try {
    std::vector<ov::Tensor> tensors;
    tensors.reserve(images.size());
    for (const auto& image : images) {
      if (image.channels != 3 || image.width == 0 || image.height == 0 ||
          !image.data ||
          static_cast<uint64_t>(image.width) * image.height * 3 !=
              image.data_size) {
        throw std::runtime_error("Invalid RGB8 visual input image");
      }
      ov::Tensor tensor(ov::element::u8,
                        {1, image.height, image.width, image.channels});
      std::memcpy(tensor.data<uint8_t>(), image.data, image.data_size);
      tensors.emplace_back(std::move(tensor));
    }

    ov::genai::GenerationConfig generation_config;
    generation_config.max_new_tokens = config_.search.max_length;
    generation_config.apply_chat_template = false;
    if (enable_mtp_) {
      // GenAI MTP accepts only greedy decoding with a static candidate count.
      generation_config.do_sample = false;
      generation_config.num_assistant_tokens =
          ep_settings_.GetNumAssistantTokens().value_or(
              kDefaultNumAssistantTokens);
      generation_config.assistant_confidence_threshold = 0.f;
    }
    pipeline_impl_->streamer->reset(config_.search.max_length,
                                    std::move(token_callback));
    pipeline_impl_->pipeline->generate(std::string(prompt), tensors,
                                       generation_config,
                                       pipeline_impl_->streamer);
    pipeline_impl_->streamer->reset();
    error_message_.clear();
  } catch (const std::exception& e) {
    pipeline_impl_->streamer->reset();
    SetErrorMessage(std::string("VLMPipeline generation failed: ") + e.what());
  }
}

void VLMInference::Reset() { pipeline_impl_->streamer->reset(); }

void VLMInference::Deinit() {
  pipeline_impl_.reset();
  error_message_.clear();
}

}  // namespace cil::IHV::infer

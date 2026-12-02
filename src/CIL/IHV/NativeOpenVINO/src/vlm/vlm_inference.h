#pragma once

#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string_view>

#include "../../IHV.h"
#include "../base_inference.h"
#include "llm/llm_config.h"

namespace cil::IHV::infer {

class VLMInference : public BaseInference {
 public:
  VLMInference(const std::string& model_path, const std::string& model_name,
               const NativeOpenVINOExecutionProviderSettings& ep_settings,
               cil::Logger logger, const std::string& deps_dir);
  ~VLMInference();

  void Init(const nlohmann::json& model_config,
            std::optional<API_IHV_DeviceID_t> device_id);
  void Prepare() override;
  void Run(std::string_view prompt, std::span<const API_IHV_Image_t> images,
           std::function<void(uint32_t)> token_callback);
  void Reset() override;
  void Deinit() override;

 private:
  struct PipelineImpl;
  std::unique_ptr<PipelineImpl> pipeline_impl_;
  cil::infer::LlmConfig config_;
  bool enable_mtp_ = false;
};

}  // namespace cil::IHV::infer

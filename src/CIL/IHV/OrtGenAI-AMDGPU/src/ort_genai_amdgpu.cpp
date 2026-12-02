#include "ort_genai_amdgpu.h"

#include "llm_inference.h"

namespace cil {
namespace IHV {

OrtGenAIAMDGPU::OrtGenAIAMDGPU(const API_IHV_Setup_t& api) {
  const std::string scenario_name = api.scenario_name ? api.scenario_name : "";
  bool is_canonical_scenario = false;
  IHV_VALIDATE_SCENARIO(api, scenario_name, is_canonical_scenario);

  auto logger = [context = api.context, log = api.logger](
                    API_IHV_LogLevel level, std::string message) {
    log(context, level, message.c_str());
  };

  device_type_ = "GPU";
  inference_ = std::make_shared<infer::OrtGenAIAMDGPUInference>(
      api.model_path ? api.model_path : "", api.deps_dir ? api.deps_dir : "",
      api.ep_settings ? api.ep_settings : "", logger);
}

DEFINE_IHV_CLASS_ENUMERATE_DEVICES_IMPL(cil::IHV::OrtGenAIAMDGPU)

bool OrtGenAIAMDGPU::Init(const API_IHV_Init_t& api) {
  if (!inference_) {
    api.logger(api.context, API_IHV_ERROR,
               "OrtGenAI-AMDGPU->Init called before setup");
    return false;
  }
  inference_->Init(api.model_config ? api.model_config : "");
  if (const auto& error = inference_->GetErrorMessage(); !error.empty()) {
    api.logger(api.context, API_IHV_ERROR, error.c_str());
    return false;
  }
  return true;
}

bool OrtGenAIAMDGPU::Prepare(const API_IHV_Simple_t&) { return true; }

bool OrtGenAIAMDGPU::Infer(API_IHV_Infer_t& api) {
  if (!inference_) {
    api.logger(api.context, API_IHV_ERROR,
               "OrtGenAI-AMDGPU->Infer called before setup");
    return false;
  }
  if (api.io_data->callback.type != API_IHV_Callback_Type::API_IHV_CB_Token ||
      !api.io_data->callback.function || !api.io_data->callback.object) {
    api.logger(api.context, API_IHV_ERROR, "token callback is missing");
    return false;
  }

  auto* callback = reinterpret_cast<API_IHV_Token_Callback_func>(
      api.io_data->callback.function);
  void* callback_object = api.io_data->callback.object;
  const auto& output = inference_->Run(
      static_cast<const int32_t*>(api.io_data->input), api.io_data->input_size,
      [&](uint32_t token) { callback(callback_object, token); });
  if (output.empty()) {
    const auto error = inference_->GetErrorMessage();
    api.logger(
        api.context, API_IHV_ERROR,
        (std::string("OrtGenAI-AMDGPU produced no tokens. ") + error).c_str());
    return false;
  }
  return true;
}

bool OrtGenAIAMDGPU::Reset(const API_IHV_Simple_t&) { return true; }

bool OrtGenAIAMDGPU::Deinit(const API_IHV_Deinit_t& api) {
  if (!inference_) {
    api.logger(api.context, API_IHV_ERROR,
               "OrtGenAI-AMDGPU->Deinit called before setup");
    return false;
  }
  inference_->Deinit();
  if (const auto& error = inference_->GetErrorMessage(); !error.empty()) {
    api.logger(api.context, API_IHV_ERROR, error.c_str());
    return false;
  }
  return true;
}

}  // namespace IHV
}  // namespace cil

DEFINE_API_IHV_BASIC_IMPL(cil::IHV::OrtGenAIAMDGPU, API_IHV_ORT_GENAI_AMDGPU,
                          API_IHV_ORT_GENAI_AMDGPU_VERSION)

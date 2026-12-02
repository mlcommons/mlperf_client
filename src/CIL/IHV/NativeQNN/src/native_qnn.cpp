/* Copyright (c) 2024-2026 Qualcomm Innovation Center, Inc. All rights reserved.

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

#include "native_qnn.h"

#include <cstdio>
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>

#include "Genie/GenieCommon.h"
#include "Image/image_inference.h"
#include "llm/llm_inference.h"
#include "snapdragon_soc.h"

#define API_IHV_NATIVE_QNN_NAME "NativeQNN"
#define API_IHV_NATIVE_QNN_VERSION "0.0.1"

namespace cil {
namespace IHV {

cil::IHV::NativeQNN::NativeQNN(const API_IHV_Setup_t& api) {
  std::string ep_name = api.ep_name;
  const std::string scenario_name = api.scenario_name;
  std::string model_path = api.model_path;
  std::string ep_settings_str = api.ep_settings;
  const std::string model_name = api.model_base_name;
  const std::string model_family =
      [](const std::string& base_name) -> std::string {
    if (base_name.starts_with("llama_3")) return "llama3";
    if (base_name.starts_with("phi_4_mini")) return "phi4-mini";
    if (base_name.starts_with("phi_4")) return "phi4";
    return base_name;
  }(model_name);

  NativeQnnExecutionProviderSettings ep_settings(
      nlohmann::json::parse(ep_settings_str));

  device_type_ = ep_settings.GetDeviceType();

  auto logger = [=](cil::LogLevel level, std::string message) {
    api.logger(api.context, static_cast<API_IHV_LogLevel>(level),
               message.c_str());
  };

  if (device_type_.empty()) {
    std::string error = "Device type was not set, aborting";
    api.logger(api.context, API_IHV_LogLevel::API_IHV_FATAL, error.c_str());
    return;
  }

  bool is_canonical_scenario = false;
  IHV_VALIDATE_SCENARIO(api, scenario_name, is_canonical_scenario);

  const bool is_image_scenario =
      scenario_name == "txt2img" || scenario_name == "flux2klein";

  if (is_image_scenario) {
    inference_ = std::make_shared<infer::ImageInference>(
        model_path, model_name, ep_settings, logger, api.deps_dir);
  } else {
    inference_ = std::make_shared<infer::LlmInference>(
        model_path, model_family, ep_settings, logger);
  }

  if (auto error_message = inference_->GetErrorMessage();
      !error_message.empty()) {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
               error_message.c_str());
    inference_.reset();
  }
}

DEFINE_IHV_CLASS_ENUMERATE_DEVICES_IMPL(cil::IHV::NativeQNN)

// A config built for one SoC sets "device_soc"; it runs, and is preferred,
// only on a matching Snapdragon. Without the key every device is supported.
bool cil::IHV::NativeQNN::QueryDeviceSupport(
    API_IHV_DeviceSupportQuery_t& api) {
  if (inference_ == nullptr) return true;
  const std::string& tag = inference_->GetEPSettings().GetDeviceSoc();
  if (tag.empty()) return true;

  const qnn::SnapdragonSoc soc = qnn::DetectSnapdragonSoc();
  const bool matches = qnn::MatchesSocTag(tag, soc);
  const std::string found = !soc.part_number.empty() ? soc.part_number
                            : !soc.family.empty()    ? soc.family
                                                     : soc.brand;
  const nlohmann::json details = {{"preferred", matches},
                                  {"soc", soc.family},
                                  {"part_number", soc.part_number}};
  for (size_t i = 0; i < api.count; ++i) {
    auto& result = api.results[i];
    result.supported = matches ? 1 : 0;
    if (!matches)
      std::snprintf(result.reason, sizeof(result.reason),
                    "requires %s, found %s", tag.c_str(),
                    found.empty() ? "an unknown SoC" : found.c_str());
    std::snprintf(result.details_json, sizeof(result.details_json), "%s",
                  details.dump().c_str());
  }
  return true;
}

bool cil::IHV::NativeQNN::Init(const API_IHV_Init_t& api) {
  if (inference_ == nullptr) {
    return false;
  }

  const std::optional<API_IHV_DeviceID_t> device_id =
      api.device_id != nullptr
          ? std::optional<API_IHV_DeviceID_t>{*api.device_id}
          : std::nullopt;

  if (auto img_inference =
          std::dynamic_pointer_cast<infer::ImageInference>(inference_);
      img_inference != nullptr) {
    img_inference->Init(nlohmann::json::parse(api.model_config), device_id);
  } else if (auto llm_inference =
                 std::dynamic_pointer_cast<infer::LlmInference>(inference_);
             llm_inference != nullptr) {
    llm_inference->Init(nlohmann::json::parse(api.model_config));
  } else {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_FATAL,
               "IHV NativeQNN Init: The inference model is unknown!");
    return false;
  }

  if (auto error_message = inference_->GetErrorMessage();
      !error_message.empty()) {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
               error_message.c_str());
    return false;
  }

  return true;
}

bool cil::IHV::NativeQNN::Prepare(const API_IHV_Simple_t& api) {
  if (inference_ == nullptr) {
    api.logger(api.context, API_IHV_ERROR,
               "NativeQNN->Prepare called before it has been created!");
    return false;
  }

  inference_->Prepare();

  if (auto error_message = inference_->GetErrorMessage();
      !error_message.empty()) {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
               error_message.c_str());
    return false;
  }

  return true;
}

bool cil::IHV::NativeQNN::Infer(API_IHV_Infer_t& api) {
  if (inference_ == nullptr) {
    return false;
  }

  std::string error_message;

  if (auto img_inference =
          std::dynamic_pointer_cast<infer::ImageInference>(inference_)) {
    if (api.io_data->callback.type !=
            API_IHV_Callback_Type::API_IHV_CB_ImageStep ||
        api.io_data->callback.function == nullptr ||
        api.io_data->callback.object == nullptr) {
      api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
                 "ImageStep callback info invalid");
      return false;
    }

    API_IHV_ImageStep_Callback_func step_cb =
        reinterpret_cast<API_IHV_ImageStep_Callback_func>(
            api.io_data->callback.function);
    void* cb_obj = api.io_data->callback.object;

    auto emit = [&](API_IHV_ImageStep_Phase phase, unsigned step,
                    unsigned total_steps) {
      API_IHV_ImageStep_Event_t event{phase, step, total_steps, nullptr, 0.0};
      step_cb(cb_obj, &event);
    };

    unsigned total_steps_captured = 0;
    auto step_wrapper = [&](unsigned step, unsigned total_steps) {
      total_steps_captured = total_steps;
      emit(API_IHV_ImageStep_Step, step, total_steps);
    };

    std::string prompt(static_cast<const char*>(api.io_data->input),
                       api.io_data->input_size);

    emit(API_IHV_ImageStep_Start, 0, 0);
    img_inference->Run(prompt, step_wrapper);
    emit(API_IHV_ImageStep_End, total_steps_captured, total_steps_captured);

    if (auto err = img_inference->GetErrorMessage(); !err.empty()) {
      api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR, err.c_str());
      return false;
    }

    api.io_data->output = img_inference->GetOutputData();
    api.io_data->output_size =
        static_cast<unsigned>(img_inference->GetOutputSize());

  } else if (auto llm_inference =
                 std::dynamic_pointer_cast<infer::LlmInference>(inference_);
             llm_inference != nullptr) {
    // Create token callback function wrapper
    if (api.io_data->callback.type != API_IHV_Callback_Type::API_IHV_CB_Token ||
        api.io_data->callback.function == nullptr ||
        api.io_data->callback.object == nullptr) {
      api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
                 "Callback function info invalid");
      return false;
    }
    API_IHV_Token_Callback_func callback =
        reinterpret_cast<API_IHV_Token_Callback_func>(
            api.io_data->callback.function);
    void* callback_obj = api.io_data->callback.object;
    auto token_callback_wrapper = [&](uint32_t token) {
      callback(callback_obj, token);
    };

    llm_inference->Run(api, token_callback_wrapper);
  } else {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_FATAL,
               "The inference model is unknown!");
    return false;
  }

  if (auto error_message = inference_->GetErrorMessage();
      !error_message.empty()) {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
               error_message.c_str());
    return false;
  }

  return true;
}

bool cil::IHV::NativeQNN::Reset(const API_IHV_Simple_t& api) {
  if (inference_ == nullptr) {
    api.logger(api.context, API_IHV_ERROR,
               "NativeQNN->Reset called before it has been created!");
    return false;
  }

  inference_->Reset();

  if (auto error_message = inference_->GetErrorMessage();
      !error_message.empty()) {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
               error_message.c_str());
    return false;
  }

  return true;
}

bool cil::IHV::NativeQNN::Deinit(const API_IHV_Deinit_t& api) {
  if (inference_ == nullptr) {
    return false;
  }

  inference_->Deinit();

  if (auto error_message = inference_->GetErrorMessage();
      !error_message.empty()) {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
               error_message.c_str());
    return false;
  }

  return true;
}

}  // namespace IHV
}  // namespace cil

DEFINE_API_IHV_BASIC_IMPL(cil::IHV::NativeQNN, API_IHV_NATIVE_QNN_NAME,
                          API_IHV_NATIVE_QNN_VERSION)
DEFINE_API_IHV_QUERY_DEVICE_SUPPORT_BASIC_IMPL(cil::IHV::NativeQNN)

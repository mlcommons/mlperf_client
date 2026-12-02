#include "windowsml.h"

#include "Image/image_inference.h"
#include "LLM/llm_inference.h"

namespace cil {
namespace IHV {

cil::IHV::WindowsML::WindowsML(const API_IHV_Setup_t& api) {
  const std::string ep_name = api.ep_name;
  const std::string scenario_name = api.scenario_name;
  const std::string model_path = api.model_path;
  const std::string deps_dir = api.deps_dir;
  std::string ep_settings_str = api.ep_settings;
  const std::string model_name = api.model_base_name;

  WindowsMLExecutionProviderSettings ep_settings(
      nlohmann::json::parse(ep_settings_str));

  device_type_ = ep_settings.GetDeviceType();

  auto logger = [=](cil::LogLevel level, std::string message) {
    api.logger(api.context, static_cast<API_IHV_LogLevel>(level),
               message.c_str());
  };

  bool is_canonical_scenario = false;
  IHV_VALIDATE_SCENARIO(api, scenario_name, is_canonical_scenario);

  image_format_ = API_IHV_IMAGE_FORMAT_PNG;

  if (scenario_name == "txt2img" || scenario_name == "flux2klein") {
    inference_ = std::make_shared<infer::ImageInference>(
        model_path, model_name, ep_name, deps_dir, ep_settings, logger);
  } else {
    inference_ = std::make_shared<infer::LLMInference>(
        model_path, model_name, ep_name, deps_dir, ep_settings, logger,
        IHVIsImg2TxtScenario(scenario_name));
  }

  if (auto error_message = inference_->GetErrorMessage();
      !error_message.empty()) {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
               error_message.c_str());
    inference_.reset();
  }
}

DEFINE_IHV_CLASS_ENUMERATE_DEVICES_IMPL(cil::IHV::WindowsML)

bool cil::IHV::WindowsML::Init(const API_IHV_Init_t& api) {
  if (inference_ == nullptr) {
    api.logger(api.context, API_IHV_ERROR,
               "WindowsML->Init called before it has been created!");
    return false;
  }

  if (auto image_inference =
          std::dynamic_pointer_cast<infer::ImageInference>(inference_)) {
    try {
      image_inference->Init(
          nlohmann::json::parse(api.model_config),
          api.device_id ? std::optional<API_IHV_DeviceID_t>{*api.device_id}
                        : std::nullopt);
    } catch (const std::exception& e) {
      const auto error =
          std::string("Invalid WindowsML image configuration: ") + e.what();
      api.logger(api.context, API_IHV_ERROR, error.c_str());
      return false;
    }
  } else if (auto llama2_inference =
                 std::dynamic_pointer_cast<infer::LLMInference>(inference_)) {
    const std::optional<API_IHV_DeviceID_t> device_id =
        api.device_id != nullptr
            ? std::optional<API_IHV_DeviceID_t>{*api.device_id}
            : std::nullopt;
    llama2_inference->Init(nlohmann::json::parse(api.model_config), device_id);

  } else {
    inference_->Init();
  }
  auto error_message = inference_->GetErrorMessage();
  if (!error_message.empty()) {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
               error_message.c_str());
    return false;
  }

  return true;
}

bool cil::IHV::WindowsML::Prepare(const API_IHV_Simple_t& api) {
  if (inference_ == nullptr) {
    api.logger(api.context, API_IHV_ERROR,
               "WindowsML->Prepare called before it has been created!");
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

bool cil::IHV::WindowsML::Infer(API_IHV_Infer_t& api) {
  if (inference_ == nullptr) {
    api.logger(api.context, API_IHV_ERROR,
               "WindowsML->Infer called before it has been created!");
    return false;
  }

  if (auto image_inference =
          std::dynamic_pointer_cast<infer::ImageInference>(inference_)) {
    if (api.io_data == nullptr) {
      api.logger(api.context, API_IHV_ERROR, "WindowsML input/output is null");
      return false;
    }
    api.io_data->output = nullptr;
    api.io_data->output_size = 0;
    const auto& callback = api.io_data->callback;
    if (callback.type != API_IHV_CB_ImageStep ||
        callback.function == nullptr || callback.object == nullptr ||
        api.io_data->input == nullptr || api.io_data->input_size == 0) {
      api.logger(api.context, API_IHV_ERROR,
                 "WindowsML image input or ImageStep callback is invalid");
      return false;
    }
    const auto step_cb =
        reinterpret_cast<API_IHV_ImageStep_Callback_func>(callback.function);
    auto emit = [&](API_IHV_ImageStep_Phase phase, unsigned step,
                    unsigned total, const char* module = nullptr,
                    double duration_ms = 0.0) {
      API_IHV_ImageStep_Event_t event{phase, step, total, module, duration_ms};
      step_cb(callback.object, &event);
    };
    const auto total_steps = image_inference->GetTotalSteps();
    emit(API_IHV_ImageStep_Start, 0, total_steps);
    image_inference->Run(
        std::string(static_cast<const char*>(api.io_data->input),
                    api.io_data->input_size),
        [&](unsigned step, unsigned total) {
          emit(API_IHV_ImageStep_Step, step, total);
        },
        [&](const std::string& module, double duration_ms) {
          emit(API_IHV_ImageStep_Submodule, 0, total_steps, module.c_str(),
               duration_ms);
        });
    if (const auto error = image_inference->GetErrorMessage();
        !error.empty()) {
      api.logger(api.context, API_IHV_ERROR, error.c_str());
      return false;
    }
    emit(API_IHV_ImageStep_End, total_steps, total_steps);
    api.io_data->output = image_inference->GetOutputData();
    api.io_data->output_size =
        static_cast<unsigned>(image_inference->GetOutputSize());
  } else if (auto llama2_inference =
                 std::dynamic_pointer_cast<infer::LLMInference>(inference_)) {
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

    const unsigned image_count = api.io_data->image_count;
    if (image_count > 0 && api.io_data->images == nullptr) {
      api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
                 "image_count is non-zero but images is null");
      return false;
    }
    for (unsigned i = 0; i < image_count; ++i) {
      const auto& image = api.io_data->images[i];
      if (image.data == nullptr || image.channels != 3) {
        api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
                   "Invalid image buffer");
        return false;
      }
      if (static_cast<size_t>(image.token_offset) + image.token_count >
          api.io_data->input_size) {
        api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
                   "Image token span is out of range");
        return false;
      }
    }

    const auto& output = llama2_inference->Run(
        static_cast<const int32_t* const>(api.io_data->input),
        api.io_data->input_size, api.io_data->images, image_count,
        token_callback_wrapper);

    if (output.size() == 0) {
      api.logger(
          api.context, API_IHV_ERROR,
          (std::string("WindowsML Run returned zero tokens! Error message: ") +
           llama2_inference->GetErrorMessage())
              .c_str());
      return false;
    }

  } else if (auto error_message = inference_->GetErrorMessage();
             !error_message.empty()) {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
               error_message.c_str());
    return false;
  }

  return true;
}

bool cil::IHV::WindowsML::Reset(const API_IHV_Simple_t& api) {
  if (inference_ == nullptr) {
    api.logger(api.context, API_IHV_ERROR,
               "WindowsML->Reset called before it has been created!");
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

bool cil::IHV::WindowsML::Deinit(const API_IHV_Deinit_t& api) {
  if (inference_ == nullptr) {
    api.logger(api.context, API_IHV_ERROR,
               "WindowsML->Deinit called before it has been created!");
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

DEFINE_API_IHV_BASIC_IMPL(cil::IHV::WindowsML, API_IHV_WIN_ML,
                          API_IHV_WIN_ML_VERSION)

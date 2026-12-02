#include "llama_cpp_handler.h"

#include <filesystem>
#include <span>
#include <vector>

#include "llm_inference.h"

#define API_IHV_LLAMA_CPP_EPS_NAME "LlamaCppHandler"
#define API_IHV_LLAMA_CPP_EPS_VERSION "0.0.1"

namespace cil {
namespace IHV {

cil::IHV::LlamaCppHandler::LlamaCppHandler(const API_IHV_Setup_t& api) {
  const std::string scenario_name = api.scenario_name;
  std::string model_path = api.model_path;
  std::string ep_settings_str = api.ep_settings;
  const std::string model_name = api.model_base_name;
  nlohmann::json ep_settings = nlohmann::json::parse(ep_settings_str);

  auto logger = [=](cil::LogLevel level, std::string message) {
    api.logger(api.context, static_cast<API_IHV_LogLevel>(level),
               message.c_str());
  };

  bool is_canonical_scenario = false;
  IHV_VALIDATE_SCENARIO(api, scenario_name, is_canonical_scenario);

  std::string mmproj_path;
  if (IHVIsImg2TxtScenario(scenario_name) && !model_path.empty()) {
    namespace fs = std::filesystem;
    const fs::path model_dir = fs::path(model_path).parent_path();
    std::vector<std::string> projectors;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
      const std::string name = entry.path().filename().string();
      if (entry.is_regular_file(ec) && name.rfind("mmproj", 0) == 0 &&
          entry.path().extension() == ".gguf")
        projectors.emplace_back(entry.path().string());
    }
    if (projectors.size() != 1) {
      const std::string error =
          "img2txt needs exactly one mmproj*.gguf beside the model, found " +
          std::to_string(projectors.size()) + " in " + model_dir.string();
      api.logger(api.context, API_IHV_LogLevel::API_IHV_FATAL, error.c_str());
      return;
    }
    mmproj_path = projectors.front();
  }

  inference_ = std::make_shared<infer::LLMInference>(
      model_path, model_name, ep_settings, logger, mmproj_path);

  if (auto error_message = inference_->GetErrorMessage();
      !error_message.empty()) {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
               error_message.c_str());
    inference_.reset();
    return;
  }

  device_type_ = inference_->GetDeviceType();
  if (device_type_.empty()) {
    std::string error = "Device type was not set";
    api.logger(api.context, API_IHV_LogLevel::API_IHV_FATAL, error.c_str());
  }
}

DEFINE_IHV_CLASS_ENUMERATE_DEVICES_IMPL(cil::IHV::LlamaCppHandler)

bool cil::IHV::LlamaCppHandler::Init(const API_IHV_Init_t& api) {
  if (inference_ == nullptr) {
    return false;
  }

  if (auto llama2_inference =
          std::dynamic_pointer_cast<infer::LLMInference>(inference_);
      llama2_inference != nullptr) {
    // Load model configs
    std::string model_config = api.model_config;
    llama2_inference->Init(nlohmann::json::parse(api.model_config));
  } else
    api.logger(api.context, API_IHV_LogLevel::API_IHV_FATAL,
               "Inference engine is not instantiated correctly");

  if (auto error_message = inference_->GetErrorMessage();
      !error_message.empty()) {
    api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
               error_message.c_str());
    return false;
  }

  return true;
}

bool cil::IHV::LlamaCppHandler::Prepare(const API_IHV_Simple_t& api) {
  if (inference_ == nullptr) {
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

bool cil::IHV::LlamaCppHandler::Infer(API_IHV_Infer_t& api) {
  if (inference_ == nullptr) {
    return false;
  }
  if (auto llama2_inference =
          std::dynamic_pointer_cast<infer::LLMInference>(inference_);
      llama2_inference != nullptr) {
    auto input_data = static_cast<const uint32_t* const>(api.io_data->input);
    std::vector<uint32_t> input(input_data,
                                input_data + api.io_data->input_size);

    const unsigned image_count = api.io_data->image_count;
    if (image_count > 0 && api.io_data->images == nullptr) {
      api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
                 "image_count is non-zero but images is null");
      return false;
    }
    for (unsigned i = 0; i < image_count; ++i) {
      const auto& image = api.io_data->images[i];
      if (image.data == nullptr || image.channels != 3 ||
          image.data_size !=
              static_cast<uint32_t>(image.width) * image.height * 3) {
        api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
                   "Image is not a valid RGB8 buffer");
        return false;
      }
      if (static_cast<size_t>(image.token_offset) + image.token_count >
          api.io_data->input_size) {
        api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
                   "Image token span is out of range");
        return false;
      }
      const auto* previous = i > 0 ? &api.io_data->images[i - 1] : nullptr;
      if (previous &&
          image.token_offset < previous->token_offset + previous->token_count) {
        api.logger(api.context, API_IHV_LogLevel::API_IHV_ERROR,
                   "Image token spans overlap");
        return false;
      }
    }
    const std::span<API_IHV_Image_t const> images(api.io_data->images,
                                                  image_count);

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

    llama2_inference->Run(input, images, token_callback_wrapper);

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

bool cil::IHV::LlamaCppHandler::Reset(const API_IHV_Simple_t& api) {
  if (inference_ == nullptr) {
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

bool cil::IHV::LlamaCppHandler::Deinit(const API_IHV_Deinit_t& api) {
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

const API_IHV_Struct_t* API_IHV_Setup(const API_IHV_Setup_t* api) {
  std::string ep_name = api->ep_name;

  if (ep_name != "llama-cpp" && ep_name != "LlamaCpp" &&
      ep_name != "IHV LlamaCpp" && ep_name != "Metal" &&
      ep_name != "IHV Metal" && ep_name != "Vulkan" && ep_name != "IHV Vulkan" &&
      ep_name != "CUDA" && ep_name != "IHV CUDA" && ep_name != "ROCm" &&
      ep_name != "IHV ROCm") {
    auto error = "EP " + ep_name + " is not supported by this IHV";
    api->logger(api->context, API_IHV_LogLevel::API_IHV_FATAL, error.c_str());
    return nullptr;
  }

  auto ihv_struct = new API_IHV_Struct_t();
  ihv_struct->ep_name = API_IHV_LLAMA_CPP_EPS_NAME;
  ihv_struct->version = API_IHV_LLAMA_CPP_EPS_VERSION;

  auto handler = new cil::IHV::LlamaCppHandler(*api);

  ihv_struct->ihv_data = handler;
  ihv_struct->device_type = handler->GetDeviceType().c_str();
  ihv_struct->api_version = API_IHV_VERSION;

  return ihv_struct;
}

DEFINE_API_IHV_GET_API_VERSION_BASIC_IMPL()
DEFINE_API_IHV_INIT_BASIC_IMPL(cil::IHV::LlamaCppHandler)
DEFINE_API_IHV_ENUMERATE_DEVICES_BASIC_IMPL(cil::IHV::LlamaCppHandler)
DEFINE_API_IHV_PREPARE_BASIC_IMPL(cil::IHV::LlamaCppHandler)
DEFINE_API_IHV_INFER_BASIC_IMPL(cil::IHV::LlamaCppHandler)
DEFINE_API_IHV_RESET_BASIC_IMPL(cil::IHV::LlamaCppHandler)
DEFINE_API_IHV_DEINIT_BASIC_IMPL(cil::IHV::LlamaCppHandler)
DEFINE_API_IHV_RELEASE_BASIC_IMPL(cil::IHV::LlamaCppHandler)

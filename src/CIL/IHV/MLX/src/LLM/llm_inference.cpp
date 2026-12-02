#include "llm_inference.h"

#include <algorithm>
#include <fstream>

#include "scope_exit.h"

namespace cil {
namespace IHV {
namespace infer {

LLMInference::LLMInference(
    const std::string& model_path,
    const std::string& model_name,
    const MLXExecutionProviderSettings& ep_settings,
    Logger logger
) : BaseInferenceCommon(model_path, model_name, logger),
    ep_settings_(ep_settings),
    config_(logger) {
    
    device_type_ = ep_settings.GetDeviceType();
    if (device_type_.empty()) {
        device_type_ = "GPU";
    }

    if (!model_path.empty())
      model_directory_ =
          FindSafeTensorsDir(std::filesystem::path(model_path_).parent_path());
}

const API_IHV_DeviceList_t* const LLMInference::EnumerateDevices() {
  if (device_type_ != "GPU") return BaseInferenceCommon::EnumerateDevices();

  static DeviceListPtr dev_list = []() -> DeviceListPtr {
    char* gpu_name_ptr = llm_get_gpu_name();
    if (!gpu_name_ptr) {
      API_IHV_DeviceList_t* dl = AllocateDeviceList(0);
      dl->count = 0;
      return DeviceListPtr(dl);
    }

    API_IHV_DeviceList_t* dl = AllocateDeviceList(1);
    dl->count = 1;
    dl->device_info_data[0].device_id = 0;

    std::strncpy(dl->device_info_data[0].device_name, gpu_name_ptr,
                 API_IHV_MAX_DEVICE_NAME_LENGTH - 1);
    dl->device_info_data[0].device_name[API_IHV_MAX_DEVICE_NAME_LENGTH - 1] =
        '\0';

    llm_free_string(gpu_name_ptr);
    return DeviceListPtr(dl);
  }();

  return dev_list.get();
}

std::filesystem::path LLMInference::FindSafeTensorsDir(const std::filesystem::path& dir) {
    for (const auto& entry : std::filesystem::recursive_directory_iterator(dir)) {
        if (std::filesystem::is_regular_file(entry) && entry.path().extension() == ".safetensors") {
            return entry.path().parent_path();
        }
    }

    return std::filesystem::path();
}

std::vector<uint32_t> LLMInference::ReadEosTokenIds() const {
  auto read = [this](const char* name) {
    std::ifstream file(model_directory_ / name);
    return file ? nlohmann::json::parse(file, nullptr, false)
                : nlohmann::json(nlohmann::json::value_t::discarded);
  };
  auto add = [](const nlohmann::json& ids, std::vector<uint32_t>& out) {
    if (ids.is_number_unsigned()) out.push_back(ids.get<uint32_t>());
    if (ids.is_array())
      for (const auto& id : ids)
        if (id.is_number_unsigned()) out.push_back(id.get<uint32_t>());
  };

  std::vector<uint32_t> ids;
  if (const auto generation = read("generation_config.json");
      generation.is_object() && generation.contains("eos_token_id")) {
    add(generation["eos_token_id"], ids);
    return ids;
  }
  if (const auto config = read("config.json"); config.is_object()) {
    if (config.contains("eos_token_id")) add(config["eos_token_id"], ids);
    if (config.contains("text_config") &&
        config["text_config"].contains("eos_token_id"))
      add(config["text_config"]["eos_token_id"], ids);
  }
  const auto tokenizer_config = read("tokenizer_config.json");
  const auto tokenizer = read("tokenizer.json");
  if (tokenizer_config.is_object() && tokenizer.is_object() &&
      tokenizer.contains("added_tokens")) {
    const auto& eos = tokenizer_config.value("eos_token", nlohmann::json{});
    const std::string content = eos.is_string()   ? eos.get<std::string>()
                                : eos.is_object() ? eos.value("content", "")
                                                  : "";
    for (const auto& token : tokenizer["added_tokens"])
      if (!content.empty() && token.value("content", "") == content)
        add(token["id"], ids);
  }
  return ids;
}

void LLMInference::Init(const nlohmann::json &model_config) {
    bool loaded = config_.LoadFromJson(model_config);
    if (!loaded) {
        error_message_ = "Failed to load model configuration";
        logger_(LogLevel::kError, error_message_);
        return;
    }

    eos_token_ids_ = ReadEosTokenIds();

    inference_ = llm_create(
        model_path_.c_str(),
        model_directory_.c_str(),
        model_name_.c_str(),
        device_type_.c_str()
    );
}

void LLMInference::Prepare() {
    output_data_.clear();
    kv_cache_ = llm_create_kvcache(inference_, model_name_.c_str());
}

std::span<uint32_t const> LLMInference::Run(
    const std::span<uint32_t const> input_data,
    const std::span<API_IHV_Image_t const> images,
    std::function<void(uint32_t)> token_callback) {
  auto start_time = std::chrono::high_resolution_clock::now();

  size_t n_all_tokens = input_data.size() + config_.search.max_length;
  if (n_all_tokens > config_.search.max_total_length) {
    error_message_ = "Input tokens + max_length exceeds max_total_length";
    logger_(LogLevel::kError, error_message_);
    return output_data_;
  }

  std::string search_method;
  if (config_.search.method == cil::infer::SearchMethod::kGreedy) {
    search_method = "greedy";
  } else {
    error_message_ = "Search method is not implemented";
    logger_(LogLevel::kError, error_message_);
    return output_data_;
  }

  std::vector<void*> embeddings;
  std::vector<int64_t> offsets;
  cil::utils::ScopeExit free_embeddings([&embeddings]() {
    for (void* embedding : embeddings) vlm_free_image_embedding(embedding);
  });
  for (const auto& image : images) {
    int32_t encoded_tokens = 0;
    void* embedding =
        vlm_encode_image(inference_, model_name_.c_str(), image.data,
                         static_cast<int32_t>(image.width),
                         static_cast<int32_t>(image.height), &encoded_tokens);
    if (embedding == nullptr) {
      error_message_ = "Failed to run the vision encoder";
      logger_(LogLevel::kError, error_message_);
      return output_data_;
    }
    embeddings.push_back(embedding);
    if (static_cast<uint32_t>(encoded_tokens) != image.token_count) {
      error_message_ =
          "Vision encoder produced " + std::to_string(encoded_tokens) +
          " embeddings but the harness reserved " +
          std::to_string(image.token_count) + " placeholder tokens";
      logger_(LogLevel::kError, error_message_);
      return output_data_;
    }
    offsets.push_back(image.token_offset);
  }
  used_vision_ = used_vision_ || !images.empty();

  std::vector<uint32_t> model_input(input_data.begin(), input_data.end());

  output_data_.reserve(config_.search.max_length);
  bool first_iteration = true;
  for (size_t n_cur = input_data.size(); n_cur < n_all_tokens; n_cur++) {
    auto next_token =
        first_iteration && !embeddings.empty()
            ? vlm_predict(inference_, model_input.data(),
                          static_cast<int64_t>(model_input.size()), kv_cache_,
                          model_name_.c_str(), embeddings.data(),
                          offsets.data(),
                          static_cast<int64_t>(embeddings.size()),
                          search_method.c_str())
            : llm_predict(inference_, model_input.data(),
                          static_cast<int64_t>(model_input.size()), kv_cache_,
                          model_name_.c_str(), search_method.c_str(),
                          first_iteration);
    first_iteration = false;
    if (next_token == -1) {
      error_message_ = "Failed to retrieve next token";
      logger_(LogLevel::kError, error_message_);
      return output_data_;
    }
    token_callback(next_token);
    output_data_.push_back(next_token);
    if (config_.search.stop_on_eos &&
        std::ranges::find(eos_token_ids_, static_cast<uint32_t>(next_token)) !=
            eos_token_ids_.end())
      break;
    model_input = {static_cast<uint32_t>(next_token)};
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  logger_(LogLevel::kInfo,
          "Execution finished, EP: MLX, model: " + model_path_);
  LogTime("Inference time: ", start_time, end_time);
  error_message_.clear();

  return output_data_;
}

void LLMInference::Reset() {
    if (kv_cache_ != nullptr) {
        llm_free_kvcache(kv_cache_);
        kv_cache_ = nullptr;
    }
    if (used_vision_) {
      llm_clear_cache();
      used_vision_ = false;
    }
}

void LLMInference::Deinit() {
    if (inference_ != nullptr) {
        llm_free_model(inference_, model_name_.c_str());
    }
    if (kv_cache_ != nullptr) {
        llm_free_kvcache(kv_cache_);
        kv_cache_ = nullptr;
    }

    llm_clear_cache();
    error_message_.clear();
}

}  // infer
}  // IHV
}  // cil

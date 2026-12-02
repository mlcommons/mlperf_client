#include "llm_inference.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string_view>
#include <format>
#include <unordered_set>

#include "math_utils.h"
#include "scope_exit.h"

static __forceinline void CheckResult(OgaResult* result) {
  if (result) {
    std::string err_str = OgaResultGetError(result);
    OgaDestroyResult(result);
    throw std::runtime_error(err_str);
  }
}

constexpr bool ENABLE_EXTERNAL_DEVICE_ENABLED = false;

using namespace cil::infer;
namespace fs = std::filesystem;

namespace {
const std::unordered_set<std::string> kEPConfigSetup = {
    "DirectML", "OpenVINO", "NvTensorRtRtx", "RyzenAI"};
std::mutex ryzenai_path_mutex;

bool IsOrtProfilingRequested() {
  const char* requested = std::getenv("MLPERF_WINML_PROFILE");
  if (!requested) return false;
  std::string setting(requested);
  std::transform(setting.begin(), setting.end(), setting.begin(),
                 [](unsigned char character) {
                   return static_cast<char>(std::tolower(character));
                 });
  return setting == "1" || setting == "true" || setting == "on" ||
         setting == "yes";
}

std::string SanitizeProfileToken(std::string value) {
  for (auto& character : value) {
    if (!std::isalnum(static_cast<unsigned char>(character))) character = '_';
  }
  return value.empty() ? "unknown" : value;
}

std::vector<size_t> FindTokenRuns(const std::vector<int64_t>& ids, int64_t id) {
  std::vector<size_t> runs;
  for (size_t i = 0; i < ids.size();) {
    if (ids[i] != id) {
      ++i;
      continue;
    }
    size_t j = i;
    while (j < ids.size() && ids[j] == id) ++j;
    runs.emplace_back(j - i);
    i = j;
  }
  return runs;
}
}

namespace cil {
namespace IHV {
namespace infer {

LLMInference::LLMInference(
    const std::string& model_path, const std::string& model_name,
    const std::string& ep_name, const std::string& deps_dir,
    const WindowsMLExecutionProviderSettings& ep_settings, cil::Logger logger,
    bool is_img2txt)
    : BaseInference(model_path, model_name, ep_name, deps_dir, ep_settings,
                    logger),
      config_(logger),
      is_img2txt_(is_img2txt) {}

void LLMInference::Init(const nlohmann::json& model_config,
                        std::optional<API_IHV_DeviceID_t>) {
  BaseInference::Init();
  if (!error_message_.empty()) return;

  if (initialized_) {
    error_message_ =
        "WindowsML->Init called but it already has been initialized!";
    return;
  }

  if (!config_.LoadFromJson(model_config)) {
    error_message_ = "Failed to load model configuration";
    return;
  }

  AssignModelForDevices();

  const auto& device_id = ep_settings_.GetDeviceId().value_or(0);

  // Get the winml device at device_id, check bounds
  if (!winml_devices_.has_value() || device_id >= winml_devices_->size()) {
    logger_(LogLevel::kError,
            "Invalid device id: " + std::to_string(device_id));
    error_message_ = "Invalid device id: " + std::to_string(device_id);
    return;
  }

  const auto& device = (*winml_devices_)[device_id];

  if (device.model_path.empty()) {
    error_message_ = "No model found for device: " + std::to_string(device_id) +
                     " (EP: " + device.ep + ", Name: " + device.name + ")";
    return;
  }

  auto model_folder = fs::current_path().append(device.model_path);

  SetupGenaiConfigForEP(device.model_path);

  if (!error_message_.empty()) return;

  try {
    if (!oga_model_) {
      std::unique_lock<std::mutex> path_lock;
      cil::utils::ScopeExit restore_path;
      if (device.ep == "RyzenAI" && !ryzenai_ep_library_path_.empty()) {
        path_lock = std::unique_lock<std::mutex>(ryzenai_path_mutex);
        SetLastError(ERROR_SUCCESS);
        const DWORD existing_size =
            GetEnvironmentVariableW(L"RYZENAI_EP_PATH", nullptr, 0);
        const DWORD query_error = GetLastError();
        if (existing_size == 0) {
          if (query_error != ERROR_ENVVAR_NOT_FOUND &&
              query_error != ERROR_SUCCESS) {
            throw std::runtime_error("Failed to read RYZENAI_EP_PATH: " +
                                     std::to_string(query_error));
          }
          const bool was_missing = query_error == ERROR_ENVVAR_NOT_FOUND;
          restore_path.SetCallback([this, was_missing]() {
            if (!SetEnvironmentVariableW(L"RYZENAI_EP_PATH",
                                         was_missing ? nullptr : L"")) {
              logger_(LogLevel::kError, "Failed to restore RYZENAI_EP_PATH");
            }
          });
          if (!SetEnvironmentVariableW(L"RYZENAI_EP_PATH",
                                       ryzenai_ep_library_path_.c_str())) {
            throw std::runtime_error("Failed to set RYZENAI_EP_PATH: " +
                                     std::to_string(GetLastError()));
          }
          logger_(LogLevel::kInfo, "GenAI RyzenAI library from WinML: " +
                                      fs::path(ryzenai_ep_library_path_).string());
        }
      }
      if (IsOrtProfilingRequested()) {
        const char* requested_dir = std::getenv("MLPERF_WINML_PROFILE_DIR");
        const fs::path profile_dir = fs::absolute(
            requested_dir && *requested_dir
                ? fs::path(requested_dir)
                : fs::current_path() / "Logs" / "profiling");
        fs::create_directories(profile_dir);

        std::ifstream config_reader(model_folder / "genai_config.json");
        nlohmann::json stored_config;
        config_reader >> stored_config;
        nlohmann::json overlay = nlohmann::json::object();
        size_t session_index = 0;
        for (const auto& [name, settings] : stored_config.at("model").items()) {
          if (!settings.is_object() ||
              (!settings.contains("session_options") &&
               !settings.contains("filename"))) {
            continue;
          }
          const auto prefix =
              (profile_dir /
               ("mlperf_" + SanitizeProfileToken(device.ep) + "_" +
                SanitizeProfileToken(ep_settings_.GetDeviceType()) + "_" +
                std::to_string(session_index++)))
                  .generic_string();
          overlay["model"][name]["session_options"]["enable_profiling"] = prefix;
          logger_(LogLevel::kInfo, "ORT profiling prefix: " + prefix);
        }
        if (session_index == 0) {
          throw std::runtime_error("No model sessions found for ORT profiling");
        }
        OgaConfig* raw_config = nullptr;
        CheckResult(OgaCreateConfig(model_folder.string().c_str(), &raw_config));
        const std::unique_ptr<OgaConfig, decltype(&OgaDestroyConfig)> profile_config(
            raw_config, &OgaDestroyConfig);
        CheckResult(OgaConfigOverlay(profile_config.get(), overlay.dump().c_str()));
        CheckResult(OgaCreateModelFromConfig(profile_config.get(), &oga_model_));
      } else {
        CheckResult(OgaCreateModel(model_folder.string().c_str(), &oga_model_));
      }
    }

    if (oga_model_) {
      const char* device_type_active = nullptr;
      CheckResult(OgaModelGetDeviceType(oga_model_, &device_type_active));
      std::string device_type_str(device_type_active);
      OgaDestroyString(device_type_active);
      logger_(LogLevel::kInfo, "Using model: " + device.model_path +
                                   " on device: " + std::to_string(device_id) +
                                   " (" + device_type_str + ")");
    }
  } catch (const std::exception& e) {
    error_message_ = e.what();
    return;
  }

  if (is_img2txt_ && !oga_processor_) {
    image_tag_ = ResolveImageTag(device.model_path);
    logger_(LogLevel::kInfo,
            image_tag_.empty()
                ? std::string("No image token declared; using the positional "
                              "<|image_N|> tags")
                : "Image tag from the model export: " + image_tag_);
    try {
      CheckResult(OgaCreateMultiModalProcessor(oga_model_, &oga_processor_));
    } catch (const std::exception& e) {
      error_message_ =
          std::string("Failed to create the multimodal processor: ") + e.what();
      return;
    }
  }

  // This generated a weird error when calling it for the second time,
  // didnt find anything in the docs of ORT GenAI. Disabled for now.
  auto ep_device_id = ep_settings_.GetDeviceId();
  if (ep_device_id.has_value() && ENABLE_EXTERNAL_DEVICE_ENABLED &&
      device_id_active_ != ep_device_id.value()) {
    device_id_active_ = ep_device_id.value();
    OgaSetCurrentGpuDeviceId(device_id_active_);
  }

  try {
    if (!oga_gen_params_) {
      CheckResult(OgaCreateGeneratorParams(oga_model_, &oga_gen_params_));
      CheckResult(OgaGeneratorParamsSetSearchNumber(oga_gen_params_, "top_p",
                                                    config_.search.top_p));
      CheckResult(OgaGeneratorParamsSetSearchNumber(oga_gen_params_, "top_k",
                                                    config_.search.top_k));
      CheckResult(OgaGeneratorParamsSetSearchNumber(
          oga_gen_params_, "temperature", config_.search.temperature));
      CheckResult(
          OgaGeneratorParamsSetSearchNumber(oga_gen_params_, "min_length", 1));
      CheckResult(OgaGeneratorParamsSetSearchNumber(
          oga_gen_params_, "max_length", config_.search.max_total_length));
    }
  } catch (const std::exception& e) {
    error_message_ = e.what();
    return;
  }
  output_data_.reserve(config_.search.max_length);
  initialized_ = true;
}

OgaTensor* LLMInference::BuildMultiModalInputs(const int32_t* token_ptr,
                                               uint32_t token_count,
                                               const API_IHV_Image_t* images,
                                               uint32_t image_count,
                                               OgaNamedTensors* named_tensors) {
  OgaTensor* processor_ids = nullptr;
  CheckResult(OgaNamedTensorsGet(named_tensors, "input_ids", &processor_ids));

  OgaElementType element_type = OgaElementType_undefined;
  std::vector<int64_t> processor_values;
  try {
    CheckResult(OgaTensorGetType(processor_ids, &element_type));

    size_t rank = 0;
    CheckResult(OgaTensorGetShapeRank(processor_ids, &rank));
    std::vector<int64_t> shape(rank);
    CheckResult(OgaTensorGetShape(processor_ids, shape.data(), rank));
    size_t count = 1;
    for (int64_t dim : shape) count *= static_cast<size_t>(dim);

    void* data = nullptr;
    CheckResult(OgaTensorGetData(processor_ids, &data));
    processor_values.resize(count);
    for (size_t i = 0; i < count; i++)
      processor_values[i] = element_type == OgaElementType_int64
                                ? static_cast<const int64_t*>(data)[i]
                                : static_cast<const int32_t*>(data)[i];
  } catch (...) {
    OgaDestroyTensor(processor_ids);
    throw;
  }
  OgaDestroyTensor(processor_ids);

  const std::vector<size_t> runs =
      FindTokenRuns(processor_values, token_ptr[images[0].token_offset]);
  size_t run = 0;
  size_t filled = 0;
  for (uint32_t i = 0; i < image_count; i++) {
    filled += images[i].token_count;
    if (run >= runs.size() || filled > runs[run])
      throw std::runtime_error(
          "The processor reserved a different token count for image " +
          std::to_string(i) + " (" + std::to_string(images[i].token_count) +
          " expected)");
    if (filled == runs[run]) {
      ++run;
      filled = 0;
    }
  }
  if (run != runs.size() || filled != 0)
    throw std::runtime_error(
        "The processor produced " + std::to_string(runs.size()) +
        " image token runs that do not match the " +
        std::to_string(image_count) + " image spans the harness reserved");

  const int64_t shape[2] = {1, static_cast<int64_t>(token_count)};
  OgaTensor* input_ids = nullptr;
  if (element_type == OgaElementType_int64) {
    input_ids_i64_.assign(token_ptr, token_ptr + token_count);
    CheckResult(OgaCreateTensorFromBuffer(input_ids_i64_.data(), shape, 2,
                                          OgaElementType_int64, &input_ids));
  } else {
    input_ids_i32_.assign(token_ptr, token_ptr + token_count);
    CheckResult(OgaCreateTensorFromBuffer(input_ids_i32_.data(), shape, 2,
                                          OgaElementType_int32, &input_ids));
  }

  try {
    CheckResult(OgaNamedTensorsSet(named_tensors, "input_ids", input_ids));
  } catch (...) {
    OgaDestroyTensor(input_ids);
    throw;
  }

  return input_ids;
}

const std::vector<int32_t>& LLMInference::Run(
    const int32_t* const token_ptr, uint32_t token_count,
    std::function<void(uint32_t)> token_callback) {
  return Run(token_ptr, token_count, nullptr, 0, token_callback);
}

const std::vector<int32_t>& LLMInference::Run(
    const int32_t* const token_ptr, uint32_t token_count,
    const API_IHV_Image_t* images, uint32_t image_count,
    std::function<void(uint32_t)> token_callback) {
  if (!initialized_) {
    error_message_ = "LLMInference::Run : Object not initialized!";
    return output_data_;
  }
  if (!token_ptr) {
    error_message_ = "LLMInference::Run : Invalid token pointer was passed.";
    return output_data_;
  }
  if (token_count == 0) {
    error_message_ = "LLMInference::Run : Token count is zero!";
    return output_data_;
  }

  output_data_.clear();
  OgaImages* oga_images = nullptr;
  OgaNamedTensors* named_tensors = nullptr;
  OgaTensor* input_ids = nullptr;
  try {
    if (image_count == 0) {
      // Custom ORT GenAI function, original API
      // does not support adding your own tokens

      CheckResult(OgaCreateSequences(&oga_benchmark_sequences_));
      CheckResult(OgaAppendTokenSequence(token_ptr, token_count,
                                         oga_benchmark_sequences_));

      // This should be in Init, but Init it does not have info about the input
      CheckResult(OgaCreateGenerator(oga_model_, oga_gen_params_,
                                     &oga_bench_generator_));
      CheckResult(OgaGenerator_AppendTokenSequences(oga_bench_generator_,
                                                    oga_benchmark_sequences_));
    } else {
      if (!oga_processor_)
        throw std::runtime_error(
            "img2txt input received but no multimodal processor is loaded");
      std::vector<const void*> encoded_data(image_count);
      std::vector<size_t> encoded_sizes(image_count);
      std::string tag_prompt;
      for (uint32_t i = 0; i < image_count; i++) {
        encoded_data[i] = images[i].data;
        encoded_sizes[i] = images[i].data_size;
        tag_prompt += image_tag_.empty() ? std::format("<|image_{}|>", i + 1)
                                         : image_tag_;
      }

      CheckResult(OgaLoadImagesFromBuffers(
          encoded_data.data(), encoded_sizes.data(), image_count, &oga_images));
      CheckResult(OgaProcessorProcessImages(oga_processor_, tag_prompt.c_str(),
                                            oga_images, &named_tensors));

      input_ids = BuildMultiModalInputs(token_ptr, token_count, images,
                                        image_count, named_tensors);

      CheckResult(OgaCreateGenerator(oga_model_, oga_gen_params_,
                                     &oga_bench_generator_));
      CheckResult(OgaGenerator_SetInputs(oga_bench_generator_, named_tensors));
    }

    // Run Benchmark
    {
      for (size_t i = 0; i < config_.search.max_length; i++) {
        {
          CheckResult(OgaGenerator_GenerateNextToken(oga_bench_generator_));
        }
        const int32_t* next_tokens = nullptr;
        size_t next_token_count = 0;
        CheckResult(OgaGenerator_GetNextTokens(
            oga_bench_generator_, &next_tokens, &next_token_count));
        if (!next_tokens || next_token_count != 1)
          throw std::runtime_error(
              "Expected exactly one generated token for batch size one");
        const int32_t new_token = next_tokens[0];
        token_callback(new_token);
        output_data_.emplace_back(new_token);

        // early stopping
        if (OgaGenerator_IsDone(oga_bench_generator_) &&
            config_.search.stop_on_eos) {
          break;
        }
      }
    }

    if (oga_bench_generator_) {
      OgaDestroyGenerator(oga_bench_generator_);
      oga_bench_generator_ = 0;
    }

    if (oga_benchmark_sequences_) {
      OgaDestroySequences(oga_benchmark_sequences_);
      oga_benchmark_sequences_ = 0;
    }
  } catch (const std::exception& e) {
    error_message_ = e.what();
    output_data_.clear();
  }

  if (input_ids) OgaDestroyTensor(input_ids);
  if (named_tensors) OgaDestroyNamedTensors(named_tensors);
  if (oga_images) OgaDestroyImages(oga_images);

  return output_data_;
}

void LLMInference::Deinit() {
  BaseInference::Deinit();
  if (!initialized_) {
    error_message_ = "WindowsML->DeInit called before it has been initialized!";
    return;
  }
  output_data_.clear();
  error_message_.clear();

  if (oga_bench_generator_) {
    OgaDestroyGenerator(oga_bench_generator_);
    oga_bench_generator_ = 0;
  }
  if (oga_gen_params_) {
    OgaDestroyGeneratorParams(oga_gen_params_);
    oga_gen_params_ = 0;
  }
  if (oga_benchmark_sequences_) {
    OgaDestroySequences(oga_benchmark_sequences_);
    oga_benchmark_sequences_ = 0;
  }
  if (oga_processor_) {
    OgaDestroyMultiModalProcessor(oga_processor_);
    oga_processor_ = 0;
  }
  if (oga_model_) {
    try {
      OgaDestroyModel(oga_model_);
    } catch (const std::exception& e) {
      logger_(LogLevel::kError,
              "Failed to destroy model: " + std::string(e.what()));
      error_message_ = "Failed to destroy model: " + std::string(e.what());
    }
    oga_model_ = 0;
  }

  try {
    if (backup_genai_config_.has_value()) {
      std::ofstream genai_config_out{backup_genai_config_->first};
      genai_config_out << backup_genai_config_->second.dump(4);
      genai_config_out.close();
    }
  } catch (const std::exception& e) {
    logger_(LogLevel::kFatal,
            "Failed to restore genai_config.json: " + std::string(e.what()));
  }

  initialized_ = false;
}

std::string LLMInference::ResolveImageTag(const std::string& model_path) const {
  const fs::path model_dir(model_path);
  try {
    const fs::path genai_config_path = model_dir / "genai_config.json";
    if (!fs::exists(genai_config_path)) return {};
    std::ifstream genai_config_reader{genai_config_path};
    nlohmann::json genai_config;
    genai_config_reader >> genai_config;

    const auto& model_section = genai_config["model"];
    if (!model_section.contains("image_token_id")) return {};

    const fs::path tokenizer_path = model_dir / "tokenizer.json";
    if (!fs::exists(tokenizer_path)) return {};
    std::ifstream tokenizer_reader{tokenizer_path};
    nlohmann::json tokenizer_json;
    tokenizer_reader >> tokenizer_json;

    auto spell = [&](const char* key) -> std::string {
      if (!model_section.contains(key)) return {};
      const auto id = model_section[key].get<int64_t>();
      for (const auto& added :
           tokenizer_json.value("added_tokens", nlohmann::json::array())) {
        if (added.value("id", int64_t{-1}) == id)
          return added.value("content", std::string{});
      }
      return {};
    };

    const std::string image = spell("image_token_id");
    if (image.empty()) return {};
    const std::string vision_start = spell("vision_start_token_id");
    std::string vision_end = spell("vision_end_token_id");
    if (!vision_start.empty() && vision_end.empty()) {
      for (const auto& added :
           tokenizer_json.value("added_tokens", nlohmann::json::array())) {
        if (added.value("content", std::string{}) == "<|vision_end|>") {
          vision_end = added.value("content", std::string{});
          break;
        }
      }
    }
    return vision_start + image + vision_end;
  } catch (const std::exception& e) {
    logger_(LogLevel::kWarning,
            std::string("Could not resolve the image tag: ") + e.what());
  }
  return {};
}

void LLMInference::SetupGenaiConfigForEP(const std::string& model_path) {
  const auto& device_id = ep_settings_.GetDeviceId().value_or(0);

  if (!winml_devices_.has_value() || winml_devices_->empty()) {
    error_message_ = "No WinML devices found";
    logger_(LogLevel::kError, error_message_);
    return;
  }

  if (winml_devices_->size() < device_id) {
    error_message_ = "Invalid device id";
    logger_(LogLevel::kError, error_message_);
    return;
  }

  const auto& winml_device = (*winml_devices_)[device_id];

  if (!kEPConfigSetup.contains(winml_device.ep)) {
    // No need to update config for EP
    return;
  }

  bool any_updated = false;

  // Update general DML options
  const auto update_dml_config = [&](auto& options) {
    if (!directml_devices_.has_value() || directml_devices_->empty()) {
      throw std::runtime_error("No DirectML devices found");
    }

    if (!winml_device.directml_device_entry.has_value() ||
        winml_device.directml_device_entry.value() >=
            directml_devices_->size()) {
      throw std::runtime_error("Invalid DirectML device id!");
    }

    const auto& device =
        directml_devices_.value()[winml_device.directml_device_entry.value()];
    const auto luuid_h = device.luid_high_part;
    const auto luuid_l = device.luid_low_part;

    options["luid"] = std::format("{}:{}", luuid_h, luuid_l);

    any_updated = true;
  };

  const auto count_openvino_devices = [&](std::string_view dev_type) -> int {
    return std::count_if(winml_devices_->begin(), winml_devices_->end(),
                  [&](const WinMLDevice& device) {
                    return (device.ep == "OpenVINO") &&
                           (device.type.find(dev_type) != std::string::npos);
                  });
  };

  // Update OpenVINO specific options
  const auto update_ov_config = [&](auto& options, auto& genai_config) {
    constexpr size_t kMaxNpuAllocSize = 4032;
    const int max_prompt_len = static_cast<int>(
      config_.search.max_total_length - config_.search.max_length);
    genai_config["search"]["max_length"] = config_.search.max_total_length;

    const auto& device_type = ep_settings_.GetDeviceType();
    const bool is_agentic = ep_settings_.GetIsAgentic().value_or(false);
    const bool is_gpu = device_type.size() >= 3 &&
                        device_type.substr(0, 3) == "GPU";

    if (is_gpu) {
      if (is_agentic) {
        options["enable_causallm"] = "True";
      }
    } else {
      options["load_config"] = std::format(
          R"({{"NPU": {{"MAX_PROMPT_LEN":"{}", "MIN_RESPONSE_LEN":"{}",
          "NPU_TURBO":"YES", "NPU_COMPILER_TYPE":"DRIVER",
          "GENERATE_HINT":"BEST_PERF", "PREFILL_HINT":"{}",
          "NPUW_LLM_ENABLE_PREFIX_CACHING":"{}"}}}})",
          max_prompt_len,
          config_.search.max_length,
          (config_.search.max_total_length > kMaxNpuAllocSize ? "DYNAMIC"
                                                             : "STATIC"),
          (is_agentic ? "YES" : "NO"));
    }
    if (device_type.substr(0, 3) == "GPU" && count_openvino_devices("GPU") > 1) {
      options["device_type"] = std::format("{}{}",
        device_type,
        winml_device.is_descrete.has_value() ? 
          (winml_device.is_descrete.value() ? ".1" : ".0") : "");
    } else {
      options["device_type"] = device_type;
    }

    any_updated = true;
  };

  // Update NvTensorRtRtx specific options
  const auto update_nvep_config = [&](auto& options, auto& genai_config) {
    genai_config["search"]["max_length"] = config_.search.max_total_length;

    any_updated = true;
  };

  // RyzenAI: KV cache is statically sized to max_length_for_kv_cache; align
  // search.max_length (and max_total_length) to it so OGA matches the graph.
  const auto update_ryzenai_config = [&](auto& options, auto& genai_config) {
    int bucket = 0;
    if (options.contains("max_length_for_kv_cache")) {
      const auto& v = options["max_length_for_kv_cache"];
      if (v.is_string())
        bucket = std::stoi(v.get<std::string>());
      else if (v.is_number_integer())
        bucket = v.get<int>();
    }
    if (bucket > 0) {
      if (bucket != config_.search.max_total_length) {
        logger_(LogLevel::kInfo,
                std::format("RyzenAI: aligning max_length {} -> KV bucket {}",
                            config_.search.max_total_length, bucket));
        config_.search.max_total_length = bucket;
      }
      genai_config["search"]["max_length"] = bucket;
    } else {
      genai_config["search"]["max_length"] = config_.search.max_total_length;
    }
    any_updated = true;
  };

  // Model path is already set in the constructor
  const fs::path model_dir(model_path);
  const fs::path genai_config_path = model_dir / "genai_config.json";
  if (!fs::exists(genai_config_path)) {
    error_message_ =
        "genai_config.json does not exist in " + model_dir.string();
    logger_(LogLevel::kError, error_message_);
    return;
  }

  try {
    std::ifstream genai_config_reader{genai_config_path};
    nlohmann::json genai_config;
    genai_config_reader >> genai_config;
    genai_config_reader.close();

    for (auto& value : genai_config["model"]) {
      if (value.is_object() &&
          value.contains("session_options")) {  // Check if value is a
                                                // JSON object
        auto& session_options = value["session_options"];
        if (session_options.contains("provider_options")) {
          for (auto& option : session_options["provider_options"]) {
            // Update provider specific options
            if (option.contains("dml")) {
              update_dml_config(option["dml"]);
            } else if (option.contains("OpenVINO")) {
              update_ov_config(option["OpenVINO"], genai_config);
            } else if (option.contains("NvTensorRtRtx")) {
              update_nvep_config(option["NvTensorRtRtx"], genai_config);
            } else if (option.contains("RyzenAI")) {
              update_ryzenai_config(option["RyzenAI"], genai_config);
            }
          }
        }
      }
    }

    if (any_updated) {
      backup_genai_config_ = {genai_config_path.string(), genai_config};
    } else {
      return;
    }

    std::ofstream genai_config_out{genai_config_path};
    genai_config_out << genai_config.dump(4);
    genai_config_out.close();

    logger_(LogLevel::kInfo, "Updated " + genai_config_path.string());
  } catch (const std::exception& e) {
    error_message_ = "Failed to generate genai_config.json";
    logger_(LogLevel::kFatal, std::format("{}: {}", error_message_, e.what()));
  }
}

LLMInference::~LLMInference() {
  if (initialized_) Deinit();

  OgaShutdown();
}

}  // namespace infer
}  // namespace IHV
}  // namespace cil

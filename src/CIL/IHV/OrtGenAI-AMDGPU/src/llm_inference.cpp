#include "llm_inference.h"

#include <windows.h>

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;

namespace cil {
namespace IHV {
namespace infer {
namespace {

void CheckResult(OgaResult* result) {
  if (result == nullptr) return;
  const std::string message = OgaResultGetError(result);
  OgaDestroyResult(result);
  throw std::runtime_error(message);
}

size_t CommonPrefix(const std::vector<int32_t>& cached, const int32_t* tokens,
                    uint32_t token_count) {
  size_t limit = cached.size();
  if (static_cast<size_t>(token_count) < limit) limit = token_count;
  size_t i = 0;
  for (; i < limit; ++i) {
    if (cached[i] != tokens[i]) break;
  }
  return i;
}

fs::path ModelDirectory(const std::string& model_path) {
  fs::path path = fs::absolute(fs::path(model_path));
  if (fs::is_regular_file(path)) path = path.parent_path();
  if (!fs::is_directory(path) || !fs::exists(path / "genai_config.json")) {
    throw std::runtime_error(
        "OrtGenAI-AMDGPU needs the model directory containing "
        "genai_config.json, got: " +
        path.string());
  }
  return path;
}

}  // namespace

OrtGenAIAMDGPUInference::OrtGenAIAMDGPUInference(std::string model_path,
                                                 std::string dependency_path,
                                                 std::string ep_settings,
                                                 Logger logger)
    : model_path_(std::move(model_path)),
      dependency_path_(std::move(dependency_path)),
      logger_(std::move(logger)) {
  if (ep_settings.empty()) return;
  try {
    const auto settings = nlohmann::json::parse(ep_settings);
    const auto device_type = settings.value("device_type", "GPU");
    if (device_type != "GPU") {
      error_message_ = "OrtGenAI-AMDGPU supports only device_type=GPU";
      return;
    }
    provider_library_ = settings.value("provider_library", provider_library_);
    profile_ = settings.value("profile", profile_);
    is_agentic_ = settings.value("IsAgentic", false);
  } catch (const std::exception& ex) {
    error_message_ =
        std::string("failed to parse OrtGenAI-AMDGPU settings: ") + ex.what();
  }
}

OrtGenAIAMDGPUInference::~OrtGenAIAMDGPUInference() {
  if (initialized_) Deinit();
  OgaShutdown();
}

const API_IHV_DeviceList_t* OrtGenAIAMDGPUInference::EnumerateDevices() {
  static API_IHV_DeviceList_t* devices = [] {
    auto* list = static_cast<API_IHV_DeviceList_t*>(std::malloc(
        sizeof(API_IHV_DeviceList_t) + sizeof(API_IHV_DeviceInfo_t)));
    if (list == nullptr) return list;
    list->count = 1;
    list->device_info_data[0].device_id = 0;
    constexpr char kName[] = "AMD GPU";
    std::memcpy(list->device_info_data[0].device_name, kName, sizeof(kName));
    return list;
  }();
  if (devices == nullptr) {
    error_message_ = "failed to allocate the OrtGenAI-AMDGPU device list";
  }
  return devices;
}

void OrtGenAIAMDGPUInference::Init(const std::string& model_config) {
  if (!error_message_.empty()) return;
  if (initialized_) {
    error_message_ = "OrtGenAI-AMDGPU->Init called while already initialized";
    return;
  }

  try {
    const auto config = nlohmann::json::parse(model_config);
    const auto& search = config.at("search");
    max_new_tokens_ = search.at("max_length").get<int>();
    // The harness uses search.max_length as the new-token budget and writes
    // search.max_total_length as input + new tokens. OGA's max_length is the
    // total sequence length, so a long prompt fails if those are conflated.
    max_total_length_ = search.value("max_total_length", max_new_tokens_);
    stop_on_eos_ = search.value("stop_on_eos", true);
    top_k_ = search.value("top_k", top_k_);
    top_p_ = search.value("top_p", top_p_);
    temperature_ = search.value("temperature", temperature_);
    if (max_new_tokens_ < 1) {
      throw std::runtime_error("search.max_length must be at least 1");
    }

    fs::path provider_path(provider_library_);
    if (provider_path.is_relative()) {
      provider_path = fs::path(dependency_path_) / provider_path;
    }
    provider_path = fs::absolute(provider_path);
    if (!fs::is_regular_file(provider_path)) {
      throw std::runtime_error("AMDGPU provider library not found: " +
                               provider_path.string());
    }

    const fs::path runtime_dir = fs::absolute(dependency_path_);
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    AddDllDirectory(runtime_dir.c_str());
    AddDllDirectory(provider_path.parent_path().c_str());

    // hipgpu.dll is the OGA execution-provider library shipped in hip-ep.zip.
    // Registration replaces the WindowsML catalog lookup. OGA keeps the name
    // for the life of the process, and a later prompt re-inits when its
    // search config changes, so a second register call is an error.
    static std::string registered_provider_path;
    const std::string provider_path_string = provider_path.string();
    if (registered_provider_path.empty()) {
      OgaRegisterExecutionProviderLibrary("AMDGPUExecutionProvider",
                                          provider_path_string.c_str());
      registered_provider_path = provider_path_string;
      logger_(API_IHV_INFO, "Registered AMDGPUExecutionProvider from " +
                                provider_path_string);
    } else if (registered_provider_path != provider_path_string) {
      throw std::runtime_error(
          "AMDGPUExecutionProvider is already registered from " +
          registered_provider_path);
    } else {
      logger_(API_IHV_INFO,
              "AMDGPUExecutionProvider already registered from " +
                  provider_path_string);
    }

    const auto model_dir = ModelDirectory(model_path_);
    OgaConfig* oga_config = nullptr;
    CheckResult(OgaCreateConfig(model_dir.string().c_str(), &oga_config));
    try {
      CheckResult(OgaConfigClearProviders(oga_config));
      CheckResult(
          OgaConfigAppendProvider(oga_config, "AMDGPUExecutionProvider"));
      if (!profile_.empty()) {
        CheckResult(OgaConfigSetProviderOption(oga_config,
                                               "AMDGPUExecutionProvider",
                                               "profile", profile_.c_str()));
      }
      CheckResult(OgaCreateModelFromConfig(oga_config, &model_));
    } catch (...) {
      OgaDestroyConfig(oga_config);
      throw;
    }
    OgaDestroyConfig(oga_config);
    logger_(API_IHV_INFO, "Loaded OGA model " + model_dir.string());

    CheckResult(OgaCreateGeneratorParams(model_, &params_));
    CheckResult(OgaGeneratorParamsSetSearchNumber(params_, "top_p", top_p_));
    CheckResult(OgaGeneratorParamsSetSearchNumber(params_, "top_k", top_k_));
    CheckResult(OgaGeneratorParamsSetSearchNumber(params_, "temperature",
                                                  temperature_));
    CheckResult(OgaGeneratorParamsSetSearchNumber(params_, "min_length", 1));
    CheckResult(OgaGeneratorParamsSetSearchNumber(params_, "max_length",
                                                  max_total_length_));
    CheckResult(OgaCreateGenerator(model_, params_, &generator_));
    CheckResult(OgaCreateSequences(&sequences_));
  } catch (const std::exception& ex) {
    error_message_ = ex.what();
    Deinit();
    error_message_ = ex.what();
    return;
  }

  output_data_.reserve(static_cast<size_t>(max_new_tokens_));
  cached_prompt_.clear();
  initialized_ = true;
}

void OrtGenAIAMDGPUInference::RecreateGenerator() {
  if (generator_ != nullptr) {
    OgaDestroyGenerator(generator_);
    generator_ = nullptr;
  }
  CheckResult(OgaCreateGenerator(model_, params_, &generator_));
  cached_prompt_.clear();
}

void OrtGenAIAMDGPUInference::AppendAgenticPrompt(const int32_t* tokens,
                                                  uint32_t token_count) {
  // The next turn resubmits the whole transcript. It extends the previous
  // prompt with the recorded reply, so the generated tokens are not part of
  // the reusable prefix.
  const size_t prefix = CommonPrefix(cached_prompt_, tokens, token_count);
  const bool had_cache = !cached_prompt_.empty();
  if (generator_ == nullptr || prefix == 0) {
    RecreateGenerator();
    CheckResult(OgaGenerator_AppendTokens(generator_, tokens, token_count));
    if (had_cache) {
      logger_(API_IHV_INFO, "Prefix cache miss, prefilled " +
                                std::to_string(token_count) + " tokens");
    }
    return;
  }

  const size_t current = OgaGenerator_GetSequenceCount(generator_, 0);
  if (prefix > current) {
    RecreateGenerator();
    CheckResult(OgaGenerator_AppendTokens(generator_, tokens, token_count));
    logger_(API_IHV_INFO, "Prefix cache miss, prefilled " +
                              std::to_string(token_count) + " tokens");
    return;
  }
  if (prefix < current) {
    CheckResult(OgaGenerator_RewindTo(generator_, prefix));
  }
  if (prefix < token_count) {
    CheckResult(OgaGenerator_AppendTokens(generator_, tokens + prefix,
                                          token_count - prefix));
  }
  logger_(API_IHV_INFO, "Prefix cache reused " + std::to_string(prefix) + "/" +
                            std::to_string(token_count) + " prompt tokens");
}

const std::vector<int32_t>& OrtGenAIAMDGPUInference::Run(
    const int32_t* tokens, uint32_t token_count,
    std::function<void(uint32_t)> token_callback) {
  output_data_.clear();
  error_message_.clear();
  if (!initialized_) {
    error_message_ = "OrtGenAI-AMDGPU->Run called before Init";
    return output_data_;
  }
  if (tokens == nullptr || token_count == 0) {
    error_message_ = "OrtGenAI-AMDGPU received no prompt tokens";
    return output_data_;
  }

  try {
    if (is_agentic_) {
      AppendAgenticPrompt(tokens, token_count);
    } else {
      CheckResult(OgaAppendTokenSequence(tokens, token_count, sequences_));
      CheckResult(OgaGenerator_AppendTokenSequences(generator_, sequences_));
    }
    for (int generated = 0; generated < max_new_tokens_; ++generated) {
      CheckResult(OgaGenerator_GenerateNextToken(generator_));
      const int32_t count = OgaGenerator_GetSequenceCount(generator_, 0);
      const int32_t token =
          OgaGenerator_GetSequenceData(generator_, 0)[count - 1];
      output_data_.push_back(token);
      if (token_callback) token_callback(static_cast<uint32_t>(token));
      if (stop_on_eos_ && OgaGenerator_IsDone(generator_)) break;
    }

    if (is_agentic_) {
      cached_prompt_.assign(tokens, tokens + token_count);
    } else {
      OgaDestroyGenerator(generator_);
      generator_ = nullptr;
      CheckResult(OgaCreateGenerator(model_, params_, &generator_));
      OgaDestroySequences(sequences_);
      sequences_ = nullptr;
      CheckResult(OgaCreateSequences(&sequences_));
    }
  } catch (const std::exception& ex) {
    error_message_ = ex.what();
    output_data_.clear();
    if (is_agentic_) {
      cached_prompt_.clear();
      if (generator_ != nullptr) {
        OgaDestroyGenerator(generator_);
        generator_ = nullptr;
      }
    }
  }
  return output_data_;
}

void OrtGenAIAMDGPUInference::Deinit() {
  output_data_.clear();
  cached_prompt_.clear();
  if (generator_ != nullptr) {
    OgaDestroyGenerator(generator_);
    generator_ = nullptr;
  }
  if (sequences_ != nullptr) {
    OgaDestroySequences(sequences_);
    sequences_ = nullptr;
  }
  if (params_ != nullptr) {
    OgaDestroyGeneratorParams(params_);
    params_ = nullptr;
  }
  if (model_ != nullptr) {
    OgaDestroyModel(model_);
    model_ = nullptr;
  }
  initialized_ = false;
}

}  // namespace infer
}  // namespace IHV
}  // namespace cil

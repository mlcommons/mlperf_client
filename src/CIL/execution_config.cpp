#include "execution_config.h"

#include <log4cxx/logger.h>

#include <algorithm>
#include <fstream>
#include <iostream>

#include "benchmark/runner.h"
#include "execution_provider.h"
#include "execution_provider_config.h"
#include "json_schema.h"
#include "utils.h"

using namespace log4cxx;

LoggerPtr loggerExecutionConfig(Logger::getLogger("ExecutionConfig"));

namespace cil {

bool ExecutionConfig::ValidateAndParse(
    const std::string& json_file_path, const std::string& schema_file_path,
    const std::map<std::string, std::string>& config_verification_files) {
  config_verified_ = false;
  config_category_.clear();
  // Load the JSON data
  nlohmann::json json_data;
  std::ifstream json_file(json_file_path);
  if (!json_file.is_open()) {
    LOG4CXX_ERROR(loggerExecutionConfig, "Failed to open " << json_file_path);
    return false;
  }

  try {
    json_file >> json_data;
    // Validate the JSON data against the schema
    if (std::string error_string =
            cil::ValidateJSONSchema(schema_file_path, json_data);
        !error_string.empty()) {
      LOG4CXX_ERROR(loggerExecutionConfig, "Failed to validate config file "
                                               << json_file_path << ", "
                                               << error_string);
      return false;
    }
    FromJson(json_data);
    optimization_keys_ = nlohmann::json::object();
    const auto eps_schema = GetEPsConfigSchema(schema_file_path);
    for (const auto& [ep_name, fields] : eps_schema.items()) {
      for (const auto& [key, field_schema] : fields.items()) {
        if (!field_schema.contains("x-optimization")) continue;
        optimization_keys_[ep_name][key] = {
            {"optimization", field_schema.at("x-optimization")},
            {"off", field_schema.value("x-optimization-off",
                                       nlohmann::json::array())}};
      }
    }
    if (const auto error = FindUndeclaredOptimizations(); !error.empty()) {
      LOG4CXX_ERROR(loggerExecutionConfig,
                    "Invalid config file " << json_file_path << ", " << error);
      return false;
    }
  } catch (const std::exception& e) {
    std::string error =
        "Failed to parse JSON file: " + json_file_path + ", " + e.what();
    LOG4CXX_ERROR(loggerExecutionConfig, error);
    return false;
  }

  config_file_name_ = fs::path(json_file_path).filename().string();
  if (config_verification_files.empty()) return true;

  config_file_hash_ =
      utils::ComputeFileSHA256(json_file_path, loggerExecutionConfig);
  if (config_file_hash_.empty()) {
    LOG4CXX_ERROR(loggerExecutionConfig,
                  "Failed to compute the hash of the config file");
    return true;
  }

  for (const auto& [category, verification_file] : config_verification_files) {
    if (VerifyConfigFileHash(verification_file, config_file_hash_,
                             config_file_name_)) {
      if (category.empty()) {
        config_verified_ = true;
      } else {
        config_category_ = category;
      }
      if (config_verified_ && !config_category_.empty()) break;
    }
  }

  return true;
}

void ExecutionConfig::from_json(const nlohmann::json& j, ExecutionConfig& obj) {
  const auto system_json = j.at("SystemConfig");
  obj.system_config_.FromJson(system_json);

  const auto& scenarios_json = j.at("Scenarios");
  for (const auto& scenario_json : scenarios_json) {
    ScenarioConfig scenario_config;
    scenario_config.FromJson(scenario_json, obj.system_config_.GetBaseDir());
    obj.scenarios_.emplace_back(scenario_config);
  }
}

bool ExecutionConfig::VerifyConfigFileHash(
    std::string_view verification_file_path, std::string_view hash,
    std::string& file_name) const {
  nlohmann::json verification_json;
  std::ifstream verification_file{std::string(verification_file_path)};

  if (!verification_file.is_open()) {
    LOG4CXX_ERROR(
        loggerExecutionConfig,
        "Failed to open config verification file: " << verification_file_path);
    return true;
  }

  try {
    verification_file >> verification_json;
  } catch (const std::exception& e) {
    LOG4CXX_ERROR(
        loggerExecutionConfig,
        "Failed to parse config verification file: " << verification_file_path);
    return true;
  }

  for (const auto& [key, value] : verification_json.items())
    if (key == hash) {
      file_name = value;
      return true;
    }

  return false;
}

void SystemConfig::from_json(const nlohmann::json& j, SystemConfig& obj) {
  // DownloadBehavior is optional, so we have to check if it exists
  if (j.contains("DownloadBehavior")) {
    j.at("DownloadBehavior").get_to(obj.download_behavior_);
  }
  if (j.contains("CacheLocalFiles")) {
    j.at("CacheLocalFiles").get_to(obj.cache_local_files_);
  }
  // comment is optional, so we have to check if it exists
  if (j.contains("Comment")) {
    j.at("Comment").get_to(obj.comment_);
  }
  std::string tempPath = j.value("TempPath", "");
  if (tempPath.empty()) {
    obj.temp_path_ = "";
    obj.is_temp_path_correct_ = true;
  } else {
    std::string original_temp_path = tempPath;
    // Remove file scheme if it exists in the path, file starts with file://
    if (tempPath.find("file://") == 0) {
      tempPath = tempPath.substr(7);
    }
    // Normalize the path
    tempPath = utils::NormalizePath(tempPath);
    // Check if there's any illegal characters in the path
    if (!utils::IsValidPath(tempPath)) {
      LOG4CXX_ERROR(
          loggerExecutionConfig,
          "TempPath contains illegal characters: " << original_temp_path);
    } else {
      std::filesystem::path p = tempPath;
      if (p.is_relative()) {
        p = std::filesystem::absolute(p);
      }
      obj.temp_path_ = p.string();
      obj.is_temp_path_correct_ = true;
    }
  }
  if (j.contains("EPDependenciesConfigPath")) {
    j.at("EPDependenciesConfigPath").get_to(obj.ep_dependencies_config_path_);
  }
  std::string python_path = j.value("PythonPath", "");
  if (python_path.find("file://") == 0) {
    python_path = python_path.substr(7);
  }
  obj.python_path_ = python_path;
  // Validate the base directory
  if (j.contains("BaseDir")) {
    std::string base_dir = j.value("BaseDir", "");
    if (base_dir.find("file://") == 0) {
      base_dir = base_dir.substr(7);
      // Base directory should be a existing directory
      if (auto base_dir_path = fs::path(base_dir);
          !fs::exists(base_dir_path) || !fs::is_directory(base_dir_path)) {
        LOG4CXX_ERROR(loggerExecutionConfig,
                      "BaseDir is not a valid directory: " << base_dir);
      } else {
        obj.base_dir_ = base_dir;
        obj.is_base_dir_correct_ = true;
      }
    } else {
      LOG4CXX_ERROR(loggerExecutionConfig,
                    "BaseDir should start with file://: " << base_dir);
    }
  } else {
    obj.base_dir_ = "";
    obj.is_base_dir_correct_ = true;
  }
}

std::vector<std::string> ScenarioConfig::GetInputs() const {
  std::vector<std::string> result;
  for (const auto& [type, path] : inputs_)
    if (allowed_input_type_ == type || allowed_input_type_ == "both")
      result.emplace_back(path);

  return result;
}

std::vector<std::string> ScenarioConfig::GetInputTypes() const {
  std::vector<std::string> result;
  for (const auto& [type, path] : inputs_)
    if (std::ranges::find(result, type) == result.end())
      result.emplace_back(type);

  return result;
}

ScenarioConfig::ModelsMap ScenarioConfig::GetModelFiles() const {
  ModelsMap paths;
  auto retrievePathsFromModel = [&paths](const ModelConfig& model) {
    std::string model_key = model.GetFilePath() + "_" +
                            model.GetDataFilePath() + "_" +
                            model.GetTokenizerPath();

    if (auto& file_path = model.GetFilePath();
        !model.GetFilePath().empty() &&
        std::find_if(paths.begin(), paths.end(),
                     [&file_path](const auto& path) {
                       return path.first == file_path;
                     }) == paths.end())
      paths.push_back({model.GetFilePath(), model_key});
  };

  auto retrievePathsFromExecutionProvider =
      [&retrievePathsFromModel](const ExecutionProviderConfig& ep) {
#if IGNORE_FILES_FROM_DISABLED_EPS && 1
        if (ep.GetLibraryPath().empty() &&
            !cil::BenchmarkRunner::IsEpSupportedOnThisPlatform(
                "", ep.GetFullName()))
          return;
#endif
        for (const auto& model : ep.GetModels()) retrievePathsFromModel(model);
      };

  for (const auto& model : models_) retrievePathsFromModel(model);
  for (const auto& ep : execution_providers_)
    retrievePathsFromExecutionProvider(ep);
  return paths;
}

std::unordered_map<std::string, std::string>
ScenarioConfig::GetModelExtraFiles() const {
  std::unordered_map<std::string, std::string> paths;
  auto retrievePathsFromModel = [&paths](const ModelConfig& model) {
    std::string model_key = model.GetFilePath() + "_" +
                            model.GetDataFilePath() + "_" +
                            model.GetTokenizerPath();
    if (!model.GetDataFilePath().empty())
      paths[model.GetDataFilePath()] = model_key;

    if (!model.GetTokenizerPath().empty())
      paths[model.GetTokenizerPath()] = model_key;

    for (const auto& path : model.GetAdditionalPaths()) paths[path] = model_key;
  };

  auto retrievePathsFromExecutionProvider =
      [&retrievePathsFromModel](const ExecutionProviderConfig& ep) {
#if IGNORE_FILES_FROM_DISABLED_EPS && 1
        if (ep.GetLibraryPath().empty() &&
            !cil::BenchmarkRunner::IsEpSupportedOnThisPlatform(
                "", ep.GetFullName()))
          return;
#endif
        for (const auto& model : ep.GetModels()) retrievePathsFromModel(model);
      };

  for (const auto& model : models_) retrievePathsFromModel(model);
  for (const auto& ep : execution_providers_)
    retrievePathsFromExecutionProvider(ep);

  return paths;
}

ModelConfig ScenarioConfig::GetModelByFilePath(
    const std::string& file_path) const {
  for (const auto& model : models_)
    if (model.GetFilePath() == file_path) return model;
  return ModelConfig();
}

const std::map<std::string, std::vector<std::string>>
ScenarioConfig::GetExecutionProvidersDependencies() const {
  std::map<std::string, std::vector<std::string>> dependencies_map;
  for (const auto& ep : execution_providers_) {
    std::vector<std::string> dependencies;
    for (const auto& dep : ep.GetDependencies()) {
      dependencies.push_back(dep);
    }
    if (!dependencies.empty()) dependencies_map[ep.GetName()] = dependencies;
  }
  return dependencies_map;
}

void ScenarioConfig::from_json(const nlohmann::json& j, ScenarioConfig& obj,
                               const std::string& base_dir) {
  j.at("Name").get_to(obj.name_);
  obj.display_name_ = obj.name_;
  obj.name_ = utils::StringToLowerCase(obj.name_);

  const std::string aliased_base_name =
      BenchmarkRunner::LookupScenarioNameAlias(obj.name_);

  if (j.contains("IsVision")) {
    const bool is_vision = j.at("IsVision").get<bool>();
    obj.is_vision_ = is_vision;
    const bool vision_capable = BenchmarkRunner::IsImg2TxtScenario(obj.name_);
    if (is_vision && !vision_capable)
      throw std::invalid_argument("Scenario " + obj.display_name_ +
                                  " does not support IsVision: true");
    if (!is_vision && vision_capable) {
      if (aliased_base_name.empty())
        throw std::invalid_argument(
            "Scenario img2txt requires IsVision: true or no IsVision");
      obj.name_ = "txt2txt";
    }
  }

  const bool is_llm = BenchmarkRunner::IsLLMScenario(obj.name_);
  const bool is_image = BenchmarkRunner::IsImageScenario(obj.name_);
  const bool is_img2txt = BenchmarkRunner::IsImg2TxtScenario(obj.name_);

  const auto& models_json = j.at("Models");
  for (const auto& model_json : models_json) {
    ModelConfig model;
    model.FromJson(model_json, base_dir);
    if (is_llm || is_img2txt) {
      if (model.GetTokenizerPath().empty())
        LOG4CXX_ERROR(
            loggerExecutionConfig,
            "Configuration for the " + obj.name_ + " model "
                << model.GetName()
                << " is not valid, make sure to provide TokenizerPath");
      if (!aliased_base_name.empty())
        model.SetModelBaseNameIfEmpty(aliased_base_name);
      if (!model.GetModelBaseName().empty())
        model.SetModelDisplayNameIfEmpty(
            BenchmarkRunner::ModelBaseNameToPrettyName(
                model.GetModelBaseName()));
    } else if (is_image) {
      if (!aliased_base_name.empty())
        model.SetModelBaseNameIfEmpty(aliased_base_name);
      if (!model.GetModelBaseName().empty())
        model.SetModelDisplayNameIfEmpty(
            BenchmarkRunner::ModelBaseNameToPrettyName(
                model.GetModelBaseName()));
    }
    obj.models_.emplace_back(model);
  }

  auto appendInputsFn = [&](std::string_view c, const nlohmann::json& arr) {
    if (!arr.is_array()) return;
    for (const auto& s : arr) {
      if (!s.is_string()) continue;
      obj.inputs_.emplace_back(std::string(c), s.get<std::string>());
    }
  };

  if (const auto& inputs_json = j.at("InputFilePath"); inputs_json.is_array()) {
    // Backward compatibility: ["s1","s2", ...] treat as group "base"
    appendInputsFn("base", inputs_json);
  } else {
    for (const auto& [key, arr] : inputs_json.items()) appendInputsFn(key, arr);
  }

  j.at("ResultsVerificationFile").get_to(obj.results_file_);
  j.at("DataVerificationFile").get_to(obj.data_verification_file_);
  j.at("Iterations").get_to(obj.iterations_);
  if (j.contains("WarmUp")) {
    j.at("WarmUp").get_to(obj.iterations_warmup_);
  } else {
    obj.iterations_warmup_ = 1;
  }
  if (j.contains("Delay")) {
    j.at("Delay").get_to(obj.inference_delay_);
  } else {
    obj.inference_delay_ = (is_llm || is_image || is_img2txt) ? 5.0 : 0.0;
  }
  if (j.contains("IsAgentic")) j.at("IsAgentic").get_to(obj.is_agentic_);
  if (j.contains("Optimizations"))
    j.at("Optimizations").get_to(obj.optimizations_);
  if (j.contains("ToolsExecution"))
    j.at("ToolsExecution").get_to(obj.tools_execution_);
  if (j.contains("AssetsPath")) j.at("AssetsPath").get_to(obj.assets_);

  const auto& execution_providers_json = j.at("ExecutionProviders");
  for (const auto& ep_json : execution_providers_json) {
    ExecutionProviderConfig epc;
    epc.FromJson(ep_json, base_dir);
    obj.execution_providers_.emplace_back(epc);
  }

  // Prepend base directory for relative paths, if needed

  for (auto& [c, input] : obj.inputs_)
    input = utils::PrependBaseDirIfNeeded(input, base_dir);

  obj.results_file_ =
      utils::PrependBaseDirIfNeeded(obj.results_file_, base_dir);

  obj.data_verification_file_ =
      utils::PrependBaseDirIfNeeded(obj.data_verification_file_, base_dir);

  for (auto& asset : obj.assets_) {
    asset = utils::PrependBaseDirIfNeeded(asset, base_dir);
  }
}

nlohmann::json ScenarioConfig::ToJson() const {
  nlohmann::json j;
  j["Name"] = name_;
  j["InputFilePath"] = inputs_;
  j["AssetsPath"] = assets_;
  j["ResultsVerificationFile"] = results_file_;
  j["DataVerificationFile"] = data_verification_file_;
  j["Iterations"] = iterations_;
  j["IsAgentic"] = is_agentic_;
  if (!optimizations_.empty()) j["Optimizations"] = optimizations_;
  if (is_vision_) j["IsVision"] = *is_vision_;
  j["ToolsExecution"] = tools_execution_;
  // we need to serialize the models and execution providers
  j["Models"] = nlohmann::json::array();
  for (const auto& model : models_) {
    j["Models"].push_back(model.ToJson());
  }
  j["ExecutionProviders"] = nlohmann::json::array();
  for (const auto& ep : execution_providers_) {
    j["ExecutionProviders"].push_back(ep.ToJson());
  }
  return j;
}

bool ScenarioConfig::HasNonBasePrompts() const {
  if (allowed_input_type_ == "base") return false;
  return std::ranges::any_of(inputs_,
                             [](const auto& p) { return p.first != "base"; });
}

bool ExecutionConfig::isConfigFileValid(const std::string& json_path) {
  bool isValid = true;
  if (json_path.empty()) {
    isValid = false;
  } else {
    fs::path json_file_path(json_path);
    if (!fs::exists(json_file_path) || !fs::is_regular_file(json_file_path)) {
      isValid = false;
    }
    // check if the file is a json file
    if (isValid && json_file_path.extension() != ".json") {
      isValid = false;
    }
  }
  return isValid;
}

std::filesystem::path GetExecutionProviderParentLocation(
    const cil::ExecutionProviderConfig& ep_config,
    const std::string& deps_dir) {
  const auto& ep_name = ep_config.GetName();

  auto library_path = ep_config.GetLibraryPath();

  // create path variable to store the destination directory
  fs::path dest_dir;
  if (!library_path.empty()) {
    // Remove the file:// prefix if it exists
    if (library_path.find("file://") == 0) {
      library_path = library_path.substr(7);
    }
    dest_dir = fs::path(library_path).parent_path();
  } else {
    dest_dir = fs::path(deps_dir) / cil::GetEPDependencySubdirPath(ep_name);
  }
  return dest_dir;
}

nlohmann::json ExecutionConfig::GetEPsConfigSchema(
    const std::string& schema_file_path) {
  nlohmann::json output = nlohmann::json::object();
  try {
    std::ifstream file(schema_file_path);
    if (!file.is_open()) {
      LOG4CXX_ERROR(loggerExecutionConfig,
                    "Failed to open the schema file: " << schema_file_path);
      return output;
    }
    nlohmann::json schema;
    file >> schema;
    if (!(schema.contains("properties") &&
          schema["properties"].contains("Scenarios"))) {
      LOG4CXX_ERROR(loggerExecutionConfig,
                    "'Scenarios' field not found: " << schema_file_path);
      return output;
    }
    const auto& scenarios = schema["properties"]["Scenarios"];
    if (!(scenarios.contains("items") &&
          scenarios["items"].contains("properties") &&
          scenarios["items"]["properties"].contains("ExecutionProviders"))) {
      LOG4CXX_ERROR(
          loggerExecutionConfig,
          "'ExecutionProviders' field not found: " << schema_file_path);
      return output;
    }
    const auto& execution_providers_schema =
        scenarios["items"]["properties"]["ExecutionProviders"];
    if (!(execution_providers_schema.contains("type") &&
          execution_providers_schema["type"] == "array")) {
      LOG4CXX_ERROR(
          loggerExecutionConfig,
          "'ExecutionProviders' field is not an array: " << schema_file_path);
      return output;
    }
    if (!execution_providers_schema.contains("items") ||
        !execution_providers_schema["items"].contains("properties")) {
      return output;
    }

    const auto& item_properties =
        execution_providers_schema["items"]["properties"];

    if (!execution_providers_schema["items"].contains("allOf")) {
      return output;
    }

    for (const auto& condition : execution_providers_schema["items"]["allOf"]) {
      if (!condition.contains("if") || !condition.contains("then")) {
        continue;
      }
      if (condition["if"].contains("properties") &&
          condition["if"]["properties"].contains("Name")) {
        std::string name_value =
            condition["if"]["properties"]["Name"].value("const", "");
        nlohmann::json fields = nlohmann::json::object();

        if (condition["then"].contains("properties") &&
            condition["then"]["properties"].contains("Config") &&
            condition["then"]["properties"]["Config"].contains("properties")) {
          for (const auto& [prop_name, prop_schema] :
               condition["then"]["properties"]["Config"]["properties"]
                   .items()) {
            fields[prop_name] = prop_schema;
          }
        }
        output[name_value] = fields;
      }
    }
  } catch (const std::exception& e) {
    LOG4CXX_ERROR(loggerExecutionConfig,
                  "Error parsing schema file: " << schema_file_path);
  }

  return output;
}

std::string ExecutionConfig::FindUndeclaredOptimizations() const {
  std::string errors;
  for (const auto& scenario : scenarios_) {
    const auto& declared = scenario.GetOptimizations();
    for (const auto& ep : scenario.GetExecutionProviders()) {
      const auto keys = optimization_keys_.find(ep.GetName());
      if (keys == optimization_keys_.end()) continue;
      const auto& config = ep.GetConfig();
      for (const auto& [key, tag] : keys->items()) {
        const auto value = config.find(key);
        if (value == config.end()) continue;
        const auto& off = tag.at("off");
        if (std::find(off.begin(), off.end(), *value) != off.end()) continue;
        const auto optimization = tag.at("optimization").get<std::string>();
        if (std::ranges::find(declared, optimization) != declared.end())
          continue;
        if (!errors.empty()) errors += "; ";
        errors += "scenario " + scenario.GetDisplayName() + ", EP " +
                  ep.GetName() + ": \"" + key + "\": " + value->dump() +
                  " enables " + optimization +
                  " which is not listed in the scenario's Optimizations";
      }
    }
  }
  return errors;
}

}  // namespace cil
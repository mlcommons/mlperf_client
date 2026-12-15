#include "system_controller.h"

#include <log4cxx/logger.h>

#include <chrono>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

#include "benchmark/runner.h"
#include "benchmark_logger.h"
#include "benchmark_result.h"
#include "common/json_schema.h"
#include "ep_dependencies_manager.h"
#include "execution_config.h"
#include "execution_provider.h"
#include "progress_tracker_handler.h"
#include "unpacker.h"
#include "utils.h"

using namespace log4cxx;
namespace fs = std::filesystem;
namespace utils = cil::utils;

const LoggerPtr loggerSystemController(Logger::getLogger("SystemController"));

namespace cli {

std::atomic<bool> SystemController::interrupt_(false);

SystemController::SystemController(const std::string& json_config_path,
                                   std::shared_ptr<cil::Unpacker> unpacker,
                                   const std::string& output_dir,
                                   const std::string& data_dir,
                                   const bool skip_failed_prompts
#ifdef _WIN32
                                   ,
                                   const bool wpr_enabled
#endif
    )
    : json_config_path_(json_config_path),
      unpacker_(unpacker),
      output_dir_(output_dir),
      data_dir_(data_dir.empty() ? "data" : data_dir),
      skip_failed_prompts_(skip_failed_prompts)
#ifdef _WIN32      
      ,
      wpr_enabled_(wpr_enabled) 
#endif
{
  std::signal(SIGINT, &SystemController::InterruptHandler);
}

SystemController::~SystemController() = default;

bool SystemController::Config(bool temp_dir_overriden) {
  using enum cil::Unpacker::Asset;

  if (!cil::ExecutionConfig::isConfigFileValid(json_config_path_)) {
    LOG4CXX_ERROR(loggerSystemController,
                  "Config file is not a json file: " << json_config_path_);
    return false;
  }

  if (!unpacker_->UnpackAsset(kConfigSchema, config_schema_path_)) {
    LOG4CXX_ERROR(loggerSystemController,
                  "Failed to unpack config schema, aborting...");
    return false;
  }

  // Config validation and parsing
  std::string config_verification_file_path;
  if (!unpacker_->UnpackAsset(kConfigVerificationFile,
                              config_verification_file_path)) {
    LOG4CXX_ERROR(loggerSystemController,
                  "Failed to unpack config verification file, aborting...");
    return false;
  }

  config_ = std::make_unique<cil::ExecutionConfig>();
  bool json_loaded =
      config_->ValidateAndParse(json_config_path_, config_schema_path_,
                                {{"", config_verification_file_path}});

  if (!json_loaded) {
    LOG4CXX_ERROR(loggerSystemController,
                  "Unable to load scenarios from config, aborting...");
    return false;
  }

  for (const auto& [ep_name, key, value] : ep_params_) {
    const auto qualified_key = ep_name.empty() ? key : ep_name + "." + key;
    try {
      if (!SetEPParam(ep_name, key, value)) {
        LOG4CXX_ERROR(loggerSystemController, "--ep-param EP \""
                                                  << ep_name
                                                  << "\" matches no EP in the "
                                                     "config, aborting...");
        return false;
      }
    } catch (const std::invalid_argument& error) {
      LOG4CXX_ERROR(loggerSystemController, "Invalid --ep-param \""
                                                << qualified_key
                                                << "\": " << error.what());
      return false;
    }
    LOG4CXX_INFO(loggerSystemController, "EP parameter override used: "
                                             << qualified_key << "=" << value);
  }

  if (!temp_dir_overriden && !config_->GetSystemConfig().IsTempPathCorrect()) {
    LOG4CXX_ERROR(loggerSystemController,
                  "Temp path is not valid, aborting...");
    return false;
  }
  if (!config_->GetSystemConfig().IsBaseDirCorrect()) {
    LOG4CXX_ERROR(loggerSystemController,
                  "Base dir is not a valid absolute path, aborting...");
    return false;
  }

  if (!temp_dir_overriden) {
    auto temp_path = config_->GetSystemConfig().GetTempPath();
    if (temp_path.empty()) {
      temp_path = unpacker_->GetDepsDir();
      LOG4CXX_WARN(
          loggerSystemController,
          "Temp path is not set in the config; using default system temp path: "
              << temp_path);
    } else {
      LOG4CXX_INFO(loggerSystemController, "Temp path: " << temp_path);
      // create the temp directory if it does not exist
      if (!fs::exists(temp_path) && !utils::CreateDirectory(temp_path)) {
        LOG4CXX_ERROR(loggerSystemController,
                      "Failed to create temp directory, aborting...");
        return false;
      }
      unpacker_->SetDepsDir(temp_path);
    }
  }

  std::unordered_map<std::string, std::string> eps_dependencies_dest;
  // Per-EP collection of scenario configs, used by EPDependenciesManager to
  // evaluate per-file `Condition` clauses in the deps JSON (e.g. NV-only DLLs
  // gated on `"device_ep": "NvTensorRtRtx"`).
  std::unordered_map<std::string, std::vector<nlohmann::json>>
      eps_dependencies_configs;
  bool has_llm_scenario = false;
  bool has_image_scenario = false;
  bool has_img2txt_scenario = false;
  for (const auto& scenario : config_->GetScenarios()) {
    const auto& scenario_name = scenario.GetName();
    has_llm_scenario =
        has_llm_scenario || cil::BenchmarkRunner::IsLLMScenario(scenario_name);
    has_image_scenario = has_image_scenario ||
                         cil::BenchmarkRunner::IsImageScenario(scenario_name);
    has_img2txt_scenario =
        has_img2txt_scenario ||
        cil::BenchmarkRunner::IsImg2TxtScenario(scenario_name);

    if (!cil::BenchmarkRunner::IsLLMScenario(scenario_name) &&
        !cil::BenchmarkRunner::IsImageScenario(scenario_name) &&
        !cil::BenchmarkRunner::IsImg2TxtScenario(scenario_name)) {
      LOG4CXX_ERROR(loggerSystemController,
                    "Scenario name \""
                        << scenario_name
                        << "\" is not supported, aborting...\nUse "
                           "-h or --help for more information.");
      return false;
    }

    for (const auto& model : scenario.GetModels()) {
      const auto& base_name = model.GetModelBaseName();
      if (!base_name.empty() &&
          !cil::BenchmarkRunner::IsSupportedModel(base_name)) {
        LOG4CXX_ERROR(loggerSystemController,
                      "Model \"" << base_name << "\" is not supported.");
        return false;
      }
    }

    for (const auto& ep : scenario.GetExecutionProviders()) {
      const auto& ep_name = ep.GetName();

      auto is_supported_ep = cil::BenchmarkRunner::IsEpSupportedOnThisPlatform(
          "", ep.GetFullName());

      if (!is_supported_ep) {
        LOG4CXX_INFO(loggerSystemController,
                     "Invalid execution provider \""
                         << ep_name
                         << "\" found in configuration, aborting...");
        return false;
      }

      auto is_valid_ep = cil::IsValidEP(ep_name);
      auto empty_library_path = ep.GetLibraryPath().empty();

      // We use internal dependencies from JSON if it's a known IHV and
      // the library path was not provided.

      if (empty_library_path && is_valid_ep) {
        const auto ep_dest =
            cil::GetExecutionProviderParentLocation(ep, unpacker_->GetDepsDir())
                .string();
        eps_dependencies_dest.try_emplace(ep.GetName(), ep_dest);
        eps_dependencies_configs[ep.GetName()].push_back(ep.GetConfig());
      }
    }
  }

  if (!unpacker_->UnpackAsset(kOutputResultsSchema,
                              output_results_schema_path_)) {
    LOG4CXX_ERROR(loggerSystemController,
                  "Failed to unpack output results schema, aborting...");
    return false;
  }

  if (!unpacker_->UnpackAsset(kDataVerificationFileSchema,
                              data_verification_file_schema_path_)) {
    LOG4CXX_ERROR(
        loggerSystemController,
        "Failed to unpack data verification file schema, aborting...");
    return false;
  }

  if (has_llm_scenario &&
      !unpacker_->UnpackAsset(kLLMInputFileSchema, input_file_schema_path_)) {
    LOG4CXX_ERROR(loggerSystemController,
                  "Failed to unpack LLM input file schema, aborting...");
    return false;
  }

  if (has_image_scenario &&
      !unpacker_->UnpackAsset(kImageInputFileSchema,
                              image_input_file_schema_path_)) {
    LOG4CXX_ERROR(loggerSystemController,
                  "Failed to unpack image input file schema, aborting...");
    return false;
  }

  if (has_img2txt_scenario &&
      !unpacker_->UnpackAsset(kImg2TxtInputFileSchema,
                              img2txt_input_file_schema_path_)) {
    LOG4CXX_ERROR(loggerSystemController,
                  "Failed to unpack img2txt input file schema, aborting...");
    return false;
  }

  auto ep_dependencies_config_path =
      config_->GetSystemConfig().GetEPDependenciesConfigPath();
  if (ep_dependencies_config_path.empty() &&
      !unpacker_->UnpackAsset(kEPDependenciesConfig,
                              ep_dependencies_config_path)) {
    LOG4CXX_ERROR(loggerSystemController,
                  "Failed to unpack EP dependencies config, aborting... "
                      << ep_dependencies_config_path);
    return false;
  }

  std::string ep_dependencies_config_schema_path;
  if (!unpacker_->UnpackAsset(kEPDependenciesConfigSchema,
                              ep_dependencies_config_schema_path)) {
    LOG4CXX_ERROR(
        loggerSystemController,
        "Failed to unpack EP dependencies config schema, aborting...");
    return false;
  }

  ep_dependencies_manager_ = std::make_unique<cil::EPDependenciesManager>(
      eps_dependencies_dest, ep_dependencies_config_path,
      ep_dependencies_config_schema_path, unpacker_->GetDepsDir(),
      eps_dependencies_configs);

  if (!ep_dependencies_manager_->Initialize()) return false;

  std::string deps_dir = unpacker_->GetDepsDir();
  size_t disc_space = utils::GetAvailableDiskSpace(deps_dir);
  if (disc_space == -1) {
    LOG4CXX_ERROR(loggerSystemController,
                  "Can not determine available disc space, aborting...");
    return false;
  }
  return true;
}

void SystemController::LogConfigVerificationStatus() const {
  if (config_->IsConfigVerified()) {
    LOG4CXX_INFO(loggerSystemController, "Configuration tested by MLCommons");
  } else {
    LOG4CXX_WARN(loggerSystemController,
                 "Configuration NOT tested by MLCommons");
  }
}

void SystemController::LogOptimizationsStatus() const {
  for (const auto& scenario : config_->GetScenarios()) {
    LOG4CXX_INFO(loggerSystemController,
                 "Optimizations ("
                     << scenario.GetDisplayName() << "): "
                     << cil::FormatOptimizations(scenario.GetOptimizations()));
  }
}

void SystemController::DisplayResultsStage(
    cil::BenchmarkLogger& results_logger) const {
  results_logger.DisplayAllResults();
  if (!csv_export_path_.empty())
    cil::BenchmarkLogger::ExportResultsToCSV(results_logger.GetResults(),
                                             csv_export_path_);
  results_logger.Clear();
}

const std::vector<cil::ScenarioConfig>& SystemController::GetScenarios() const {
  return config_->GetScenarios();
}

const std::string& SystemController::GetSystemConfigTempPath() const {
  return config_->GetSystemConfig().GetTempPath();
}

const std::string& SystemController::GetSystemDownloadBehavior() const {
  return config_->GetSystemConfig().GetDownloadBehavior();
}

void SystemController::SetSystemDownloadBehavior(
    const std::string& download_behavior) {
  config_->GetSystemConfig().SetDownloadBehavior(download_behavior);
}

void SystemController::SetAllowedPromptsType(const std::string& type) {
  auto& scenarios = config_->GetScenarios();
  for (auto& scenario : scenarios) scenario.SetAllowedInputType(type);
}

bool SystemController::GetSystemCacheLocalFiles() const {
  return config_->GetSystemConfig().GetCacheLocalFiles();
}

void SystemController::SetSystemCacheLocalFiles(bool cache_local_files) {
  config_->GetSystemConfig().SetCacheLocalFiles(cache_local_files);
}

void SystemController::SetCSVExportPath(const std::string& csv_path) {
  csv_export_path_ = csv_path;
}

void SystemController::SetEPParams(const std::vector<EPParam>& ep_params) {
  ep_params_ = ep_params;
}

void SystemController::SetSystemPythonPath(const std::string& python_path) {
  config_->GetSystemConfig().SetPythonPath(python_path);
}

bool SystemController::SetEPParam(const std::string& ep_name,
                                  const std::string& key,
                                  const std::string& value) {
  auto parsed = nlohmann::json::parse(value, nullptr, false);
  if (parsed.is_discarded()) parsed = value;
  if (parsed.is_structured()) {
    throw std::invalid_argument("arrays and objects are not supported");
  }

  nlohmann::json raw_config;
  std::ifstream(json_config_path_) >> raw_config;
  for (auto& scenario : raw_config.at("Scenarios")) {
    for (auto& ep : scenario.at("ExecutionProviders")) {
      if (ep_name.empty() || ep.value("Name", "") == ep_name)
        ep["Config"][key] = parsed;
    }
  }
  if (const auto error =
          cil::ValidateJSONSchema(config_schema_path_, raw_config);
      !error.empty()) {
    throw std::invalid_argument(error);
  }

  bool matched = false;
  for (auto& scenario : config_->GetScenarios()) {
    const auto& eps = scenario.GetExecutionProviders();
    for (int i = 0; i < static_cast<int>(eps.size()); ++i) {
      if (!ep_name.empty() && eps[i].GetName() != ep_name) continue;
      auto ep_config = eps[i].GetConfig();
      ep_config[key] = parsed;
      scenario.SetExecutionProviderConfig(i, ep_config);
      matched = true;
    }
  }
  if (matched) config_->SetConfigVerified(false);
  return matched;
}

bool SystemController::Run(const Logger& logger, bool enumerate_devices,
                           std::optional<int> device_id) const {
  // Custom progress handler for console output using percentages when
  // applicable
  auto progress_handler =
      std::make_unique<cil::ProgressTrackerHandler>(interrupt_);

  const auto& download_behaviour_option_value = GetSystemDownloadBehavior();

#ifdef _WIN32
  if (wpr_enabled_) {
    logger(LogLevel::kInfo, "WPR recording enabled using the 'diskio' profile.");
  }
#endif 

  cil::BenchmarkRunner::Params params;
  params.logger = loggerSystemController;
  params.progress_handler = progress_handler.get();
  params.config = config_.get();
  params.unpacker = unpacker_.get();
  params.ep_dependencies_manager = ep_dependencies_manager_.get();
  params.output_dir = output_dir_;
  params.data_dir = data_dir_;
  params.device_id = device_id;
  params.enumerate_only = enumerate_devices;
  params.output_results_schema_path = output_results_schema_path_;
  params.data_verification_file_schema_path =
      data_verification_file_schema_path_;
  params.input_file_schema_path = input_file_schema_path_;
  params.image_input_file_schema_path = image_input_file_schema_path_;
  params.img2txt_input_file_schema_path = img2txt_input_file_schema_path_;
  params.skip_failed_prompts = skip_failed_prompts_;
#ifdef _WIN32
  params.wpr_enabled = wpr_enabled_;
#endif

  try {
    auto benchmark_runner = std::make_unique<cil::BenchmarkRunner>(params);

    const auto& scenarios = GetScenarios();

    std::chrono::steady_clock::time_point benchmark_start;

    benchmark_runner->AddCustomStage(
        "DisplayResult",
        [this, &benchmark_runner](const cil::ScenarioConfig&,
                                  struct cil::ScenarioData&,
                                  const cil::StageBase::ReportProgressCb&) {
          DisplayResultsStage(benchmark_runner->GetResultsLogger());
          return true;
        });

    using enum LogLevel;

    auto scenario_display = [&scenarios](int i) {
      const auto& sc = scenarios[i];
      if (const auto& models = sc.GetModels(); !models.empty()) {
        return "scenario " + sc.GetDisplayName() + ", model " +
               models[0].GetDisplayName();
      }
      return "scenario " + sc.GetDisplayName();
    };

    auto on_enter_stage_callback = [&logger, &scenario_display,
                                    &download_behaviour_option_value, device_id,
                                    &enumerate_devices, &benchmark_start](
                                       const std::string_view& stage_name,
                                       int i) {
      if (stage_name == "Download") {
        if (enumerate_devices) {
          logger(kInfo, "");
        } else {
          logger(kInfo, "Starting to run " + scenario_display(i));
        }

        return true;
      }

      if (stage_name == "Preparation") {
        if (enumerate_devices) return true;
        if (download_behaviour_option_value == "deps_only") {
          logger(kInfo, "Downloaded dependencies successfully.");
          return enumerate_devices;
        }

        logger(kInfo, "Preparing for inferences execution...");

      } else if (stage_name == "DataVerification") {
        if (enumerate_devices) return false;
        logger(kInfo, "\nVerifying files...");
      } else if (stage_name == "Benchmark") {
        logger(kInfo, "");  // New line
        if (device_id.has_value()) {
          if (device_id.value() == -1) {
            logger(kInfo, "Running on all available devices");
          } else {
            logger(kInfo,
                   "Running on device " + std::to_string(device_id.value()));
          }
        }
        // Start the timer
        benchmark_start = std::chrono::steady_clock::now();
      } else if (stage_name == "DisplayResult") {
        // Stop the timer and calculate the duration
        auto benchmark_end = std::chrono::steady_clock::now();
        std::chrono::duration<double> duration =
            benchmark_end - benchmark_start;

        logger(kInfo, "\n\nFinished running " + scenario_display(i) + " in " +
                          std::to_string(duration.count()) + " seconds");
      }
      return true;
    };

    benchmark_runner->SetOnEnterStageCallback(on_enter_stage_callback);

    auto on_failed_stage_callback =
        [&logger](const std::string_view& stage_name, int) {
          if (stage_name == "Download") {
            logger(kError, "Failed to download necessary files, skipping...\n");
          } else if (stage_name == "Preparation") {
            logger(kError, "Inferences preparation failed, skipping...\n");
          } else if (stage_name == "DataVerification") {
            logger(kWarning, "Data verification failed, skipping...\n");

            // We continue the scenario even if files are not fully verified
            return true;
          } else if (stage_name == "Benchmark") {
            logger(kError, "Failed to run benchmarks, skipping...\n");
          }
          return false;
        };

    benchmark_runner->SetOnFailedStageCallback(on_failed_stage_callback);

#ifdef _WIN32    
    // Start total execution timer
    auto total_execution_start = std::chrono::steady_clock::now();
#endif

    const bool ok = benchmark_runner->Run();

#ifdef _WIN32
    // Stop total execution timer and calculate duration
    auto total_execution_end = std::chrono::steady_clock::now();
    std::chrono::duration<double> total_duration =
        total_execution_end - total_execution_start;

    std::cout << "\nTotal Execution Time: " << std::fixed
              << std::setprecision(3) << total_duration.count() << " seconds";
#endif

    if (!ok) {
      // Surface a stage-specific reason (e.g. disk-space shortfall) at the
      // console so the user doesn't have to open the log file.
      if (auto msg = benchmark_runner->GetLastErrorMessage(); !msg.empty())
        logger(LogLevel::kError, msg);
    }
    return ok;
  } catch (const std::exception& e) {
    std::string error_message = "Exception while running the benchmark: ";
    error_message += e.what();
    logger(LogLevel::kError, error_message);
    return false;
  }
}

void SystemController::InterruptHandler(int sig) {
  if (sig == SIGINT) {
    interrupt_ = true;
    std::signal(SIGINT, &SystemController::InterruptHandler);
  }
}

}  // namespace cli
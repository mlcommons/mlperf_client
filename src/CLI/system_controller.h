#ifndef SYSTEM_CONTROLLER_H_
#define SYSTEM_CONTROLLER_H_

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace cil {
class ExecutionConfig;
class Unpacker;
class EPDependenciesManager;
class ScenarioConfig;
class BenchmarkLogger;

}  // namespace cil

namespace cli {

/**
 * @class SystemController
 *
 * @brief This class is responsible for controlling and managing different
 * stages of the system, such as configuration, preparation, download, data
 * verification, benchmarking, and displaying results.
 */
class SystemController {
 public:
  using EPParam = std::tuple<std::string, std::string, std::string>;

  /**
   * @brief Constructor for SystemController class.
   * @param json_config_path Path to the JSON configuration file.
   * @param unpacker Unpacker object to unpack the necessary files.
   * @param output_dir The output dir to store results.json (default path is
   * used when empty).
   * @param data_dir Directory where all downloaded files will be stored
   * (default path is used when empty).
   */
  SystemController(const std::string& json_config_path,
                   std::shared_ptr<cil::Unpacker> unpacker,
                   const std::string& output_dir, const std::string& data_dir,
                   const bool skip_failed_prompts
#ifdef _WIN32
                   , const bool wpr_enabled
#endif
  );
  ~SystemController();
  /**
   * @brief Loads and verifies the tool configuration.
   *
   * This method is responsible for loading the application's configuration from
   * a specified source and verifying its correctness.
   *
   * @param temp_dir_overriden Whether the temporary directory was overridden.
   * @return True if the configuration is loaded and verified successfully,
   * false otherwise.
   */
  bool Config(bool temp_dir_overriden);
  /**
   * @brief Logs whether the current configuration is tested by MLCommons.
   */
  void LogConfigVerificationStatus() const;
  /**
   * @brief Logs the optimizations each scenario declares ("none" if absent).
   */
  void LogOptimizationsStatus() const;
  /**
   * @brief Custom stage which displays the results of all the benchmarked
   * scenarios.
   *
   * This method is responsible for displaying the benchmarking for all the
   * scenarios.
   */
  void DisplayResultsStage(cil::BenchmarkLogger& results_logger) const;
  /**
   * @brief Retrieves the list of configuration scenarios.
   *
   * This method returns a constant reference to a vector containing the
   * configuration scenarios used in the application. These scenarios are
   * defined in the cil::ScenarioConfig structure.
   *
   *  @return A constant reference to a vector of cil::ScenarioConfig containing
   * the configuration scenarios.
   */
  const std::vector<cil::ScenarioConfig>& GetScenarios() const;
  /**
   * @brief Retrieves the temporary path used by the application.
   * This method returns the path to a temporary directory used by
   * the application for various purposes. The temporary path is used for tasks
   * such as unpacking required files, storing temporary data, and managing
   * DLLs.
   *
   * @return A string containing the temporary path used by the application.
   */
  const std::string& GetSystemConfigTempPath() const;

  /*
   * @brief Retrieves the current download behavior configuration.
   *
   * This method fetches the system-defined configuration for download behavior.
   *
   * @return A constant reference to a string containing the download behavior
   * configuration.
   */
  const std::string& GetSystemDownloadBehavior() const;

  /*
   * @brief Sets the download behavior configuration.
   *
   * This method sets the download behavior configuration to the provided value.
   *
   * @param download_behavior The download behavior configuration value.
   *
   */
  void SetSystemDownloadBehavior(const std::string& download_behavior);

  /*
   * @brief Sets the allowed prompts type for the benchmark.
   *
   * This method specifies which type of prompts should be included when running
   * the benchmark. The type can be "base", "extended", or "both".
   *
   * @param type The allowed prompts type.
   */
  void SetAllowedPromptsType(const std::string& type);

  /*
   * @brief Retrieves the value for CacheLocalFiles parameter from the config
   *
   * If it is set to false local files specified in the config will not be
   * copied and cached
   *
   * @return A boolean value containing the value of CacheLocalFiles config
   */
  bool GetSystemCacheLocalFiles() const;

  /*
   * @brief Sets the value for CacheLocalFiles parameter from the command line
   * if provided, otherwise the value from the system config is used or true.
   *
   * @param cache_local_files The value of CacheLocalFiles parameter from the
   * command line if provided, otherwise the value from the system config is
   * used or false.
   *
   */
  void SetSystemCacheLocalFiles(bool cache_local_files);

  /*
   * @brief Sets the CSV export file path for benchmark results.
   *
   * @param csv_path The path to the CSV file where results should be exported.
   *
   */
  void SetCSVExportPath(const std::string& csv_path);

  /*
   * @brief Sets the EP parameter overrides applied by Config().
   *
   * Must be called before Config() so the overrides are in place before EP
   * dependency resolution.
   *
   * @param ep_params The [EPName.]key=value overrides from --ep-param.
   */
  void SetEPParams(const std::vector<EPParam>& ep_params);

  /*
   * @brief Sets the PythonPath parameter in the system config.
   *
   * Overrides the value from the config file. Used by the --python-path
   * command line option: an interpreter directory path, or "system" to rely
   * on the python already installed on PATH.
   *
   * @param python_path The interpreter directory path or "system".
   */
  void SetSystemPythonPath(const std::string& python_path);

  /*
   * @brief Adds or overrides a parameter in the execution provider configs.
   *
   * Used by the --ep-param command line option. The value is parsed as JSON
   * when possible, otherwise it is stored as a string. Overriding EP
   * parameters marks the configuration as not tested by MLCommons.
   *
   * @param ep_name The EP name to target, or empty to target every EP.
   * @param key The EP config parameter name.
   * @param value The parameter value.
   * @return false if no EP in the config matches ep_name.
   * @throws std::invalid_argument if the value is unsupported for the target.
   */
  bool SetEPParam(const std::string& ep_name, const std::string& key,
                  const std::string& value);

  enum class LogLevel { kInfo, kWarning, kError };
  using Logger = std::function<void(LogLevel, std::string)>;

  /*
   * @brief Runs the benchmark stages.
   *
   * This method is responsible for running the benchmark stages, including
   * download, preparation, data verification, benchmarking, and
   * displaying results.
   *
   * @param download_behaviour_option_value The download behaviour option value.
   * @param cache_local_files The value of CacheLocalFiles parameter from the
   * command line if provided, otherwise the value from the system config is
   * used or false.
   * @param logger The logger function to log messages for main application.
   * The controller will separately log messages for each stage using log4cxx
   * library. This could be used to log messages to console for the user using
   * standard output.
   *
   * @return True if the benchmark stages are successful, false otherwise.
   */
  bool Run(const Logger& logger, bool enumerate_devices = false,
           std::optional<int> device_id = std::nullopt) const;

 private:
  static void InterruptHandler(int sig);

  static std::atomic<bool> interrupt_;

  const std::string json_config_path_;
  std::unique_ptr<cil::ExecutionConfig> config_;
  std::shared_ptr<cil::Unpacker> unpacker_;
  std::unique_ptr<cil::EPDependenciesManager> ep_dependencies_manager_;

  std::string config_schema_path_;
  std::string output_results_schema_path_;
  std::string data_verification_file_schema_path_;
  std::string input_file_schema_path_;
  std::string image_input_file_schema_path_;
  std::string img2txt_input_file_schema_path_;

  const std::string output_dir_;
  const std::string data_dir_;
  const bool skip_failed_prompts_;
  std::string csv_export_path_;
  std::vector<EPParam> ep_params_;
#ifdef _WIN32
  const bool wpr_enabled_;
#endif
};

}  // namespace cli

#endif  // !SYSTEM_CONTROLLER_H_

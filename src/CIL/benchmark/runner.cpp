#include "runner.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#ifdef _WIN32
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>
#include <nlohmann/json.hpp>
#include "wpr_recorder.h"
#endif

#include "benchmark_stage.h"
#include "data_verification_stage.h"
#include "download_stage.h"
#include "execution_provider.h"
#include "preparation_stage.h"
#include "utils.h"

using namespace log4cxx;
namespace fs = std::filesystem;

namespace cil {

namespace {

using SupportedModel = BenchmarkRunner::SupportedModel;
using ModelInfo = BenchmarkRunner::ModelInfo;

/// Accepted scenario aliases and the ModelBaseName each one resolves to.
const std::unordered_map<std::string, std::string>
    kScenarioNameAliasToModelBaseName = {
        {"llama3", "llama_3_1_8b_instruct"},
        {"phi4mini", "phi_4_mini_instruct"},
        {"qwen3", "qwen_3_8b"},
};

/// Supported models known to this build of the harness, keyed by the typed
/// SupportedModel handle so duplicates are impossible at the type level.
const std::map<SupportedModel, ModelInfo> kSupportedModelsInfo = {
    {SupportedModel::llama_3_1_8b_instruct,
     {"llama_3_1_8b_instruct", "Llama 3.1 8B Instruct", ModelInfo::Type::kLLM,
      ModelInfo::Category::kExtended}},
    {SupportedModel::phi_4_mini_instruct,
     {"phi_4_mini_instruct", "Phi 4 Mini Instruct", ModelInfo::Type::kLLM,
      ModelInfo::Category::kBase}},
    {SupportedModel::qwen_3_8b,
     {"qwen_3_8b", "Qwen 3 8B", ModelInfo::Type::kLLM,
      ModelInfo::Category::kBase}},
    {SupportedModel::flux_2_klein_4b,
     {"flux_2_klein_4b", "Flux 2 Klein 4B", ModelInfo::Type::kImage,
      ModelInfo::Category::kBase}},
    {SupportedModel::gemma_4_e4b_it,
     {"gemma_4_e4b_it", "Gemma 4 E4B IT", ModelInfo::Type::kVLM,
      ModelInfo::Category::kExperimental}},
    {SupportedModel::qwen_3_8_27b,
     {"qwen_3_8_27b", "Qwen 3.8 27B", ModelInfo::Type::kVLM,
      ModelInfo::Category::kExperimental}},
    {SupportedModel::qwen_3_6_35b_a3b,
     {"qwen_3_6_35b_a3b", "Qwen 3.6 35B A3B", ModelInfo::Type::kVLM,
      ModelInfo::Category::kExperimental}},
};

/// Accepted image scenario aliases and the ModelBaseName each one resolves to.
const std::unordered_map<std::string, std::string>
    kImageScenarioNameAliasToModelBaseName = {
        {"flux2klein", "flux_2_klein_4b"},
};

/// Accepted img2txt scenario aliases and the ModelBaseName each one resolves
/// to.
const std::unordered_map<std::string, std::string>
    kImg2TxtScenarioNameAliasToModelBaseName = {
        {"gemma4-e4b", "gemma_4_e4b_it"},
        {"qwen3.8-27b", "qwen_3_8_27b"},
        {"qwen3.6-35b-a3b", "qwen_3_6_35b_a3b"},
};

const std::unordered_set<std::string>& GetImageScenarioNames() {
  static const std::unordered_set<std::string> names = [] {
    std::unordered_set<std::string> s = {"txt2img"};
    for (const auto& [alias, _] : kImageScenarioNameAliasToModelBaseName) {
      s.emplace(alias);
    }
    return s;
  }();
  return names;
}

const std::unordered_set<std::string>& GetLLMScenarioNames() {
  static const std::unordered_set<std::string> names = [] {
    std::unordered_set<std::string> s = {"txt2txt"};
    for (const auto& [alias, _] : kScenarioNameAliasToModelBaseName) {
      s.emplace(alias);
    }
    return s;
  }();
  return names;
}

const std::unordered_set<std::string>& GetImg2TxtScenarioNames() {
  static const std::unordered_set<std::string> names = [] {
    std::unordered_set<std::string> s = {"img2txt"};
    for (const auto& [alias, _] : kImg2TxtScenarioNameAliasToModelBaseName) {
      s.emplace(alias);
    }
    return s;
  }();
  return names;
}

std::optional<ModelInfo> FindSupportedModel(const std::string_view& base_name) {
  for (const auto& [_, info] : kSupportedModelsInfo) {
    if (info.base_name == base_name) return info;
  }
  return std::nullopt;
}

}  // namespace

BenchmarkRunner::BenchmarkRunner(Params& params)
    : progress_handler_(params.progress_handler),
      config_(params.config),
      unpacker_(params.unpacker),
      ep_dependencies_manager_(params.ep_dependencies_manager),
      results_logger_(std::make_unique<BenchmarkLogger>(params.output_dir)),
      logger_(params.logger),
      enumerate_only_(params.enumerate_only),
      collect_file_sizes_only_(params.collect_file_sizes_only)
#ifdef _WIN32
      ,
      wpr_enabled_(params.wpr_enabled)
#endif
{
  if (!logger_) {
    throw std::invalid_argument("Logger is not provided.");
  }

  if (!config_) {
    throw std::invalid_argument("ExecutionConfig is not provided.");
  }

  if (!unpacker_) {
    throw std::invalid_argument("Unpacker is not provided.");
  }

  if (!ep_dependencies_manager_) {
    throw std::invalid_argument("EPDependenciesManager is not provided.");
  }

  if (params.collect_file_sizes_only) {
    // Combined with enumeration, size only the EP dependencies that the
    // enumeration download actually fetches (not the full model assets).
    config_->GetSystemConfig().SetDownloadBehavior(
        params.enumerate_only ? "collect_file_sizes_deps_only"
                              : "collect_file_sizes_only");
  } else if (params.enumerate_only) {
    const auto& download_behavior =
        config_->GetSystemConfig().GetDownloadBehavior();
    config_->GetSystemConfig().SetDownloadBehavior(
        download_behavior == "skip_all" || download_behavior == "skip_ep"
            ? "skip_ep_enumeration"
            : "deps_only_enumeration");
  }

  auto download_stage = std::make_shared<DownloadStage>(
      logger_, *config_, *unpacker_, *ep_dependencies_manager_,
      params.data_dir);
  stages_[download_stage->GetName()] = download_stage;
  stage_order_.emplace_back("Download");

  auto preparation_stage = std::make_shared<PreparationStage>(
      logger_, *config_, *unpacker_, *ep_dependencies_manager_,
      params.enumerate_only, params.device_id);
  stages_[preparation_stage->GetName()] = preparation_stage;
  stage_order_.emplace_back("Preparation");

  if (!params.enumerate_only) {
    auto data_verification_stage = std::make_shared<DataVerificationStage>(
        logger_, *config_, *unpacker_, *ep_dependencies_manager_,
        params.data_verification_file_schema_path);
    stages_[data_verification_stage->GetName()] = data_verification_stage;
    stage_order_.emplace_back("DataVerification");

    auto benchmark_stage = std::make_shared<BenchmargStage>(
        logger_, *config_, *unpacker_, *ep_dependencies_manager_,
        *results_logger_, params.output_results_schema_path,
        params.input_file_schema_path, params.image_input_file_schema_path,
        params.img2txt_input_file_schema_path, params.skip_failed_prompts);
    stages_[benchmark_stage->GetName()] = benchmark_stage;
    stage_order_.emplace_back("Benchmark");
  }

  on_enter_stage_ = [](const std::string_view&, int) { return true; };
  on_failed_stage_ = [](const std::string_view&, int) { return false; };
}

void BenchmarkRunner::ClearCache(const std::string& deps_dir) {
  DownloadStage::ClearCache(deps_dir);
}

std::vector<BenchmarkRunner::PreparedEPList> BenchmarkRunner::GetPreparedEPs()
    const {
  return prepared_eps_;
}

const std::map<std::string, uint64_t>& BenchmarkRunner::GetFileSizes() const {
  return file_sizes_;
}

const std::map<std::string, FileInfo>& BenchmarkRunner::GetFileInfos() const {
  return file_infos_;
}

std::string BenchmarkRunner::GetLastErrorMessage() const {
  for (const auto& name : stage_order_) {
    auto it = stages_.find(name);
    if (it == stages_.end()) continue;
    const auto& msg = it->second->GetErrorMessage();
    if (!msg.empty()) return msg;
  }
  return {};
}

const std::map<BenchmarkRunner::SupportedModel, BenchmarkRunner::ModelInfo>&
BenchmarkRunner::GetSupportedModelsInfo() {
  return kSupportedModelsInfo;
}

std::optional<BenchmarkRunner::SupportedModel>
BenchmarkRunner::ParseSupportedModel(const std::string_view& model_base_name) {
  for (const auto& [model, info] : kSupportedModelsInfo) {
    if (info.base_name == model_base_name) return model;
  }
  return std::nullopt;
}

BenchmarkRunner::ModelInfo::Category BenchmarkRunner::ClassifyModelBaseName(
    const std::string& model_base_name) {
  if (auto m = FindSupportedModel(model_base_name)) return m->category;
  return ModelInfo::Category::kCustom;
}

bool BenchmarkRunner::IsSupportedModel(const std::string& model_base_name) {
  return !model_base_name.empty() &&
         ClassifyModelBaseName(model_base_name) != ModelInfo::Category::kCustom;
}

std::string BenchmarkRunner::ModelBaseNameToPrettyName(
    const std::string& model_base_name) {
  if (auto m = FindSupportedModel(model_base_name)) return m->pretty_name;
  return utils::StringToTitleCase(model_base_name);
}

std::string BenchmarkRunner::GetModelFullName(const std::string& name) {
  if (auto aliased = LookupScenarioNameAlias(name); !aliased.empty())
    return ModelBaseNameToPrettyName(aliased);
  return ModelBaseNameToPrettyName(name);
}

bool BenchmarkRunner::IsLLMScenario(const std::string& name) {
  return GetLLMScenarioNames().contains(utils::StringToLowerCase(name));
}

bool BenchmarkRunner::IsImageScenario(const std::string& name) {
  return GetImageScenarioNames().contains(utils::StringToLowerCase(name));
}

bool BenchmarkRunner::IsImg2TxtScenario(const std::string& name) {
  return GetImg2TxtScenarioNames().contains(utils::StringToLowerCase(name));
}

std::string BenchmarkRunner::LookupScenarioNameAlias(
    const std::string& scenario_name) {
  const std::string lower = utils::StringToLowerCase(scenario_name);
  if (const auto it = kScenarioNameAliasToModelBaseName.find(lower);
      it != kScenarioNameAliasToModelBaseName.end())
    return it->second;
  if (const auto it = kImageScenarioNameAliasToModelBaseName.find(lower);
      it != kImageScenarioNameAliasToModelBaseName.end())
    return it->second;
  if (const auto it = kImg2TxtScenarioNameAliasToModelBaseName.find(lower);
      it != kImg2TxtScenarioNameAliasToModelBaseName.end())
    return it->second;
  return std::string{};
}

std::vector<std::string> BenchmarkRunner::GetScenarioNames() {
  return {"txt2txt", "txt2img", "img2txt"};
}

std::vector<std::string> BenchmarkRunner::GetScenarioNameAliases() {
  std::vector<std::string> result;
  result.reserve(kScenarioNameAliasToModelBaseName.size() +
                 kImageScenarioNameAliasToModelBaseName.size() +
                 kImg2TxtScenarioNameAliasToModelBaseName.size());
  for (const auto& [alias, _] : kScenarioNameAliasToModelBaseName) {
    result.emplace_back(alias);
  }
  for (const auto& [alias, _] : kImageScenarioNameAliasToModelBaseName) {
    result.emplace_back(alias);
  }
  for (const auto& [alias, _] : kImg2TxtScenarioNameAliasToModelBaseName) {
    result.emplace_back(alias);
  }
  std::sort(result.begin(), result.end());
  return result;
}

bool BenchmarkRunner::IsEpSupportedOnThisPlatform(
    const std::string_view& scenario_name, const std::string_view& ep_name) {
  if (const std::string name_str(scenario_name);
      !scenario_name.empty() && !IsLLMScenario(name_str) &&
      !IsImageScenario(name_str) && !IsImg2TxtScenario(name_str))
    return false;

  // Split a qualified name ("llama-cpp-CUDA"); names NameToEP already knows
  // (e.g. "OrtGenAI-RyzenAI") are taken whole. The backend is matched
  // case-insensitively, so "llama-cpp-cuda" works too.
  std::string base(ep_name);
  std::string backend;
  if (NameToEP(base) == EP::kUnknown)
    if (const auto pos = base.rfind('-'); pos != std::string::npos) {
      backend = utils::StringToLowerCase(base.substr(pos + 1));
      base.resize(pos);
    }

  const std::string base_lower = utils::StringToLowerCase(base);

  // Match base through NameToEP so its known spellings resolve in one place,
  // then fall back to a case-insensitive compare of the plain and
  // "IHV "-prefixed name (covers spellings NameToEP doesn't enumerate).
  auto is_supported_ihv = [&](const std::string& name) {
    const std::string name_lower = utils::StringToLowerCase(name);
    return NameToEP(base) == NameToEP(name) || base_lower == name_lower ||
           base_lower == "ihv " + name_lower;
  };

#if WITH_IHV_NATIVE_OPENVINO
  if (is_supported_ihv("NativeOpenVINO")) return true;
#endif
#if WITH_IHV_NATIVE_QNN
  if (is_supported_ihv("NativeQNN")) return true;
#endif
#if WITH_IHV_ORT_GENAI_RYZENAI
  if (is_supported_ihv("OrtGenAI-RyzenAI"))
    return utils::SupportsVendorID(utils::VendorID::kAMD);
#endif
#if WITH_IHV_ORT_GENAI_AMDGPU
  if (is_supported_ihv("OrtGenAI-AMDGPU"))
    return utils::SupportsVendorID(utils::VendorID::kAMD);
#endif
#if WITH_IHV_WIN_ML
  if (is_supported_ihv("WindowsML")) return true;
#endif
#if WITH_IHV_GGML_METAL || WITH_IHV_GGML_VULKAN || WITH_IHV_GGML_CUDA || \
    WITH_IHV_GGML_ROCM
  if (is_supported_ihv("llama-cpp")) {
#if WITH_IHV_GGML_METAL
    if (backend == "metal") return true;
#endif
#if WITH_IHV_GGML_VULKAN
    if (backend == "vulkan") return true;
#endif
#if WITH_IHV_GGML_CUDA
    if (backend == "cuda")
      return utils::SupportsVendorID(utils::VendorID::kNVIDIA);
#endif
#if WITH_IHV_GGML_ROCM
    if (backend == "rocm")
      return utils::SupportsVendorID(utils::VendorID::kAMD);
#endif
    return backend.empty();
  }
#endif
#if WITH_IHV_MLX
  if (is_supported_ihv("MLX")) return true;
#endif
#if WITH_IHV_DIFFUSERS
  if (is_supported_ihv("Diffusers")) {
#if WITH_IHV_DIFFUSERS_NVIDIA
    if (backend == "cuda")
      return utils::SupportsVendorID(utils::VendorID::kNVIDIA);
#endif
#if WITH_IHV_DIFFUSERS_AMD
    if (backend == "ryzenai")
      return utils::SupportsVendorID(utils::VendorID::kAMD);
#endif
#if WITH_IHV_DIFFUSERS_APPLE
    if (backend == "mps") return true;
#endif
    return backend.empty();
  }
#endif

  return false;
}

bool BenchmarkRunner::ReportProgress(ProgressTracker& progress_tracker,
                                     TaskScheduler& task_scheduler) {
  if (progress_handler_)
    progress_handler_->StartTracking(progress_tracker);
  else
    progress_tracker.StartTracking();

  task_scheduler.ExecuteTasksAsync();

  // Treat update_interval as the UI refresh upper bound, not a hard sleep:
  // wait on the scheduler's completion CV so the loop exits immediately when
  // all tasks finish and still ticks at update_interval for active downloads.
  const auto wait_ms =
      static_cast<unsigned int>(progress_tracker.GetUpdateInterval().count());

  if (progress_handler_) {
    auto& interrupt = progress_handler_->GetInterrupt();

    while (!progress_tracker.Finished()) {
      progress_handler_->Update(progress_tracker);
      if (progress_tracker.Finished()) break;
      task_scheduler.WaitForCompletionWithTimeout(wait_ms);
      if (interrupt) {
        if (!progress_handler_->RequestInterrupt(progress_tracker)) {
          interrupt = false;
          continue;
        }
        task_scheduler.CancelTasks();
        if (progress_handler_)
          progress_handler_->StopTracking(progress_tracker);
        else
          progress_tracker.StopTracking();
        return false;
      }
    }
  } else {
    while (!progress_tracker.Finished()) {
      task_scheduler.WaitForCompletionWithTimeout(wait_ms);
    }
  }

  task_scheduler.Join();
  if (progress_handler_)
    progress_handler_->StopTracking(progress_tracker);
  else
    progress_tracker.StopTracking();

  return true;
}

BenchmarkLogger& BenchmarkRunner::GetResultsLogger() const {
  return *results_logger_.get();
}

void BenchmarkRunner::SetOnFailedStageCallback(
    const OnFailedStageCb& on_failed_stage) {
  on_failed_stage_ = on_failed_stage;
}

void BenchmarkRunner::SetOnEnterStageCallback(
    const OnEnterStageCb& on_enter_stage) {
  on_enter_stage_ = on_enter_stage;
}

#ifdef _WIN32
void BenchmarkRunner::WriteWPRFailureMarker(const std::string& etl_file,
                                            const std::string& error) const {
  if (etl_file.empty()) return;

  std::filesystem::path json_base(etl_file);
  json_base.replace_extension();
  const std::string json_file = json_base.string() + "_stage_wise.json";

  try {
    std::ofstream out(json_file);                         
    if (!out.is_open()) {
      LOG4CXX_WARN(logger_,
                   "Failed to write WPR failure marker: " << json_file);
      return;
    }
    // Same shape as SaveStageWiseStatsToJSON(), with capture_ok false and no
    // stages, so a reader can distinguish a failed capture from real stats.
    nlohmann::json root;
    root["capture_ok"] = false;
    root["error"] = error;
    root["stages"] = nlohmann::json::object();
    out << root.dump(2);
  } catch (const std::exception& e) {
    LOG4CXX_WARN(logger_, "Failed to write WPR failure marker: " << e.what());
  }
}

BenchmarkRunner::WPRCaptureResult BenchmarkRunner::ProcessWPRResults(
    WPRRecorder& wpr, const std::string& prev_stage_name,
    std::map<std::string, std::pair<uint64_t, uint64_t>>& stage_timestamps,
    uint64_t scenario_wpr_start_us) {
  WPRCaptureResult result;

  if (!prev_stage_name.empty() && stage_timestamps.count(prev_stage_name)) {
    uint64_t stage_end_us =
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count();
    stage_timestamps[prev_stage_name].second = stage_end_us;
  }

  result.etl_file = wpr.GetLastOutputFile();

  try {
    if (!wpr.StopRecording()) {
      // StopRecording() already logged the cause; the summary reports it again
      // at the end of the run, so logging here would print it a third time.
      result.error = "WPR_FAILED: " + wpr.GetLastError();
      WriteWPRFailureMarker(result.etl_file, result.error);
      return result;
    }

    LOG4CXX_INFO(logger_,
                 "Capturing and Extracting Stage-wise Disk I/O...\nThis may "
                 "take few minutes..");
    // Let WPR finish flushing the ETL before xperf reads it.
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));

    std::filesystem::path etl_path(result.etl_file);

    // StopRecording() succeeds even when no ETL was written.
    if (!std::filesystem::exists(etl_path)) {
      result.error = "WPR_FAILED: trace file not created: " + result.etl_file;
      LOG4CXX_ERROR(logger_, result.error);
      WriteWPRFailureMarker(result.etl_file, result.error);
      return result;
    }

    if (!wpr.ConvertETLToCSV(etl_path.string())) {
      result.error =
          "WPR_FAILED: ETL to CSV conversion failed: " + wpr.GetLastError();
      LOG4CXX_ERROR(logger_, result.error);
      WriteWPRFailureMarker(result.etl_file, result.error);
      return result;
    }

    std::filesystem::path csv_path = etl_path;
    csv_path.replace_extension(".csv");

    auto stage_stats = wpr.ExtractStageWiseDiskIOStatsFromCSV(
        csv_path.string(), stage_timestamps, scenario_wpr_start_us,
        GetStageOrder());

    wpr.PrintStageWiseStats(stage_stats, GetStageOrder(), stage_timestamps);

    std::filesystem::path csv_filename_path = csv_path.filename();
    csv_filename_path.replace_extension();
    std::string output_file_base =
        (std::filesystem::path(wpr.GetOutputDirectory()) / csv_filename_path)
            .string();

    if (!wpr.SaveStageWiseStatsToJSON(stage_stats, output_file_base)) {
      result.error = "WPR_FAILED: saving stage-wise statistics failed: " +
                     wpr.GetLastError();
      LOG4CXX_ERROR(logger_, result.error);
      WriteWPRFailureMarker(result.etl_file, result.error);
      return result;
    }

    result.capture_ok = true;
    return result;
  } catch (const std::exception& e) {
    result.error = "WPR_FAILED: " + std::string(e.what());
    LOG4CXX_ERROR(logger_, result.error);
    WriteWPRFailureMarker(result.etl_file, result.error);
    return result;
  } catch (...) {
    result.error = "WPR_FAILED: unknown exception during WPR post-processing";
    LOG4CXX_ERROR(logger_, result.error);
    WriteWPRFailureMarker(result.etl_file, result.error);
    return result;
  }
}

void BenchmarkRunner::PrintWPRSummary() const {
  if (!wpr_enabled_ || wpr_status_.empty()) return;

  size_t failed = 0;
  for (const auto& status : wpr_status_) {
    if (!status.capture_ok) ++failed;
  }

  std::ostringstream oss;
  oss << "\nWPR Disk I/O Capture Summary:\n";
  for (const auto& status : wpr_status_) {
    const std::string label =
        status.ep_name.empty() ? status.scenario_name
                               : status.ep_name + " scenario";
    oss << "  " << label;
    if (status.capture_ok) {
      oss << ": OK";
      if (!status.etl_file.empty()) oss << " (" << status.etl_file << ")";
    } else {
      oss << " - "
          << (status.error.empty() ? "WPR_FAILED: unknown error"
                                   : status.error);
    }
    oss << "\n";
  }

  if (failed == 0) {
    oss << "  All " << wpr_status_.size()
        << " scenario(s) captured successfully.\n";
  } else {
    oss << "  " << failed << " of " << wpr_status_.size()
        << " scenario(s) had WPR capture issues. Benchmark results above are "
           "unaffected.\n";
  }

  LOG4CXX_INFO(logger_, oss.str());
}
#endif  // _WIN32

bool BenchmarkRunner::Run() {
  const auto& scenarios = config_->GetScenarios();

  // EP Config may be overridden after load (CLI EP params, GUI card edits).
  if (const auto error = config_->FindUndeclaredOptimizations();
      !error.empty()) {
    LOG4CXX_ERROR(logger_, error);
    return false;
  }

  auto progress_reporter = [this](ProgressTracker& progress_tracker,
                                  TaskScheduler& task_scheduler) {
    return ReportProgress(progress_tracker, task_scheduler);
  };

  bool was_error = false;
  size_t skipped_scenarios = 0;

#ifdef _WIN32
  wpr_status_.clear();
#endif

  for (int i = 0; i < scenarios.size(); ++i) {
    const auto& scenario = scenarios[i];

    if (!enumerate_only_ && !scenario.GetAllInputs().empty() &&
        scenario.GetInputs().empty()) {
      LOG4CXX_WARN(logger_, "Skipping scenario "
                                << scenario.GetDisplayName()
                                << ": no prompts in the selected group.");
      ++skipped_scenarios;
      continue;
    }

#ifdef _WIN32
    // Shared by the start, stage-timestamp and teardown blocks below.
    std::unique_ptr<cil::WPRRecorder> scenario_wpr;
    std::map<std::string, std::pair<uint64_t, uint64_t>> stage_timestamps;
    uint64_t scenario_wpr_start_us = 0;
    // A failed init/start only disables tracing for this scenario.
    if (wpr_enabled_) {
      const auto& eps = scenario.GetExecutionProviders();
      const std::string scenario_ep_name =
          eps.empty() ? "unknown_ep" : eps[0].GetFullName();

      WPRScenarioStatus status;
      status.scenario_name = scenario.GetDisplayName();
      status.ep_name = scenario_ep_name;

      try {
        scenario_wpr = std::make_unique<cil::WPRRecorder>();
        if (!scenario_wpr->Initialize()) {
          status.error = "WPR_FAILED: initialize failed: " +
                         scenario_wpr->GetLastError();
          LOG4CXX_WARN(logger_, status.error
                                    << " (scenario: "
                                    << scenario.GetDisplayName()
                                    << "). Continuing without I/O tracing.");
          scenario_wpr.reset();
        } else {
          std::string filename = GenerateScenarioFilename(
              scenario.GetDisplayName(), scenario_ep_name);

          // Captured before StartRecording: CSV timestamps are relative to
          // when WPR started internally.
          uint64_t wpr_start_capture_us =
              std::chrono::duration_cast<std::chrono::microseconds>(
                  std::chrono::system_clock::now().time_since_epoch())
                  .count();

          if (!scenario_wpr->StartRecording(
                  cil::WPRRecorder::kProfileDiskIO, filename)) {
            status.error = "WPR_FAILED: start recording failed: " +
                           scenario_wpr->GetLastError();
            LOG4CXX_WARN(logger_, status.error
                                      << " (scenario: "
                                      << scenario.GetDisplayName()
                                      << "). Continuing without I/O tracing.");
            // A timed-out `wpr -start` leaves the child running, so cancel it
            // to keep the session from bleeding into the next scenario.
            if (!scenario_wpr->CancelRecording()) {
              LOG4CXX_WARN(logger_, "Failed to cancel the leftover WPR session: "
                                        << scenario_wpr->GetLastError());
            }
            scenario_wpr.reset();
          } else {
            scenario_wpr_start_us = wpr_start_capture_us;
          }
        }
      } catch (const std::exception& e) {
        status.error = "WPR_FAILED: " + std::string(e.what());
        LOG4CXX_WARN(logger_, status.error
                                  << " (scenario: " << scenario.GetDisplayName()
                                  << "). Continuing without I/O tracing.");
        scenario_wpr.reset();
      } catch (...) {
        status.error = "WPR_FAILED: unknown exception during WPR start";
        LOG4CXX_WARN(logger_, status.error
                                  << " (scenario: " << scenario.GetDisplayName()
                                  << "). Continuing without I/O tracing.");
        scenario_wpr.reset();
      }
      // Pushed now so a scenario that never reaches the teardown block still
      // appears in the summary.
      wpr_status_.push_back(status);
    }
#endif

    ScenarioData scenario_data;
#ifdef _WIN32
    std::string prev_stage_name = "";
#endif

    for (const auto& stage_name : stage_order_) {
#ifdef _WIN32
      // Stage windows (microseconds) used to attribute I/O to each stage.
      if (wpr_enabled_ && scenario_wpr) {
        auto stage_start = std::chrono::system_clock::now();
        uint64_t stage_start_us =
            std::chrono::duration_cast<std::chrono::microseconds>(
                stage_start.time_since_epoch())
                .count();

        if (!prev_stage_name.empty() &&
            stage_timestamps.count(prev_stage_name)) {
          stage_timestamps[prev_stage_name].second = stage_start_us;
        }

        stage_timestamps[stage_name] = {stage_start_us, 0};
        prev_stage_name = std::string(stage_name);
      }
#endif

      if (!on_enter_stage_(stage_name, i)) break;
      if (!stages_[stage_name]->Run(scenario, scenario_data,
                                    progress_reporter) &&
          !on_failed_stage_(stage_name, i)) {
        was_error = true;
        break;
      }
    }

#ifdef _WIN32
    // Failures here only affect the WPR output, never the benchmark result.
    if (wpr_enabled_ && scenario_wpr && scenario_wpr->IsRecording()) {
      const auto capture = ProcessWPRResults(
          *scenario_wpr, prev_stage_name, stage_timestamps,
          scenario_wpr_start_us);
      scenario_wpr.reset();

      if (!wpr_status_.empty()) {
        auto& status = wpr_status_.back();
        status.capture_ok = capture.capture_ok;
        status.etl_file = capture.etl_file;
        status.error = capture.error;
      }
    }
#endif

    if (enumerate_only_) prepared_eps_.push_back(scenario_data.prepared_eps);
    if (collect_file_sizes_only_) {
      for (const auto& [url, info] : scenario_data.file_sizes) {
        file_sizes_[url] = info.size;
        file_infos_[url] = info;
      }
    }
  }

#ifdef _WIN32
  PrintWPRSummary();
#endif

  if (skipped_scenarios > 0 && skipped_scenarios == scenarios.size()) {
    LOG4CXX_ERROR(logger_, "No scenario has prompts in the selected group.");
    return false;
  }

  if (const auto it = stages_.find("Benchmark"); it != stages_.end()) {
    const auto stage = std::dynamic_pointer_cast<BenchmargStage>(it->second);
    if (stage && stage->AnyBenchmarkFailed()) was_error = true;
  }

  return !was_error;
}

int BenchmarkRunner::GetTotalStages() const { return stage_order_.size(); }

int BenchmarkRunner::GetStageIndex(const std::string& stage_name) const {
  auto it = std::find(stage_order_.begin(), stage_order_.end(), stage_name);
  return it == stage_order_.end() ? -1
                                  : std::distance(stage_order_.begin(), it);
}

#ifdef _WIN32
const std::vector<std::string>& BenchmarkRunner::GetStageOrder() const {
  return stage_order_;
}

std::string BenchmarkRunner::GenerateScenarioFilename(
    const std::string& scenario_name, const std::string& ep_name) {
  // Generate filename: <scenario_name>_<ep_name>_<timestamp>.etl
  //
  // Both components come from config, so they are sanitized before being used
  // as a path: a name containing a character that is invalid on Windows would
  // otherwise make `wpr -stop "<path>"` fail and silently lose the capture.
  auto sanitize = [](const std::string& value) {
    std::string out = value;
    for (char& c : out) {
      if (std::string_view("\\/:*?\"<>|").find(c) != std::string_view::npos)
        c = '_';
    }
    return out.empty() ? std::string("unknown") : out;
  };

  auto now = std::chrono::system_clock::now();
  auto time_t = std::chrono::system_clock::to_time_t(now);
  std::stringstream ss;
  ss << sanitize(scenario_name) << "_" << sanitize(ep_name) << "_"
     << std::put_time(std::localtime(&time_t), "%Y%m%d_%H%M%S") << ".etl";
  return ss.str();
}
#endif

void BenchmarkRunner::AddCustomStage(const std::string& name,
                                     const CustomStage::RunFunc& stage_function,
                                     const std::string& last_stage) {
  if (auto custom_stage = std::make_shared<CustomStage>(
          logger_, *config_, *unpacker_, *ep_dependencies_manager_, name,
          stage_function))
    AddCustomStage(std::dynamic_pointer_cast<StageBase>(custom_stage),
                   last_stage);
}

void BenchmarkRunner::AddCustomStage(std::shared_ptr<StageBase> stage,
                                     const std::string& last_stage) {
  stages_[stage->GetName()] = stage;
  if (!last_stage.empty()) {
    stage_order_.insert(
        std::find(stage_order_.begin(), stage_order_.end(), last_stage) + 1,
        stage->GetName());
  } else {
    stage_order_.push_back(stage->GetName());
  }
}

}  // namespace cil

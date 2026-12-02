#include "llm_inference.h"

#include <log4cxx/logger.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <memory>
#include <sstream>

#include "../api_handler.h"
#include "../mlperf_trace.h"
#include "../utils.h"

using namespace log4cxx;

namespace cil::infer {

#if IHV_SUBPROCESS
namespace {

// Runs inside the IHV subprocess. Records a timestamp for every generated
// token when the IHV callback fires, so token timing is captured before
// crossing the IPC boundary. Offsets are nanoseconds from inference start;
// the parent rebases them onto its own clock.
class LlmCallbackAdapter : public cil::API_Handler::CallbackAdapter {
 public:
  API_IHV_Callback_t GetCallback() override {
    return {API_IHV_Callback_Type::API_IHV_CB_Token, this,
            reinterpret_cast<void*>(&TokenCallbackStatic)};
  }

  void Start() override { start_ = Clock::now(); }

  void Finish() override { total_ns_ = ElapsedNs(); }

  nlohmann::json Serialize() const override {
    return {{"tokens", tokens_},
            {"offsets_ns", offsets_ns_},
            {"total_ns", total_ns_}};
  }

 private:
  using Clock = LLMInference::Clock;
  using Token = LLMInference::Token;

  static void TokenCallbackStatic(void* object, Token token) {
    assert(object != nullptr);
    auto* self = static_cast<LlmCallbackAdapter*>(object);
    self->tokens_.emplace_back(token);
    self->offsets_ns_.emplace_back(self->ElapsedNs());
    MLPERF_TRACE(Token, static_cast<uint32_t>(self->tokens_.size() - 1), token);
  }

  int64_t ElapsedNs() const {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() -
                                                                start_)
        .count();
  }

  Clock::time_point start_{};
  std::vector<Token> tokens_;
  std::vector<int64_t> offsets_ns_;
  int64_t total_ns_ = 0;
};

[[maybe_unused]] const bool kLlmCallbackAdapterRegistered = [] {
  cil::API_Handler::CallbackAdapter::Register(
      API_IHV_CB_Token, [] { return std::make_unique<LlmCallbackAdapter>(); });
  return true;
}();

}  // namespace
#endif  // IHV_SUBPROCESS

LLMInference::LLMInference(const std::string& scenario_name,
                           const std::string& model_base_name,
                           const std::string& model_path,
                           const std::string& deps_dir, EP ep,
                           const nlohmann::json& ep_settings,
                           const std::string& library_path,
                           const std::string& logger_name)
    : BaseInference(
          model_path, deps_dir, ep, ep_settings, scenario_name, model_base_name,
          logger_name.empty()
              ? utils::StringReplaceChar(model_base_name, '.', '_') + "_executor"
              : logger_name,
          library_path) {}

LLMInference::~LLMInference() {
#ifdef HW_MONITORING
  if (hw_monitor_thread_.joinable()) {
    // Stop hardware monitoring thread
    hw_monitor_collect_.store(false, std::memory_order_acquire);
    hw_monitor_stop_.store(true, std::memory_order_acquire);
    hw_monitor_thread_.join();
  }
#endif
}

bool LLMInference::IsValid() const { return api_handler_->IsLoaded(); }

void LLMInference::ClearErrorMessage() {
  if (api_handler_) {
    api_handler_->ClearErrorMessage();
  }
  SetErrorMessage("");
}

void LLMInference::Init(const std::string& config) {
  if (!api_handler_->IsLoaded()) {
    SetErrorMessage("IHV not loaded!: " + library_path_);
    return;
  }

  auto init_start_time = std::chrono::high_resolution_clock::now();

  MLPERF_TRACE(SessionCreateStart);
  if (!api_handler_->Init(config)) {
    MLPERF_TRACE(SessionCreateStop);
    SetErrorMessage("Failed to initialize IHV");
    return;
  }
  MLPERF_TRACE(SessionCreateStop);

  auto init_end_time = std::chrono::high_resolution_clock::now();

  LogTime("IHV Init (Session creation) time: ", init_start_time, init_end_time);

  SetErrorMessage("");

#ifdef HW_MONITORING
  hw_monitor_stop_.store(false, std::memory_order_acquire);
  hw_monitor_collect_.store(false, std::memory_order_acquire);
  hw_monitor_thread_ = std::thread([this]() {
    while (true) {
      // Stop collecting hardware info
      if (hw_monitor_stop_.load(std::memory_order_acquire)) {
        break;
      }

      if (hw_monitor_collect_.load(std::memory_order_acquire)) {
        // Record hardware info sample
        LogHardwareInfo();
      }

      // Wait for the next interval
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  });
#endif
}

void LLMInference::TokenCallback(void* object, Token token) {
  assert(object != nullptr);
  auto* obj = static_cast<LLMInference*>(object);
  obj->tokens_.emplace_back(token);
  obj->timestamps_.emplace_back(Clock::now());
  MLPERF_TRACE(Token, static_cast<uint32_t>(obj->tokens_.size() - 1), token);
}

void LLMInference::LogHardwareInfo() {
  std::scoped_lock lock(hw_info_mutex_);

  // Log hardware info
  auto system_info = cil::SystemInfoProvider::Instance();
  hw_info_records_.emplace_back(system_info->GetMemoryInfo(true), Clock::now());
}

LLMInference::Result LLMInference::Run(std::span<const uint32_t> input_data) {
  return RunWithImages(input_data, {}, nullptr);
}

LLMInference::Result LLMInference::RunWithImages(
    std::span<const uint32_t> input_data, std::span<const ImageInput> images,
    const cil::tools::ImageIO* image_io,
    const std::function<void(API_IHV_IO_Data_t&)>& configure_io_data) {
  if (!api_handler_->IsLoaded()) {
    SetErrorMessage("IHV not loaded!: " + library_path_);
    return {};
  }

  tokens_.clear();
  timestamps_.clear();
  hw_info_records_.clear();

  // Create callback info structure
  API_IHV_Callback_t cb{API_IHV_Callback_Type::API_IHV_CB_Token, this,
                        reinterpret_cast<void*>(&TokenCallback)};

  const bool want_png =
      api_handler_->GetImageFormat() == API_IHV_IMAGE_FORMAT_PNG;
  auto is_png = [](const std::vector<uint8_t>& bytes) {
    static constexpr std::array<uint8_t, 8> kSignature{
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    return bytes.size() >= kSignature.size() &&
           std::equal(kSignature.begin(), kSignature.end(), bytes.begin());
  };
  if (!image_io && std::ranges::any_of(images, [&](const ImageInput& image) {
        return !want_png || !is_png(image.encoded);
      })) {
    SetErrorMessage("Image conversion needed but no image codec was given");
    return {};
  }

  // Store hardware info before inference
  // Will not affect timing as it's done before start_time and any
  // inference call callbacks
  LogHardwareInfo();

#ifdef HW_MONITORING
  // Start hardware monitoring
  hw_monitor_collect_.store(true, std::memory_order_acquire);
#endif

  // MLPerf Power - "power_begin", "value": "02-25-2025 17:38:15.269"
  LOG4CXX_INFO(GetLogger(), "power_begin");

  MLPERF_TRACE(InferenceStart, static_cast<uint32_t>(input_data.size()));
  const auto start_time = Clock::now();

  std::vector<std::vector<uint8_t>> converted(images.size());
  std::vector<API_IHV_Image_t> api_images;
  api_images.reserve(images.size());
  for (size_t i = 0; i < images.size(); ++i) {
    const auto& image = images[i];
    const uint8_t* data = image.encoded.data();
    size_t size = image.encoded.size();
    if (!want_png || !is_png(image.encoded)) {
      std::vector<uint8_t> pixels;
      uint32_t width = 0;
      uint32_t height = 0;
      if (!image_io->LoadRGB8FromMemory(image.encoded.data(),
                                        image.encoded.size(), pixels, width,
                                        height) ||
          width != image.width || height != image.height) {
        MLPERF_TRACE(InferenceStop, 0);
        SetErrorMessage("Failed to decode image " + std::to_string(i));
        return {};
      }
      if (!want_png) {
        converted[i] = std::move(pixels);
      } else if (!image_io->EncodePNG(pixels.data(), width, height, 3,
                                      converted[i])) {
        MLPERF_TRACE(InferenceStop, 0);
        SetErrorMessage("Failed to encode image " + std::to_string(i) +
                        " as PNG");
        return {};
      }
      data = converted[i].data();
      size = converted[i].size();
    }
    api_images.emplace_back(API_IHV_Image_t{
        image.width, image.height, 3, data, static_cast<uint32_t>(size),
        image.token_offset, image.token_count, image.clip_index,
        image.frame_index, image.timestamp_sec});
  }

  API_IHV_IO_Data_t io_data = {input_data.data(),
                               static_cast<unsigned>(input_data.size()),
                               nullptr,
                               0,
                               cb,
                               api_images.empty() ? nullptr : api_images.data(),
                               static_cast<unsigned>(api_images.size()),
                               nullptr,
                               0};
  if (configure_io_data) {
    configure_io_data(io_data);
  }

  const auto infer_start = Clock::now();
  if (!api_handler_->Infer(io_data)) {
    MLPERF_TRACE(InferenceStop, 0);
    SetErrorMessage("Failed to run inference for IHV");
    return {};
  }
  auto end_time = Clock::now();

#if IHV_SUBPROCESS
  // In subprocess mode, token timestamps are recorded inside the subprocess
  // (free of IPC latency) and returned as offsets from inference start.
  if (const auto& adapter_data = api_handler_->GetCallbackAdapterData();
      adapter_data.is_object() && adapter_data.contains("tokens")) {
    tokens_ = adapter_data["tokens"].get<std::vector<Token>>();
    timestamps_.clear();
    for (int64_t offset_ns :
         adapter_data["offsets_ns"].get<std::vector<int64_t>>()) {
      timestamps_.emplace_back(infer_start +
                               std::chrono::duration_cast<Clock::duration>(
                                   std::chrono::nanoseconds(offset_ns)));
    }
    if (adapter_data.contains("total_ns")) {
      end_time =
          infer_start +
          std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(
              adapter_data["total_ns"].get<int64_t>()));
    }
  }
#endif

  MLPERF_TRACE(InferenceStop, static_cast<uint32_t>(tokens_.size()));

  // MLPerf Power - "power_end", "value": "02-25-2025 17:39:15.269"
  LOG4CXX_INFO(GetLogger(), "power_end");

#ifdef HW_MONITORING
  // Stop hardware monitoring
  hw_monitor_collect_.store(false, std::memory_order_acquire);
#endif

  LogHardwareInfo();

  LogTime("Ran inference and got " + std::to_string(tokens_.size()) +
              " tokens and " + std::to_string(timestamps_.size()) +
              " timestamps in ",
          start_time, end_time);

  if (timestamps_.size() > 1) {
    std::stringstream ss;
    ss << "TTFT " << std::fixed << std::setprecision(6)
       << std::chrono::duration_cast<MillisecDuration>(timestamps_[0] -
                                                       start_time)
              .count()
       << "ms, 2nd+ token latency "
       << std::chrono::duration_cast<MillisecDuration>(end_time -
                                                       timestamps_[0])
                  .count() /
              (timestamps_.size() - 1)
       << "ms";

    LOG4CXX_INFO(GetLogger(), ss.str());
  } else {
    LOG4CXX_INFO(GetLogger(), "Not enough timestamp samples");
  }

  if (!images.empty()) {
    std::stringstream ss;
    ss << "Image conversion to " << (want_png ? "PNG" : "RGB8") << " took "
       << std::fixed << std::setprecision(6)
       << std::chrono::duration_cast<MillisecDuration>(infer_start - start_time)
              .count()
       << "ms";
    LOG4CXX_INFO(GetLogger(), ss.str());
  }

  SetErrorMessage("");

  // Actual tokens were returned through IO data
  if (io_data.output_size != 0 && io_data.output != nullptr) {
    if (io_data.output_size != tokens_.size()) {
      LOG4CXX_WARN(GetLogger(),
                   "Inconsistent number of tokens in IO structure. Got " +
                       std::to_string(io_data.output_size) + " tokens.");
    }
    LOG4CXX_WARN(GetLogger(), "Replacing callback tokens with IO data.");
    const auto* tokens_ptr = reinterpret_cast<const Token*>(io_data.output);
    tokens_.assign(tokens_ptr, tokens_ptr + io_data.output_size);
  }

  return Result{
      .input_tokens_count = input_data.size(),
      .tokens = tokens_,
      .timestamps = timestamps_,
      .hw_info_records = hw_info_records_,
      .start_time = start_time,
      .end_time = end_time,
  };
}

void LLMInference::Deinit() {
  if (!api_handler_->IsLoaded()) {
    SetErrorMessage("IHV not loaded!: " + library_path_);
    return;
  }

  if (!api_handler_->Deinit()) {
    SetErrorMessage("Failed to deinitialize IHV");
    return;
  }

  SetErrorMessage("");

#ifdef HW_MONITORING
  // Stop hardware monitoring thread
  hw_monitor_collect_.store(false, std::memory_order_acquire);
  hw_monitor_stop_.store(true, std::memory_order_acquire);
  hw_monitor_thread_.join();
#endif
}

void LLMInference::Prepare() {
  if (!api_handler_->IsLoaded()) {
    SetErrorMessage("IHV not loaded!: " + library_path_);
    return;
  }

  if (!api_handler_->Prepare()) {
    SetErrorMessage("Failed to prepare IHV");
    return;
  }

  SetErrorMessage("");
}

void LLMInference::Reset() {
  if (!api_handler_->IsLoaded()) {
    SetErrorMessage("IHV not loaded!: " + library_path_);
    return;
  }

  if (!api_handler_->Reset()) {
    SetErrorMessage("Failed to reset IHV");
    return;
  }

  SetErrorMessage("");
}

}  // namespace cil::infer
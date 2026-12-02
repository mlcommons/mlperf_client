#ifndef LLAMA2_INFERENCE_H_
#define LLAMA2_INFERENCE_H_

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <ratio>
#include <span>
#include <thread>
#include <tuple>
#include <vector>

#include "../IHV/IHV.h"
#include "../system_info_provider.h"
#include "base_inference.h"
#include "tools/imageio.h"

#define HW_MONITORING 1

namespace cil::infer {

/**
 * @brief One image (or video frame) file as read from the dataset and the
 * span of placeholder tokens whose embeddings the EP replaces. img2txt only;
 * the harness owns @ref encoded for the duration of the inference call.
 */
struct ImageInput {
  std::vector<uint8_t> encoded;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t token_offset = 0;
  uint32_t token_count = 0;
  uint32_t clip_index = 0;
  uint32_t frame_index = 0;
  double timestamp_sec = 0.0;
};

class LLMInference : public BaseInference {
 public:
  using Clock = std::chrono::high_resolution_clock;
  using Token = uint32_t;
  using Timestamp = Clock::time_point;
  using MillisecDuration = std::chrono::duration<double, std::milli>;
  using HWInfoRecord =
      std::tuple<cil::SystemInfoProvider::MemoryInfo, Timestamp>;

  struct Result {
    size_t input_tokens_count = 0;      // Number of input tokens
    std::vector<Token> tokens;          // Output tokens
    std::vector<Timestamp> timestamps;  // Timestamp when token was generated
    std::vector<HWInfoRecord> hw_info_records;  // System memory info
    Timestamp start_time;                       // Inference call start time
    Timestamp end_time;                         // Inference call end time
    std::string category;                       // Prompt category
    std::optional<MillisecDuration> tools_time =
        std::nullopt;  // Time spent in tools
    std::optional<MillisecDuration> vlm_calls_time =
        std::nullopt;  // Time spent in nested VLM inference calls
  };

  LLMInference(const std::string& scenario_name,
               const std::string& model_base_name,
               const std::string& model_path, const std::string& deps_dir,
               EP ep, const nlohmann::json& ep_settings,
               const std::string& library_path,
               const std::string& logger_name = "");
  ~LLMInference();

  bool IsValid() const;

  // Load the model and initialize the pipeline
  void Init(const std::string& config);
  // Cleanup inference model
  void Deinit();

  // Do any preparation before running workload (allocate temp buffers, etc)
  void Prepare();
  // Reset state after each execution (flush IO, output stats, etc)
  void Reset();

  // Run model inference
  // Result must be valid until reset() call
  Result Run(std::span<const uint32_t> input_data);

 protected:
  // img2txt; image_io converts the images to the IHV's format when needed.
  Result RunWithImages(
      std::span<const uint32_t> input_data,
      std::span<const ImageInput> images,
      const cil::tools::ImageIO* image_io,
      const std::function<void(API_IHV_IO_Data_t&)>& configure_io_data = {});

 public:
  /**
   * @brief Clears the error message.
   *
   * This method clears the error message
   */
  void ClearErrorMessage();

 private:
  // Callback method called by IHV inference implementation for each token
  static void TokenCallback(void* object, Token token);

  std::vector<Token> tokens_;
  std::vector<Timestamp> timestamps_;

  std::vector<HWInfoRecord> hw_info_records_;
  void LogHardwareInfo();

  std::mutex hw_info_mutex_;

#ifdef HW_MONITORING
  // Hardware monitoring thread to collect system utilization data
  std::thread hw_monitor_thread_;
  std::atomic<bool> hw_monitor_collect_{false};
  std::atomic<bool> hw_monitor_stop_{false};
#endif
};

}  // namespace cil::infer

#endif  // !LLAMA2_INFERENCE_H_

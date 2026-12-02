#ifndef LLAMA2_INFERENCE_H_
#define LLAMA2_INFERENCE_H_

#include <span>
#include <string>

#include "../ggml_eps_config.h"
#include "base_inference_common.h"
#include "llm/llm_config.h"

struct llama_model;
struct llama_context;
struct ggml_backend_device;
struct mtmd_context;
struct common_speculative;
struct common_speculative_init_result;

namespace cil {
namespace IHV {

namespace infer {

class LLMInference : public cil::infer::BaseInferenceCommon {
 public:
  LLMInference(const std::string& model_path, const std::string& model_name,
               const GGMLBasedExecutionProviderSettings& ep_settings,
               Logger logger, const std::string& mmproj_path = "");
  ~LLMInference() = default;

  const API_IHV_DeviceList_t* const EnumerateDevices() override;

  bool GPULayersDeductionIsInProgress() const;

  void Init(const nlohmann::json& model_config);
  void Run(const std::span<uint32_t const> input_data,
           std::function<void(uint32_t)> token_callback);
  void Run(const std::span<uint32_t const> input_data,
           const std::span<API_IHV_Image_t const> images,
           std::function<void(uint32_t)> token_callback);
  void Reset() override;
  void Deinit() override;

 private:
  void InitGGMLDevicesList(const std::string& vendor, bool type_cpu);
  bool LoadModelAndContext(int gpu_layers, int device_id);
  bool InitProjector();
  bool EvalImage(const API_IHV_Image_t& image, int n_batch, int32_t& n_past);
  bool InitDraft();
  void RunSpeculative(const std::span<uint32_t const> input_data,
                const std::span<API_IHV_Image_t const> images,
                std::function<void(uint32_t)> token_callback);

  const GGMLBasedExecutionProviderSettings ep_settings_;
  cil::infer::LlmConfig config_;

  DeviceListPtr device_list_;
  std::vector<std::pair<ggml_backend_device*, std::string> > devices_;

  llama_model* model_;
  llama_context* context_;

  const std::string mmproj_path_;
  mtmd_context* mtmd_ctx_;
  common_speculative_init_result* draft_init_ = nullptr;
  common_speculative* spec_ = nullptr;

  std::chrono::high_resolution_clock::time_point start_time_;
  std::chrono::high_resolution_clock::time_point end_time_;

  bool gpu_layers_deduction_in_progress_;
};

}  // namespace infer
}  // namespace IHV
}  // namespace cil

#endif  // !LLAMA2_INFERENCE_H_

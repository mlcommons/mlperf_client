#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "IHV.h"
#include "ort_genai_c.h"

namespace cil {
namespace IHV {
namespace infer {

class OrtGenAIAMDGPUInference {
 public:
  using Logger = std::function<void(API_IHV_LogLevel, std::string)>;

  OrtGenAIAMDGPUInference(std::string model_path, std::string dependency_path,
                          std::string ep_settings, Logger logger);
  ~OrtGenAIAMDGPUInference();

  OrtGenAIAMDGPUInference(const OrtGenAIAMDGPUInference&) = delete;
  OrtGenAIAMDGPUInference& operator=(const OrtGenAIAMDGPUInference&) = delete;

  const API_IHV_DeviceList_t* EnumerateDevices();
  void Init(const std::string& model_config);
  const std::vector<int32_t>& Run(const int32_t* tokens, uint32_t token_count,
                                  std::function<void(uint32_t)> token_callback);
  void Deinit();

  const std::string& GetErrorMessage() const { return error_message_; }

 private:
  // Drops the live generator and creates an empty one. Used when an agentic
  // prompt does not extend the cached prefix.
  void RecreateGenerator();
  // Rewinds to the shared prompt prefix and appends only the new tail.
  void AppendAgenticPrompt(const int32_t* tokens, uint32_t token_count);

  std::string model_path_;
  std::string dependency_path_;
  std::string provider_library_ = "hipgpu.dll";
  std::string profile_;
  Logger logger_;
  std::string error_message_;
  bool initialized_ = false;
  bool is_agentic_ = false;
  // Prompt tokens currently represented in the generator, excluding tokens
  // generated on the previous turn. The next agentic prompt extends this
  // recorded transcript, not the model's own output.

  OgaModel* model_ = nullptr;
  OgaGeneratorParams* params_ = nullptr;
  OgaGenerator* generator_ = nullptr;
  OgaSequences* sequences_ = nullptr;
  int max_new_tokens_ = 0;
  int max_total_length_ = 0;
  bool stop_on_eos_ = true;
  double top_p_ = 0.9;
  int top_k_ = 1;
  double temperature_ = 1.0;
  std::vector<int32_t> output_data_;
  std::vector<int32_t> cached_prompt_;
};

}  // namespace infer
}  // namespace IHV
}  // namespace cil

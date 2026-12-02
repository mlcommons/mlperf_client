#pragma once

#include <span>
#include <vector>

#include "../api.h"
#include "../mlx_config.h"
#include "base_inference_common.h"
#include "llm/llm_config.h"

namespace cil {
namespace IHV {
namespace infer {

class LLMInference : public cil::infer::BaseInferenceCommon {
public:
    LLMInference(
        const std::string& model_path,
        const std::string& model_name,
        const MLXExecutionProviderSettings& ep_settings,
        Logger logger
    );
    ~LLMInference() = default;

    const API_IHV_DeviceList_t* const EnumerateDevices() override;

    void Init(const nlohmann::json& model_config);
    void Prepare() override;
    std::span<uint32_t const> Run(const std::span<uint32_t const> input_data,
                                  const std::span<API_IHV_Image_t const> images,
                                  std::function<void(uint32_t)> token_callback);

    void Reset() override;
    void Deinit() override;

private:
    std::filesystem::path FindSafeTensorsDir(const std::filesystem::path& dir);
    std::vector<uint32_t> ReadEosTokenIds() const;

    const MLXExecutionProviderSettings ep_settings_;
    cil::infer::LlmConfig config_;
    void* inference_ = nullptr;
    void* kv_cache_ = nullptr;
    std::vector<uint32_t> output_data_;
    std::filesystem::path model_directory_;
    bool used_vision_ = false;
    std::vector<uint32_t> eos_token_ids_;
};

}  // namespace infer
}  // namespace IHV
}  // namespace cil

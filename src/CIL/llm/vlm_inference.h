#ifndef VLM_INFERENCE_H_
#define VLM_INFERENCE_H_

#include <span>
#include <string_view>

#include "llm_inference.h"

namespace cil::infer {

class VLMInference : public LLMInference {
 public:
  using LLMInference::LLMInference;
  using LLMInference::Run;

  Result Run(std::span<const uint32_t> input_data,
             std::span<const ImageInput> images,
             const cil::tools::ImageIO* image_io, std::string_view prompt) {
    return RunWithImages(input_data, images, image_io,
                         [prompt](API_IHV_IO_Data_t& io_data) {
                           io_data.prompt = prompt.data();
                           io_data.prompt_size =
                               static_cast<unsigned>(prompt.size());
                         });
  }

  Result Run(std::span<const uint32_t> input_data, std::string_view prompt) {
    return RunWithImages(input_data, {}, nullptr,
                         [prompt](API_IHV_IO_Data_t& io_data) {
                           io_data.prompt = prompt.data();
                           io_data.prompt_size =
                               static_cast<unsigned>(prompt.size());
                         });
  }
};

}  // namespace cil::infer

#endif  // VLM_INFERENCE_H_

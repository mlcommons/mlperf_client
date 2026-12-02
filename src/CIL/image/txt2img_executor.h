#ifndef TXT2IMG_EXECUTOR_H_
#define TXT2IMG_EXECUTOR_H_

#include "image_executor.h"
#include "image_inference.h"

namespace cil {
namespace infer {

class Txt2ImgExecutor : public ImageExecutor {
 public:
  using ImageExecutor::ImageExecutor;

 protected:
  void RunScenario(EP ep, const nlohmann::json& settings) override;

 private:
  void SaveIterationImages(const ImageInference::Result& result,
                           uint32_t num_images, size_t prompt_index,
                           int iteration, const std::string& prompt_text);
};

}  // namespace infer
}  // namespace cil

#endif  // TXT2IMG_EXECUTOR_H_

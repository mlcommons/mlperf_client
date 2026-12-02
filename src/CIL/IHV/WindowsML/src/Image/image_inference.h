#pragma once

#include <functional>
#include <memory>
#include <optional>

#include "tools/itokenizer.h"
#include "../base_inference.h"
#include "flux_pipeline.h"

namespace cil::IHV::infer {

namespace dx {
class Sampler;
}  // namespace dx

// Runs the exported FLUX stages as one image-generation pipeline.
class ImageInference : public BaseInference {
 public:
  // Keeps the model and execution-provider settings needed during setup.
  ImageInference(const std::string& model_path, const std::string& model_name,
                 const std::string& ep_name, const std::string& deps_dir,
                 const WindowsMLExecutionProviderSettings& ep_settings,
                 cil::Logger logger);

  // Releases the tokenizer and model sessions.
  ~ImageInference() override;

  // Validates the bundle and creates a session for each exported component.
  void Init(const nlohmann::json& model_config,
            std::optional<API_IHV_DeviceID_t> device_id);

  // Clears output from the previous run.
  void Prepare() override;

  // Generates images from a prompt and reports step and component timings.
  void Run(const std::string& prompt_json,
           std::function<void(unsigned, unsigned)> step_callback,
           std::function<void(const std::string&, double)> module_callback);

  // Tears down all state created by Init.
  void Deinit() override;

  // Returns the packed RGB output buffer.
  const uint8_t* GetOutputData() const { return output_.data(); }

  // Returns the output buffer size in bytes.
  size_t GetOutputSize() const { return output_.size(); }

  // Returns the number of denoising steps per image.
  unsigned GetTotalSteps() const;

 private:
  // WinML loads each exported stage as its own ONNX Runtime session.
  flux::PipelineConfig config_;
  // tokenizer.dll ships beside the adapter, like the host loads it for LLMs.
  HMODULE tokenizer_library_ = nullptr;
  std::unique_ptr<cil::tools::ITokenizer, void (*)(cil::tools::ITokenizer*)>
      tokenizer_{nullptr, nullptr};
  // Compute stream shared by the three TensorRT-RTX sessions, like DIN-Deploy.
  // Declared before the sessions so it is destroyed after them.
  Ort::SyncStream compute_stream_{nullptr};
  // Run options bound to that stream; per-run EP synchronization is disabled.
  Ort::RunOptions run_options_;
  std::unique_ptr<Ort::Session> text_encoder_;
  std::unique_ptr<Ort::Session> transformer_;
  std::unique_ptr<Ort::Session> vae_decoder_;
  // Optional DirectX compute sampler (MLPERF_WINML_SAMPLING=dx).
  std::unique_ptr<dx::Sampler> dx_sampler_;
  // Persistent device buffers and I/O bindings for the transformer and VAE.
  struct DeviceIo;
  std::unique_ptr<DeviceIo> device_io_;
  std::vector<uint8_t> output_;
  std::vector<float> sigmas_;
  int64_t seed_ = 42;
  std::vector<int64_t> seeds_;
  unsigned steps_ = 0;
  unsigned image_count_ = 1;
  // The text encoder returns one prompt_embeds tensor (not three hidden states).
  bool joined_embeddings_ = false;
  bool initialized_ = false;
};

}  // namespace cil::IHV::infer

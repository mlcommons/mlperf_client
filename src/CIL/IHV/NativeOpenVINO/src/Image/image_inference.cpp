#include "image_inference.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <format>
#include <openvino/genai/image_generation/text2image_pipeline.hpp>
#include <openvino/openvino.hpp>
#include <openvino/runtime/intel_npu/properties.hpp>
#include <sstream>

namespace cil {
namespace IHV {
namespace infer {

struct ImageInference::PipelineImpl {
  std::unique_ptr<ov::genai::Text2ImagePipeline> pipeline;
};

namespace {
ov::AnyMap BuildNpuPipelineConfig(const std::string& plugins_location,
                                  const std::string& device,
                                  const cil::Logger& logger) {
  ov::AnyMap pipeline_config;
  pipeline_config["NPU_USE_NPUW"] = "YES";
  pipeline_config["NPUW_FLUX2"] = "YES";
  pipeline_config["NPU_COMPILER_TYPE"] = "DRIVER";

  std::string architecture = "unknown";
  try {
    ov::Core core(plugins_location);
    architecture = core.get_property(device, ov::device::architecture);
    const std::string full_name =
        core.get_property(device, ov::device::full_name);
    std::string driver_version = "n/a";
    try {
      driver_version = std::to_string(
          core.get_property(device, ov::intel_npu::driver_version));
    } catch (const std::exception&) {
      // driver_version may be unsupported on older plugins; ignore.
    }
    logger(cil::LogLevel::kInfo,
           std::format("NPU device '{}' architecture={} full_name='{}' "
                      "driver_version={}",
                       device, architecture, full_name, driver_version));
  } catch (const std::exception& e) {
    logger(cil::LogLevel::kWarning,
           std::format("Failed to query NPU architecture ({}); using default "
                       "pipeline config",
                       e.what()));
    return pipeline_config;
  }

  if (architecture.find("4000") != std::string::npos) {
    pipeline_config["NPU_TILES"] = "6";  // NPU4
  }

  return pipeline_config;
}

}  // namespace

ImageInference::ImageInference(
    const std::string& model_path, const std::string& model_name,
    const NativeOpenVINOExecutionProviderSettings& ep_settings,
    cil::Logger logger, const std::string& deps_dir)
    : BaseInference(model_path, model_name, ep_settings, logger, deps_dir) {}

ImageInference::~ImageInference() = default;

void ImageInference::Init(const nlohmann::json& model_config,
                          std::optional<API_IHV_DeviceID_t> device_id) {
  device_id_ = device_id;
  if (model_config.contains("image_generation")) {
    const auto& cfg = model_config["image_generation"];
    width_ = cfg.value("width", width_);
    height_ = cfg.value("height", height_);
    steps_ = cfg.value("num_inference_steps", steps_);
    guidance_scale_ = cfg.value("guidance_scale", guidance_scale_);
    seed_ = cfg.value("seed", seed_);
    max_sequence_length_ = cfg.value("max_sequence_length", max_sequence_length_);
    num_images_per_prompt_ = cfg.value("num_images_per_prompt", 1);
    seeds_ = cfg.value("seeds", seeds_);
  }
  // Stage marker so a failure points at the exact step (construct/reshape/compile).
  std::string stage = "construct";

  try {
    const std::string device =
        (device_id.has_value() && !devices_.empty() &&
         static_cast<size_t>(*device_id) < devices_.size())
            ? devices_[*device_id]
            : default_device_;

    std::filesystem::path file_path(model_path_);
    std::filesystem::path directory_path = file_path.parent_path();

    pipeline_impl_ = std::make_unique<PipelineImpl>();

    if (device.find("NPU") != std::string::npos) {
      ov::AnyMap pipeline_config =
         BuildNpuPipelineConfig(plugins_location_, device, logger_);

      logger_(
          cil::LogLevel::kInfo,
          std::format("Creating Text2ImagePipeline (deferred compile) from {}",
                      directory_path.string()));
      // Build without a device so the pipeline can be reshaped to static shapes
      // (required by NPU) before compilation, then compile explicitly.
      pipeline_impl_->pipeline =
          std::make_unique<ov::genai::Text2ImagePipeline>(
              directory_path.string());

      if (max_sequence_length_ > 0) {
        auto gen_config = pipeline_impl_->pipeline->get_generation_config();
        gen_config.max_sequence_length = max_sequence_length_;
        pipeline_impl_->pipeline->set_generation_config(gen_config);
      }

      stage = "reshape";
      // Reshape to a single-image (batch 1) pipeline; the num_images_per_prompt
      // images are produced by looping generate() in Run(), not by batching.
      logger_(cil::LogLevel::kInfo,
              std::format(
                  "Reshaping pipeline to {}x{} (batch=1, num_images={}, "
                  "guidance_scale={}) before compile",
                  width_, height_, num_images_per_prompt_, guidance_scale_));
      pipeline_impl_->pipeline->reshape(1, static_cast<int>(height_),
                                        static_cast<int>(width_),
                                        guidance_scale_);

      stage = "compile";
      logger_(cil::LogLevel::kInfo,
              std::format("Compiling Text2ImagePipeline on {} device", device));
      pipeline_impl_->pipeline->compile(device, pipeline_config);
    } else if (device.find("GPU") != std::string::npos) {
      logger_(cil::LogLevel::kInfo,
              std::format("Creating Text2ImagePipeline on {} device from {}",
                          device, directory_path.string()));
      pipeline_impl_->pipeline =
          std::make_unique<ov::genai::Text2ImagePipeline>(
              directory_path.string(), device);

    } else {
      error_message_ = "Unsupported device: " + device;
      logger_(LogLevel::kError, error_message_);
      return;
    }

    logger_(cil::LogLevel::kInfo,
            "Text2ImagePipeline initialized on device: " + device);
  } catch (const std::exception& e) {
    SetErrorMessage(std::string("Failed to create Text2ImagePipeline [stage=") +
                    stage + "]: " + e.what());
    pipeline_impl_.reset();
  }
}

void ImageInference::Prepare() {
  output_buffer_.clear();
  num_generated_images_ = 0;
}

void ImageInference::Run(
    const std::string& prompt_json,
    std::function<void(unsigned, unsigned)> step_callback) {
  if (!pipeline_impl_ || !pipeline_impl_->pipeline) {
    SetErrorMessage("Pipeline not initialized");
    return;
  }
  const std::string device =
    (device_id_.has_value() && !devices_.empty() &&
      static_cast<size_t>(*device_id_) < devices_.size())
        ? devices_[*device_id_]
        : default_device_;
  try {
    nlohmann::json input = nlohmann::json::parse(prompt_json);
    std::string prompt = input.value("prompt", "");

    auto callback = [&step_callback, this](size_t step, size_t num_steps,
                                           ov::Tensor& latent) -> bool {
      if (step_callback) {
        step_callback(static_cast<unsigned>(step),
                      static_cast<unsigned>(num_steps));
      }
      return false;
    };

    ov::AnyMap gen_props;
    gen_props[ov::genai::width.name()] = static_cast<int64_t>(width_);
    gen_props[ov::genai::height.name()] = static_cast<int64_t>(height_);
    gen_props[ov::genai::num_inference_steps.name()] =
        static_cast<size_t>(steps_);
    gen_props[ov::genai::guidance_scale.name()] = guidance_scale_;
    gen_props[ov::genai::callback.name()] =
        std::function<bool(size_t, size_t, ov::Tensor&)>(callback);

    if (max_sequence_length_ > 0)
      gen_props[ov::genai::max_sequence_length.name()] = max_sequence_length_;

    if (guidance_scale_ > 1.0f && input.contains("negative_prompt"))
      gen_props[ov::genai::negative_prompt.name()] =
          input["negative_prompt"].get<std::string>();

    if (device.find("NPU") != std::string::npos) {
      gen_props[ov::genai::num_images_per_prompt.name()] =
          static_cast<size_t>(1);
      const uint32_t num_images =
          static_cast<uint32_t>(std::max(1, num_images_per_prompt_));
      output_buffer_.clear();
      num_generated_images_ = 0;

      for (uint32_t idx = 0; idx < num_images; ++idx) {
        // Per-image seed: prefer the seeds[] list, else the scalar seed.
        const int seed = !seeds_.empty() ? seeds_[idx % seeds_.size()] : seed_;
        if (seed >= 0)
          gen_props[ov::genai::rng_seed.name()] = static_cast<size_t>(seed);

        ov::Tensor image =
            pipeline_impl_->pipeline->generate(prompt, gen_props);

        const ov::Shape& shape = image.get_shape();
        if (shape.size() != 4 || shape[3] != 3 ||
            image.get_element_type() != ov::element::u8) {
          SetErrorMessage(std::format(
              "Unexpected output tensor: rank={}, last_dim={}, type={}",
              shape.size(), shape.empty() ? 0 : shape.back(),
              image.get_element_type().get_type_name()));
          output_buffer_.clear();
          num_generated_images_ = 0;
          return;
        }

        const size_t n = shape[0];
        const size_t h = shape[1];
        const size_t w = shape[2];
        if (n == 0 || h == 0 || w == 0) {
          SetErrorMessage("Unexpected output tensor shape: empty dimensions");
          output_buffer_.clear();
          num_generated_images_ = 0;
          return;
        }
        const size_t channels = 3;
        //const size_t image_size = h * w * channels;
        const size_t buffer_size = n * h * w * channels;
        const uint8_t* data = image.data<uint8_t>();
        output_buffer_.insert(output_buffer_.end(), data, data + buffer_size);
        width_ = static_cast<uint32_t>(w);
        height_ = static_cast<uint32_t>(h);
        num_generated_images_ += static_cast<uint32_t>(n);
      }

    } else if (device.find("GPU") != std::string::npos) {
      gen_props[ov::genai::num_images_per_prompt.name()] = 
          static_cast<size_t>(num_images_per_prompt_);  
      if (seed_ >= 0)
        gen_props[ov::genai::rng_seed.name()] = static_cast<size_t>(seed_);
      ov::Tensor image = pipeline_impl_->pipeline->generate(prompt, gen_props);
      const ov::Shape& shape = image.get_shape();
      if (shape.size() == 4 && shape[3] == 3) {
        size_t n = shape[0];
        size_t h = shape[1];
        size_t w = shape[2];

        if (n == 0 || h == 0 || w == 0) {
          SetErrorMessage("Unexpected output tensor shape: empty dimensions");
          output_buffer_.clear();
          num_generated_images_ = 0;
          return;
        }

        const size_t channels = 3;
        const size_t image_size = h * w * channels;
        const size_t buffer_size = n * image_size;
        const uint8_t* data = image.data<uint8_t>();
        output_buffer_.assign(data, data + buffer_size);
        width_ = static_cast<uint32_t>(w);
        height_ = static_cast<uint32_t>(h);
        num_generated_images_ = static_cast<uint32_t>(n);
      } else {
        SetErrorMessage(std::format("Unexpected output tensor shape: rank={}, "
                                    "last_dim={}",
                                    shape.size(),
                                    shape.empty() ? 0 : shape.back()));
        output_buffer_.clear();
        num_generated_images_ = 0;
      }

    } else {
      error_message_ = "Run Unsupported device: " + device;
      logger_(LogLevel::kError, error_message_);
      return;
    }

  } catch (const std::exception& e) {
    output_buffer_.clear();
    num_generated_images_ = 0;
    SetErrorMessage(std::string("Image generation failed: ") + e.what());
  }
}

void ImageInference::Reset() {
  // Output buffer stays valid until next Prepare()
}

void ImageInference::Deinit() {
  pipeline_impl_.reset();
  output_buffer_.clear();
  num_generated_images_ = 0;
}

const uint8_t* ImageInference::GetOutputData() const {
  return output_buffer_.empty() ? nullptr : output_buffer_.data();
}

size_t ImageInference::GetOutputSize() const { return output_buffer_.size(); }

uint32_t ImageInference::GetWidth() const { return width_; }

uint32_t ImageInference::GetHeight() const { return height_; }

uint32_t ImageInference::GetNumImages() const { return num_generated_images_; }

}  // namespace infer
}  // namespace IHV
}  // namespace cil

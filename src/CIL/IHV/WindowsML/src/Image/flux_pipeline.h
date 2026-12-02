#pragma once

// Pipeline glue around the separate FLUX ONNX graphs used by WinML.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace cil::IHV::infer::flux {

// The NVIDIA Diffusers path runs the transformer and VAE one image at a time.
inline constexpr int64_t kExecutionBatch = 1;

// Match Diffusers' per-image seed selection, including short-list wraparound.
inline int64_t SeedForImage(std::span<const int64_t> seeds, int64_t fallback,
                            size_t image) {
  return seeds.empty() ? fallback : seeds[image % seeds.size()];
}

// Reads a required positive integer from a JSON object.
inline int64_t PositiveInteger(const nlohmann::json& object, const char* name) {
  const auto& value = object.at(name);
  if (!value.is_number_integer() || value.get<int64_t>() <= 0)
    throw std::invalid_argument(std::string(name) +
                                " must be a positive integer");
  return value.get<int64_t>();
}

// Reads a JSON configuration file from disk.
inline nlohmann::json ReadJson(const std::filesystem::path& path) {
  std::ifstream stream(path);
  if (!stream)
    throw std::runtime_error("Cannot open FLUX configuration: " + path.string());
  nlohmann::json result;
  stream >> result;
  return result;
}

struct SchedulerConfig {
  bool dynamic = false;
  float shift = 1.0f;

  // Loads the subset of FlowMatch scheduler settings used by this pipeline.
  static SchedulerConfig FromJson(const nlohmann::json& j) {
    // Reject scheduler behavior that is not mirrored by Sigmas().
    if (j.at("_class_name") != "FlowMatchEulerDiscreteScheduler" ||
        j.value("num_train_timesteps", 1000) != 1000)
      throw std::invalid_argument(
          "FLUX requires FlowMatchEulerDiscreteScheduler with 1000 training steps");

    // These modes each need their own sigma construction.
    for (const auto* key : {"use_karras_sigmas", "use_exponential_sigmas",
                            "use_beta_sigmas", "invert_sigmas",
                            "stochastic_sampling", "use_flow_sigmas"}) {
      if (j.value(key, false))
        throw std::invalid_argument(
            std::string("Unsupported FLUX scheduler option: ") + key);
    }

    // Klein uses exponential shifting and always finishes at sigma zero.
    if ((j.contains("shift_terminal") && !j.at("shift_terminal").is_null()) ||
        j.value("time_shift_type", std::string("exponential")) != "exponential")
      throw std::invalid_argument(
          "FLUX supports exponential time shifting without shift_terminal");

    // Static schedules use shift directly; dynamic schedules derive it per run.
    return {j.value("use_dynamic_shifting", false), j.value("shift", 1.0f)};
  }

  // Builds the decreasing noise schedule for the requested image and step count.
  std::vector<float> Sigmas(int64_t patches, int64_t steps) const {
    if (patches <= 0 || steps <= 0)
      throw std::invalid_argument("FLUX patch and step counts must be positive");

    // Fit the resolution-aware shift used by the Klein pipeline.
    // Diffusers 0.38 Flux2KleinPipeline.compute_empirical_mu: the short-step
    // fit depends on BOTH resolution and step count, not the scheduler shift.
    const double m200 = 0.00016927 * patches + 0.45666666;
    const double m10 = 8.73809524e-05 * patches + 1.89833333;
    const double slope = (m200 - m10) / 190.0;
    const double mu =
        patches > 4300 ? m200 : slope * steps + (m200 - 200.0 * slope);
    const float factor = dynamic ? static_cast<float>(std::exp(mu)) : shift;

    // Apply the selected shift to each point in the base linear schedule.
    std::vector<float> result(static_cast<size_t>(steps) + 1, 0.0f);
    for (size_t i = 0; i < static_cast<size_t>(steps); ++i) {
      // Klein passes linspace(1, 1/steps, steps), converted to float32 by
      // FlowMatchEulerDiscreteScheduler before either shifting operation.
      const float t =
          static_cast<float>(static_cast<double>(steps - i) / steps);
      result[i] = dynamic ? factor / (factor + (1.0f / t - 1.0f))
                          : factor * t / (1.0f + (factor - 1.0f) * t);
    }
    return result;
  }
};

// Converts a scheduler sigma to the timestep expected by the transformer.
inline float NormalizedTimestep(float sigma) {
  // Preserve Diffusers' float32 timestep multiplication and division rounding.
  const float timestep = sigma * 1000.0f;
  return timestep / 1000.0f;
}

struct PipelineConfig {
  int64_t width = 0;
  int64_t height = 0;
  int64_t sequence_length = 0;
  int64_t latent_channels = 0;
  int64_t prompt_embed_dim = 0;
  int64_t vae_scale_factor = 8;
  int64_t pad_token_id = 0;
  bool pad_left = false;
  // Width, height and text length can be picked at load time instead of export.
  bool dynamic_shapes = false;
  std::vector<float> bn_mean;
  std::vector<float> bn_variance;
  float bn_epsilon = 0.0f;
  SchedulerConfig scheduler;
  std::string precision;
  // "prompt_embeds" when the text encoder joins its layers into one output;
  // empty for the older three hidden_states_* outputs.
  std::string text_encoder_output;
  std::filesystem::path text_encoder;
  std::filesystem::path transformer;
  std::filesystem::path vae_decoder;
  std::filesystem::path tokenizer;

  // Returns the height of the packed 2x2 latent grid.
  int64_t PatchHeight() const { return height / vae_scale_factor / 2; }

  // Returns the width of the packed 2x2 latent grid.
  int64_t PatchWidth() const { return width / vae_scale_factor / 2; }

  // Returns the number of packed latent patches in one image.
  int64_t PatchCount() const { return PatchHeight() * PatchWidth(); }

  // Returns the number of floats in one packed latent tensor.
  size_t LatentCount() const {
    return static_cast<size_t>(PatchCount() * latent_channels);
  }

  // Returns the byte count of one packed RGB image.
  size_t ImageBytes() const { return static_cast<size_t>(width * height * 3); }

  // Packed latents use 2x2 patches and groups of four channels.
  void CheckShapes() const {
    if (width % (2 * vae_scale_factor) || height % (2 * vae_scale_factor) ||
        latent_channels % 4 || prompt_embed_dim % 3)
      throw std::invalid_argument(
          "FLUX dimensions must match 2x2 VAE patches and three text layers");
  }

  // Parses the WinML export metadata and resolves its component paths.
  static PipelineConfig FromMetadata(const nlohmann::json& j,
                                     const std::filesystem::path& root) {
    // The text encoder must expose the hidden layers FLUX.2 concatenates.
    if (j.at("text_encoder_out_layers") != nlohmann::json::array({9, 18, 27}))
      throw std::invalid_argument(
          "Expected winml_config.json with text encoder layers [9,18,27]");

    // Default dimensions; fixed ones if the export has no dynamic shapes.
    PipelineConfig c;
    c.width = PositiveInteger(j, "width");
    c.height = PositiveInteger(j, "height");
    c.sequence_length = PositiveInteger(j, "max_sequence_length");
    c.latent_channels = PositiveInteger(j, "latent_channels");
    c.prompt_embed_dim = PositiveInteger(j, "prompt_embed_dim");
    c.vae_scale_factor = PositiveInteger(j, "vae_scale_factor");
    c.dynamic_shapes = j.value("dynamic_shapes", false);
    c.CheckShapes();

    // Keep token padding identical to the source tokenizer.
    c.pad_token_id = j.at("pad_token_id").get<int64_t>();
    const auto padding = j.at("padding_side").get<std::string>();
    if (padding != "left" && padding != "right")
      throw std::invalid_argument("padding_side must be left or right");
    c.pad_left = padding == "left";

    // The exported transformer produces normalized latents for the VAE.
    const auto& bn = j.at("vae_batch_norm");
    c.bn_mean = bn.at("running_mean").get<std::vector<float>>();
    c.bn_variance = bn.at("running_var").get<std::vector<float>>();
    c.bn_epsilon = bn.at("epsilon").get<float>();
    if (c.bn_mean.size() != static_cast<size_t>(c.latent_channels) ||
        c.bn_variance.size() != c.bn_mean.size())
      throw std::invalid_argument(
          "FLUX VAE batch normalization does not match latent_channels");

    // A bundle may hold several transformer precisions; "precision" picks
    // one, otherwise the only entry (or int8 for older bundles).
    const auto& precisions = j.at("precisions");
    c.precision = j.contains("precision") ? j.at("precision").get<std::string>()
                  : precisions.size() == 1 ? precisions.begin().key()
                                           : std::string("int8");
    if (!precisions.contains(c.precision))
      throw std::invalid_argument("winml_config.json has no precision " +
                                  c.precision);
    const auto& components = precisions.at(c.precision);
    c.text_encoder = root / components.at("text_encoder").get<std::string>();
    c.transformer = root / components.at("transformer").get<std::string>();
    c.vae_decoder = root / components.at("vae_decoder").get<std::string>();
    c.tokenizer = root / "tokenizer";
    if (j.contains("text_encoder_output")) {
      c.text_encoder_output = j.at("text_encoder_output").get<std::string>();
      if (c.text_encoder_output != "prompt_embeds")
        throw std::invalid_argument("Unknown text_encoder_output: " +
                                    c.text_encoder_output);
    }
    return c;
  }

  // Loads the model index, WinML metadata, and scheduler configuration.
  static PipelineConfig Load(const std::filesystem::path& path) {
    // The model index points at the WinML-specific export metadata.
    const auto index = ReadJson(path);
    if (index.at("_class_name") != "Flux2KleinPipeline" ||
        !index.at("is_distilled").get<bool>())
      throw std::invalid_argument("FLUX requires a distilled Flux2KleinPipeline");

    // Component paths and scheduler settings live beside the model index.
    const auto root = path.parent_path();
    auto c = FromMetadata(ReadJson(root / "winml_config.json"), root);
    c.scheduler = SchedulerConfig::FromJson(
        ReadJson(root / "scheduler" / "scheduler_config.json"));
    return c;
  }
};

// Builds the spatial IDs passed alongside image latents.
inline std::vector<float> ImageIds(const PipelineConfig& config) {
  std::vector<float> result(static_cast<size_t>(config.PatchCount()) * 4, 0.0f);
  for (int64_t h = 0; h < config.PatchHeight(); ++h)
    for (int64_t w = 0; w < config.PatchWidth(); ++w) {
      const auto offset = static_cast<size_t>(h * config.PatchWidth() + w) * 4;
      result[offset + 1] = static_cast<float>(h);
      result[offset + 2] = static_cast<float>(w);
    }
  return result;
}

// Builds the position IDs passed alongside text embeddings.
inline std::vector<float> TextIds(const PipelineConfig& config) {
  std::vector<float> result(static_cast<size_t>(config.sequence_length) * 4,
                            0.0f);
  for (size_t i = 0; i < static_cast<size_t>(config.sequence_length); ++i)
    result[i * 4 + 3] = static_cast<float>(i);
  return result;
}

// Joins the three selected text encoder layers into one embedding tensor.
inline std::vector<float> ConcatenateHiddenStates(
    const std::array<std::span<const float>, 3>& layers,
    const PipelineConfig& config) {
  const auto dimension = static_cast<size_t>(config.prompt_embed_dim);
  std::vector<float> result(static_cast<size_t>(config.sequence_length) *
                            dimension);
  for (size_t token = 0; token < static_cast<size_t>(config.sequence_length);
       ++token)
    for (size_t layer = 0; layer < layers.size(); ++layer)
      std::copy_n(layers[layer].begin() + token * (dimension / 3), dimension / 3,
                  result.begin() + token * dimension + layer * (dimension / 3));
  return result;
}

// Restores the VAE's channel-first layout and exported batch norm.
inline std::vector<float> UnpackVaeLatents(std::span<const float> packed,
                                           const PipelineConfig& config) {
  const auto channels = static_cast<size_t>(config.latent_channels);
  const auto ph = static_cast<size_t>(config.PatchHeight());
  const auto pw = static_cast<size_t>(config.PatchWidth());
  std::vector<float> result(packed.size());

  // Expand each packed channel into its position in the 2x2 VAE grid.
  for (size_t c = 0; c < channels; ++c) {
    const float scale = std::sqrt(config.bn_variance[c] + config.bn_epsilon);
    for (size_t h = 0; h < ph; ++h)
      for (size_t w = 0; w < pw; ++w)
        result[(c / 4 * (2 * ph) + 2 * h + (c % 4) / 2) * (2 * pw) +
               2 * w + c % 2] =
            packed[(h * pw + w) * channels + c] * scale + config.bn_mean[c];
  }
  return result;
}

struct TokenInputs {
  std::vector<int64_t> ids;
  std::vector<int64_t> mask;
};

// Truncates and pads tokenizer output to the exported sequence length.
inline TokenInputs PadTokens(std::span<const uint32_t> tokens,
                             const PipelineConfig& config) {
  const auto length = static_cast<size_t>(config.sequence_length);
  const auto count = (std::min)(tokens.size(), length);
  TokenInputs result{std::vector<int64_t>(length, config.pad_token_id),
                     std::vector<int64_t>(length, 0)};

  // Place real tokens on the side expected by the tokenizer.
  const size_t offset = config.pad_left ? length - count : 0;
  for (size_t i = 0; i < count; ++i) {
    result.ids[offset + i] = tokens[i];
    result.mask[offset + i] = 1;
  }
  return result;
}

// Draws unpacked (B, C/4, H, W) Gaussian noise and packs it into 2x2 patches.
inline std::vector<float> InitialLatents(const PipelineConfig& config,
                                         size_t batch, uint32_t seed) {
  std::mt19937 engine(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const size_t channels = static_cast<size_t>(config.latent_channels);
  const size_t ph = static_cast<size_t>(config.PatchHeight());
  const size_t pw = static_cast<size_t>(config.PatchWidth());
  std::vector<float> result(batch * config.LatentCount());

  // Draw in unpacked (B, C/4, H/8, W/8) order, then fold each 2x2 block into
  // four neighbouring channels of its patch.
  for (size_t b = 0; b < batch; ++b)
    for (size_t c = 0; c < channels / 4; ++c)
      for (size_t y = 0; y < 2 * ph; ++y)
        for (size_t x = 0; x < 2 * pw; ++x)
          result[((b * ph + y / 2) * pw + x / 2) * channels + c * 4 +
                 (y % 2) * 2 + x % 2] = normal(engine);
  return result;
}

// Copies one tensor back to back so the whole batch shares it.
template <typename T>
std::vector<T> Repeat(const std::vector<T>& value, size_t count) {
  std::vector<T> result;
  result.reserve(value.size() * count);
  for (size_t i = 0; i < count; ++i)
    result.insert(result.end(), value.begin(), value.end());
  return result;
}

// Applies one Euler update using the transformer's noise prediction.
inline void EulerStep(std::span<float> latents, std::span<const float> noise,
                      float sigma, float next_sigma) {
  const float dt = next_sigma - sigma;
  for (size_t i = 0; i < latents.size(); ++i) latents[i] += dt * noise[i];
}

// Converts planar VAE output in [-1, 1] to packed RGB bytes.
inline void AppendRgb(std::span<const float> image,
                      std::vector<uint8_t>& output) {
  const size_t pixels = image.size() / 3;
  const size_t start = output.size();
  output.resize(start + image.size());

  // Interleave the three planar channels while scaling to bytes.
  for (size_t p = 0; p < pixels; ++p) {
    for (size_t c = 0; c < 3; ++c) {
      const float value = image[c * pixels + p];
      const float scaled = std::clamp(value * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f;
      output[start + p * 3 + c] = static_cast<uint8_t>(std::nearbyint(scaled));
    }
  }
}

}  // namespace cil::IHV::infer::flux

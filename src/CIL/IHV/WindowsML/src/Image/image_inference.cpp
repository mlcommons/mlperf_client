#include "image_inference.h"

#include <array>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <format>
#include <unordered_map>

#include "dx_sampler.h"

namespace cil::IHV::infer {
namespace {

// Wraps vector storage in an ONNX Runtime tensor without copying it.
template <typename T>
Ort::Value Tensor(std::vector<T>& data, const std::vector<int64_t>& shape) {
  auto memory =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  return Ort::Value::CreateTensor<T>(memory, data.data(), data.size(),
                                     shape.data(), shape.size());
}

// Checks a component output and returns its float data as a span.
std::span<const float> OutputFloats(const Ort::Value& value,
                                    const std::vector<int64_t>& shape,
                                    const char* component) {
  const auto info = value.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      info.GetShape() != shape)
    throw std::runtime_error(std::string(component) +
                             ": unexpected output shape or precision");
  const std::span<const float> values(value.GetTensorData<float>(),
                                      info.GetElementCount());
  if (!std::ranges::all_of(values,
                           [](float value) { return std::isfinite(value); }))
    throw std::runtime_error(std::string(component) +
                             ": non-finite output");
  return values;
}

// Checks that a device-produced float buffer holds only finite values.
std::span<const float> CheckedFloats(std::span<const float> values,
                                     const char* component) {
  if (!std::ranges::all_of(values,
                           [](float value) { return std::isfinite(value); }))
    throw std::runtime_error(std::string(component) + ": non-finite output");
  return values;
}

// Waits on the host for everything queued on a stream so far.
class StreamWait {
 public:
  explicit StreamWait(Ort::SyncStream& stream) {
    const auto& ep_api = Ort::GetEpApi();
    const OrtSyncStreamImpl* impl = ep_api.SyncStream_GetImpl(stream);
    if (impl == nullptr)
      throw std::runtime_error("Cannot get the ORT sync stream implementation");
    Ort::ThrowOnError(impl->CreateNotification(
        const_cast<OrtSyncStreamImpl*>(impl), &notification_));
  }
  StreamWait(const StreamWait&) = delete;
  StreamWait& operator=(const StreamWait&) = delete;
  ~StreamWait() {
    if (notification_) notification_->Release(notification_);
  }
  void Wait() {
    Ort::ThrowOnError(notification_->Activate(notification_));
    Ort::ThrowOnError(notification_->WaitOnHost(notification_));
  }

 private:
  OrtSyncNotificationImpl* notification_ = nullptr;
};

// A float buffer with a pinned host mirror and a device tensor.
struct PinnedBuffer {
  PinnedBuffer(Ort::UnownedAllocator pinned, Ort::UnownedAllocator device,
               std::vector<int64_t> dims)
      : shape(std::move(dims)),
        host(Ort::Value::CreateTensor<float>(pinned, shape.data(),
                                             shape.size())),
        gpu(Ort::Value::CreateTensor<float>(device, shape.data(),
                                            shape.size())) {}
  float* Data() { return host.GetTensorMutableData<float>(); }
  size_t Count() const {
    return host.GetTensorTypeAndShapeInfo().GetElementCount();
  }
  std::span<float> Span() { return {Data(), Count()}; }

  std::vector<int64_t> shape;
  Ort::Value host;
  Ort::Value gpu;
};

// Queues an asynchronous copy between a pinned and a device tensor.
void CopyAsync(Ort::Env& env, Ort::Value& source, Ort::Value& destination,
               Ort::SyncStream& stream) {
  const OrtValue* from = source;
  OrtValue* to = destination;
  Ort::ThrowOnError(Ort::GetApi().CopyTensors(env, &from, &to, stream, 1));
}

// Runs one ONNX component and reports its elapsed time.
std::vector<Ort::Value> RunComponent(
    Ort::Session& session, const Ort::RunOptions& run_options, const char* name,
    std::span<const char* const> input_names,
    std::span<const Ort::Value> inputs,
    std::span<const char* const> output_names,
    const std::function<void(const std::string&, double)>& callback) {
  const auto start = std::chrono::steady_clock::now();
  auto outputs = session.Run(run_options, input_names.data(),
                             inputs.data(), inputs.size(), output_names.data(),
                             output_names.size());
  if (callback) {
    const auto ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count();
    callback(name, ms);
  }
  return outputs;
}

// Loads tokenizer.dll from the adapter's own folder and creates a tokenizer.
std::unique_ptr<cil::tools::ITokenizer, void (*)(cil::tools::ITokenizer*)>
LoadTokenizer(HMODULE& library, const std::filesystem::path& tokenizer_dir) {
  HMODULE self = nullptr;
  wchar_t path[MAX_PATH];
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCWSTR>(&LoadTokenizer), &self) ||
      !GetModuleFileNameW(self, path, MAX_PATH))
    throw std::runtime_error("Cannot locate the WindowsML adapter folder");
  const auto dll = std::filesystem::path(path).parent_path() / "tokenizer.dll";
  library = LoadLibraryExW(dll.c_str(), nullptr,
                           LOAD_WITH_ALTERED_SEARCH_PATH);
  if (!library)
    throw std::runtime_error("Cannot load " + dll.string());
  using Create = cil::tools::ITokenizer* (*)(const char*, int*);
  using Destroy = void (*)(cil::tools::ITokenizer*);
  const auto create = reinterpret_cast<Create>(
      GetProcAddress(library, "create_tokenizer"));
  const auto destroy = reinterpret_cast<Destroy>(
      GetProcAddress(library, "destroy_tokenizer"));
  if (!create || !destroy)
    throw std::runtime_error("tokenizer.dll is missing its factory exports");
  int status = 0;
  auto* tokenizer = create(tokenizer_dir.string().c_str(), &status);
  if (!tokenizer)
    throw std::runtime_error("Cannot load the FLUX tokenizer from " +
                             tokenizer_dir.string());
  return {tokenizer, destroy};
}

// Opens one exported ONNX graph with its session options.
std::unique_ptr<Ort::Session> LoadComponent(
    Ort::Env& env, const Ort::SessionOptions& options,
    const cil::Logger& logger, const std::filesystem::path& path) {
  logger(LogLevel::kInfo,
         "Loading WindowsML FLUX ONNX component: " + path.string());
  return std::make_unique<Ort::Session>(env, path.c_str(), options);
}

}  // namespace

// Saves the bundle and execution-provider settings in BaseInference.
ImageInference::ImageInference(
    const std::string& model_path, const std::string& model_name,
    const std::string& ep_name, const std::string& deps_dir,
    const WindowsMLExecutionProviderSettings& ep_settings, cil::Logger logger)
    : BaseInference(model_path, model_name, ep_name, deps_dir, ep_settings,
                    logger, true) {}

// Uses the normal teardown path so partially initialized sessions are safe.
ImageInference::~ImageInference() { Deinit(); }

struct ImageInference::DeviceIo {
  DeviceIo(Ort::Env& env, const flux::PipelineConfig& config, int64_t batch,
           Ort::Session& transformer, Ort::Session& vae,
           Ort::SyncStream& stream, Ort::UnownedAllocator pinned,
           Ort::UnownedAllocator gpu, dx::Sampler* sampler,
           Ort::Session* text_encoder)
      : hidden(pinned, gpu,
               {batch, config.PatchCount(), config.latent_channels}),
        embeddings(pinned, gpu,
                   {batch, config.sequence_length, config.prompt_embed_dim}),
        timestep(pinned, gpu, {batch}),
        img_ids(pinned, gpu, {batch, config.PatchCount(), 4}),
        txt_ids(pinned, gpu, {batch, config.sequence_length, 4}),
        noise(pinned, gpu,
              {batch, config.PatchCount(), config.latent_channels}),
        z(pinned, gpu,
          {batch, config.latent_channels / 4,
           config.height / config.vae_scale_factor,
           config.width / config.vae_scale_factor}),
        sample(pinned, gpu, {batch, 3, config.height, config.width}),
        transformer_binding(transformer),
        vae_binding(vae) {
    transformer_binding.BindInput(
        "hidden_states", sampler ? sampler->Hidden() : hidden.gpu);
    const bool shared_embeddings = sampler && sampler->HasEmbeddings();
    transformer_binding.BindInput(
        "encoder_hidden_states",
        shared_embeddings ? sampler->Embeddings() : embeddings.gpu);
    if (shared_embeddings && text_encoder) {
      text_encoder_binding.emplace(*text_encoder);
      text_encoder_binding->BindOutput("prompt_embeds", sampler->TextEmbedding());
    }
    transformer_binding.BindInput("timestep", timestep.gpu);
    transformer_binding.BindInput("img_ids", img_ids.gpu);
    transformer_binding.BindInput("txt_ids", txt_ids.gpu);
    transformer_binding.BindOutput("noise",
                                   sampler ? sampler->Noise() : noise.gpu);
    vae_binding.BindInput("z", sampler ? sampler->Latent() : z.gpu);
    vae_binding.BindOutput(
        "sample", sampler && sampler->HasRgb() ? sampler->Sample() : sample.gpu);
    // The position ids never change: upload them once.
    const auto image_ids = flux::Repeat(flux::ImageIds(config), batch);
    const auto text_ids = flux::Repeat(flux::TextIds(config), batch);
    std::ranges::copy(image_ids, img_ids.Data());
    std::ranges::copy(text_ids, txt_ids.Data());
    CopyAsync(env, img_ids.host, img_ids.gpu, stream);
    CopyAsync(env, txt_ids.host, txt_ids.gpu, stream);
    StreamWait wait(stream);
    wait.Wait();
  }

  PinnedBuffer hidden, embeddings, timestep, img_ids, txt_ids, noise, z, sample;
  Ort::IoBinding transformer_binding;
  Ort::IoBinding vae_binding;
  std::optional<Ort::IoBinding> text_encoder_binding;
};

// Loads configuration, tokenizer, device, and the three ONNX sessions.
void ImageInference::Init(const nlohmann::json& model_config,
                          std::optional<API_IHV_DeviceID_t> device_id) {
  if (initialized_) {
    SetErrorMessage("WindowsML image inference is already initialized");
    return;
  }
  try {
    auto& env = GetOrtEnv();
    error_message_.clear();

    // Load the bundle contract before applying runtime settings.
    if (model_name_ != "flux_2_klein_4b")
      throw std::invalid_argument(
          "WindowsML image inference currently supports flux_2_klein_4b");
    config_ = flux::PipelineConfig::Load(std::filesystem::path(model_path_));
    const auto& image = model_config.at("image_generation");
    for (auto& [key, value] : std::vector<std::pair<const char*, int64_t*>>{
             {"width", &config_.width},
             {"height", &config_.height},
             {"max_sequence_length", &config_.sequence_length}}) {
      if (!image.contains(key)) continue;
      const auto requested = flux::PositiveInteger(image, key);
      if (config_.dynamic_shapes)
        *value = requested;
      else if (requested != *value)
        throw std::invalid_argument(
            std::string(key) +
            " differs from winml_config.json; export a "
            "bundle for the requested configuration");
    }
    config_.CheckShapes();

    // Build the denoising schedule once for every image in this run.
    image_count_ = static_cast<unsigned>(
        image.contains("num_images_per_prompt")
            ? flux::PositiveInteger(image, "num_images_per_prompt")
            : 1);
    steps_ = static_cast<unsigned>(
        image.contains("num_inference_steps")
            ? flux::PositiveInteger(image, "num_inference_steps")
            : 4);
    sigmas_ = config_.scheduler.Sigmas(config_.PatchCount(), steps_);
    // No seed in the config means the default of 42.
    const auto seed = image.value("seed", int64_t{-1});
    seed_ = seed < 0 ? 42 : seed;
    seeds_ = image.value("seeds", std::vector<int64_t>{});
    if (image.value("guidance_scale", 1.0) != 1.0)
      logger_(LogLevel::kWarning,
              "Distilled FLUX.2-klein ignores guidance_scale; using 1.0");

    // Tokenization stays on the CPU and is shared across generated images.
    {
      tokenizer_ = LoadTokenizer(tokenizer_library_, config_.tokenizer);
      if (!tokenizer_->HasChatTemplate())
        throw std::runtime_error("FLUX tokenizer is missing its chat template");
    }

    // Resolve the requested adapter to its WindowsML execution provider.
    const int selected = device_id.value_or(ep_settings_.GetDeviceId().value_or(0));
    if (selected < 0 || static_cast<size_t>(selected) >= winml_devices_->size())
      throw std::out_of_range("Invalid WindowsML image device_id " +
                              std::to_string(selected) +
                              "; available device count is " +
                              std::to_string(winml_devices_->size()) + ".");
    const auto& device = (*winml_devices_)[selected];
    const auto ort_device = device.ort_device.value();
    logger_(LogLevel::kInfo,
            std::format("Selected WindowsML image device {}: {} {} \"{}\".",
                        selected, device.ep, device.type, device.name));

    const std::string ep_name = ort_device.EpName();
    const bool tensorrt_rtx = ep_name.find("TensorRT") != std::string::npos;
    // CUDA graphs are always requested from the NVIDIA TensorRT RTX provider,
    // and only from it.
    if (tensorrt_rtx)
      logger_(LogLevel::kInfo, "Requesting enable_cuda_graph for " + ep_name);
    if (tensorrt_rtx) {
      compute_stream_ = ort_device.CreateSyncStream();
      if (compute_stream_.GetHandle() == nullptr)
        throw std::runtime_error("ORT sync stream handle is null");
      logger_(LogLevel::kInfo, "Created a user compute stream for " + ep_name);
      // Run asynchronously on that stream, as DIN-Deploy does.
      run_options_.SetSyncStream(compute_stream_);
      run_options_.AddConfigEntry("disable_synchronize_execution_providers",
                                  "1");
    }
    auto make_options = [&](bool fp16_heavy) {
      Ort::SessionOptions options;
      options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
      // DirectML requires sequential execution and cannot use memory patterns.
      if (ep_name == "DmlExecutionProvider") {
        options.DisableMemPattern();
        options.SetExecutionMode(ORT_SEQUENTIAL);
      }
      if (device.type != "CPU")
        options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
      // Pin the dynamic axes so every EP builds a static graph for this run.
      for (const auto& [name, size] :
           std::vector<std::pair<const char*, int64_t>>{
               {"batch", flux::kExecutionBatch},
               {"text_tokens", config_.sequence_length},
               {"image_tokens", config_.PatchCount()},
               {"latent_height", config_.height / config_.vae_scale_factor},
               {"latent_width", config_.width / config_.vae_scale_factor}})
        options.AddFreeDimensionOverrideByName(name, size);
      std::unordered_map<std::string, std::string> ep_options;
      // Same scale optimum-intel uses for FLUX, keeps FP16 activations in
      // range.
      if (fp16_heavy && ep_name == "OpenVINOExecutionProvider")
        ep_options["load_config"] =
            R"({"GPU":{"ACTIVATIONS_SCALE_FACTOR":"8.0"}})";
      // Let the TensorRT-RTX EP capture and replay CUDA graphs.
      if (tensorrt_rtx) ep_options["enable_cuda_graph"] = "1";
      if (tensorrt_rtx) {
        ep_options["user_compute_stream"] = std::to_string(
            reinterpret_cast<size_t>(compute_stream_.GetHandle()));
        ep_options["has_user_compute_stream"] = "1";
        // No auxiliary streams, like DIN-Deploy.
        ep_options["nv_length_aux_stream_array"] = "0";
      }
      options.AppendExecutionProvider_V2(env, {ort_device}, ep_options);
      return options;
    };
    // The WinML export splits FLUX into three independently run graphs.
    {
      text_encoder_ = LoadComponent(
          env, make_options(false), logger_, config_.text_encoder);
      transformer_ = LoadComponent(
          env, make_options(true), logger_, config_.transformer);
      vae_decoder_ = LoadComponent(
          env, make_options(true), logger_, config_.vae_decoder);
    }
    {
      // New bundles join the three layers inside the graph (one prompt_embeds
      // output); older ones return hidden_states_* and the host joins them.
      Ort::AllocatorWithDefaultOptions allocator;
      const size_t outputs = text_encoder_->GetOutputCount();
      const std::string first =
          outputs ? text_encoder_->GetOutputNameAllocated(0, allocator).get()
                  : std::string{};
      joined_embeddings_ = outputs == 1 && first == "prompt_embeds";
      if (joined_embeddings_ != !config_.text_encoder_output.empty())
        throw std::runtime_error(
            "winml_config.json text_encoder_output does not match the text "
            "encoder outputs");
      logger_(LogLevel::kInfo,
              joined_embeddings_
                  ? "Text encoder emits prompt_embeds directly"
                  : "Text encoder emits three hidden states joined on the CPU");
    }
    // "device_io" and "dx_aux_compute" in the EP config (both default to false)
    // switch on persistent device buffers with I/O binding and DirectX 12
    // the stages around the models. They only apply to TensorRT RTX.
    const bool want_device_io = ep_settings_.DeviceIo();
    const bool want_dx = ep_settings_.DxAuxCompute();
    if ((want_device_io || want_dx) && !tensorrt_rtx)
      logger_(LogLevel::kWarning,
              "device_io and dx_aux_compute only apply to TensorRT RTX; using "
              "CPU buffers and CPU stages");
    const bool use_device_io = tensorrt_rtx && want_device_io;
    if (tensorrt_rtx && want_dx && !use_device_io)
      logger_(LogLevel::kWarning,
              "dx_aux_compute needs device_io; using CPU stages");
    if (want_dx && use_device_io) {
      try {
        dx::SamplerParams params;
        params.batch = flux::kExecutionBatch;
        params.channels = config_.latent_channels;
        params.grid_height = config_.PatchHeight();
        params.grid_width = config_.PatchWidth();
        params.bn_mean = config_.bn_mean;
        params.with_embeddings = joined_embeddings_;
        params.sequence_length = config_.sequence_length;
        params.embed_dim = config_.prompt_embed_dim;
        params.image_height = config_.height;
        params.image_width = config_.width;
        for (size_t c = 0; c < config_.bn_variance.size(); ++c)
          params.bn_std.push_back(
              std::sqrt(config_.bn_variance[c] + config_.bn_epsilon));
        dx_sampler_ = std::make_unique<dx::Sampler>(
            ort_device, compute_stream_, params,
            [this](const std::string& m) { logger_(LogLevel::kInfo, m); });
      } catch (const std::exception& e) {
        dx_sampler_.reset();
        logger_(LogLevel::kWarning,
                std::string("DirectX auxiliary compute disabled, using CPU: ") +
                    e.what());
      }
    }
    if (use_device_io) {
      try {
        const auto device_memory =
            ort_device.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
        const auto pinned_memory =
            ort_device.GetMemoryInfo(OrtDeviceMemoryType_HOST_ACCESSIBLE);
        if (device_memory && pinned_memory) {
          const auto gpu_allocator = env.GetSharedAllocator(device_memory);
          const auto pinned_allocator = env.GetSharedAllocator(pinned_memory);
          if (gpu_allocator && pinned_allocator) {
            device_io_ = std::make_unique<DeviceIo>(
                env, config_, flux::kExecutionBatch, *transformer_,
                *vae_decoder_, compute_stream_, pinned_allocator, gpu_allocator,
                dx_sampler_.get(),
                joined_embeddings_ ? text_encoder_.get() : nullptr);
            logger_(LogLevel::kInfo,
                    "Using persistent device buffers with I/O binding for the "
                    "transformer and VAE");
          }
        }
      } catch (const std::exception& e) {
        device_io_.reset();
        logger_(LogLevel::kWarning,
                std::string("Device I/O disabled, using CPU tensors: ") +
                    e.what());
      }
    }
    if (dx_sampler_ && !device_io_) {
      dx_sampler_.reset();
      logger_(LogLevel::kWarning,
              "DirectX auxiliary compute needs device I/O; using CPU");
    }
    logger_(LogLevel::kInfo,
            std::string("Auxiliary compute: ") +
                (dx_sampler_ ? "DirectX 12" : "CPU"));
    initialized_ = true;
    logger_(LogLevel::kInfo,
            std::format("WindowsML ONNX FLUX.2-klein {}: {}x{}, {} steps, {} "
                        "images, execution batch {}",
                        config_.precision, config_.width, config_.height,
                        steps_, image_count_, flux::kExecutionBatch));
  } catch (const std::exception& e) {
    Deinit();
    SetErrorMessage(std::string("WindowsML FLUX initialization failed: ") +
                    e.what());
  }
}

// Resets per-run output while keeping the loaded sessions warm.
void ImageInference::Prepare() {
  output_.clear();
  if (!initialized_) {
    SetErrorMessage("WindowsML FLUX Prepare called before initialization");
    return;
  }
  error_message_.clear();
}

// Runs prompt encoding, denoising, and VAE decoding for each image.
void ImageInference::Run(
    const std::string& prompt_json,
    std::function<void(unsigned, unsigned)> step_callback,
    std::function<void(const std::string&, double)> module_callback) {
  output_.clear();
  if (!initialized_) {
    SetErrorMessage("WindowsML FLUX Run called before initialization");
    return;
  }
  error_message_.clear();
  try {
    // Format and tokenize the prompt exactly once.
    const auto input = nlohmann::json::parse(prompt_json);
    const auto prompt = input.at("prompt").get<std::string>();
    if (!input.value("negative_prompt", std::string{}).empty())
      logger_(LogLevel::kWarning,
              "Distilled FLUX.2-klein does not use negative prompts");
    // Match the chat formatting used when the model was trained.
    const auto messages =
        nlohmann::json::array({{{"role", "user"}, {"content", prompt}}});
    const auto formatted =
        tokenizer_->ApplyChatTemplate(messages.dump(), true, false);
    if (formatted.empty())
      throw std::runtime_error("FLUX chat template returned empty text");
    const auto encoded = tokenizer_->Encode({formatted});
    if (!encoded)
      throw std::runtime_error("FLUX tokenization failed: " + encoded.error());
    if (encoded.value().size() != 1 || encoded.value().front().empty())
      throw std::runtime_error("FLUX tokenizer returned no prompt tokens");
    if (encoded.value().front().size() >
        static_cast<size_t>(config_.sequence_length))
      logger_(LogLevel::kWarning,
              "FLUX prompt is truncated to the exported sequence length");

    // Prepare one-image inputs. The prompt embedding is reused for every image.
    constexpr auto batch = flux::kExecutionBatch;
    auto tokens = flux::PadTokens(encoded.value().front(), config_);
    const std::vector<int64_t> token_shape{1, config_.sequence_length};
    const std::vector<int64_t> embedding_shape{batch, config_.sequence_length,
                                               config_.prompt_embed_dim};
    const std::vector<int64_t> latent_shape{batch, config_.PatchCount(),
                                            config_.latent_channels};
    const std::array<const char*, 2> encoder_names{"input_ids",
                                                   "attention_mask"};
    const std::array<Ort::Value, 2> encoder_inputs{
        Tensor(tokens.ids, token_shape), Tensor(tokens.mask, token_shape)};

    const auto timed = [&](const char* name, const auto& work) {
      const auto start = std::chrono::steady_clock::now();
      work();
      if (module_callback)
        module_callback(name, std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - start)
                                  .count());
    };

    // The text encoder runs once; each one-image invocation reuses its output.
    std::vector<float> embeddings;
    std::vector<Ort::Value> text_outputs;
    std::span<const float> joined;
    bool embeddings_on_device = false;
    if (!joined_embeddings_) {
      const std::array<const char*, 3> names{
          "hidden_states_9", "hidden_states_18", "hidden_states_27"};
      auto outputs = RunComponent(*text_encoder_, run_options_, "text_encoder",
                                  encoder_names, encoder_inputs, names,
                                  module_callback);
      const std::vector<int64_t> layer_shape{1, config_.sequence_length,
                                             config_.prompt_embed_dim / 3};
      // FLUX consumes three text encoder layers joined along the feature axis.
      embeddings = flux::ConcatenateHiddenStates(
          {OutputFloats(outputs[0], layer_shape, "text_encoder"),
           OutputFloats(outputs[1], layer_shape, "text_encoder"),
           OutputFloats(outputs[2], layer_shape, "text_encoder")},
          config_);
    } else if (dx_sampler_) {
      // prompt_embeds goes straight into a shared D3D12 buffer.
      auto& io = *device_io_;
      io.text_encoder_binding->ClearBoundInputs();
      io.text_encoder_binding->BindInput("input_ids", encoder_inputs[0]);
      io.text_encoder_binding->BindInput("attention_mask", encoder_inputs[1]);
      uint64_t text_done = 0;
      timed("text_encoder", [&] {
        text_encoder_->Run(run_options_, *io.text_encoder_binding);
        text_done = dx_sampler_->SignalOrt();
        dx_sampler_->WaitHost(text_done);
      });
      dx_sampler_->CopyEmbeddings(text_done);
      embeddings_on_device = true;
    } else {
      const std::array<const char*, 1> names{"prompt_embeds"};
      text_outputs = RunComponent(*text_encoder_, run_options_, "text_encoder",
                                  encoder_names, encoder_inputs, names,
                                  module_callback);
      const std::vector<int64_t> embeds_shape{1, config_.sequence_length,
                                              config_.prompt_embed_dim};
      joined = OutputFloats(text_outputs[0], embeds_shape, "text_encoder");
      if (!device_io_) embeddings.assign(joined.begin(), joined.end());
    }
    if (device_io_ && !embeddings_on_device) {
      auto& io = *device_io_;
      if (joined_embeddings_) {
        std::ranges::copy(joined, io.embeddings.Data());
      } else {
        std::ranges::copy(embeddings, io.embeddings.Data());
      }
      CopyAsync(GetOrtEnv(), io.embeddings.host, io.embeddings.gpu,
                compute_stream_);
    }

    auto image_ids =
        device_io_ ? std::vector<float>{} : flux::ImageIds(config_);
    auto text_ids = device_io_ ? std::vector<float>{} : flux::TextIds(config_);
    output_.reserve(config_.ImageBytes() * image_count_);
    for (unsigned image = 0; image < image_count_; ++image) {
      const auto seed =
          static_cast<uint32_t>(flux::SeedForImage(seeds_, seed_, image));
      logger_(LogLevel::kInfo,
              std::format("FLUX image {} seed: {}", image, seed));
      auto latents = flux::InitialLatents(config_, batch, seed);
      if (dx_sampler_) dx_sampler_->UploadLatents(latents);

      for (unsigned step = 0; step < steps_; ++step) {
        if (dx_sampler_) {
          auto& io = *device_io_;
          auto& env = GetOrtEnv();
          std::ranges::fill(io.timestep.Span(),
                            flux::NormalizedTimestep(sigmas_[step]));
          uint64_t transformer_done = 0;
          timed("transformer", [&] {
            CopyAsync(env, io.timestep.host, io.timestep.gpu, compute_stream_);
            transformer_->Run(run_options_, io.transformer_binding);
            transformer_done = dx_sampler_->SignalOrt();
            dx_sampler_->WaitHost(transformer_done);
          });
          {
            dx_sampler_->WaitHost(dx_sampler_->Euler(
                sigmas_[step], sigmas_[step + 1], transformer_done));
          }
          if (step_callback) step_callback(step + 1, GetTotalSteps());
          continue;
        }
        if (device_io_) {
          auto& io = *device_io_;
          auto& env = GetOrtEnv();
          std::ranges::copy(latents, io.hidden.Data());
          std::ranges::fill(io.timestep.Span(),
                            flux::NormalizedTimestep(sigmas_[step]));
          timed("transformer", [&] {
            CopyAsync(env, io.hidden.host, io.hidden.gpu, compute_stream_);
            CopyAsync(env, io.timestep.host, io.timestep.gpu, compute_stream_);
            transformer_->Run(run_options_, io.transformer_binding);
            CopyAsync(env, io.noise.gpu, io.noise.host, compute_stream_);
            StreamWait wait(compute_stream_);
            wait.Wait();
          });
          {
            flux::EulerStep(latents,
                            CheckedFloats(io.noise.Span(), "transformer"),
                            sigmas_[step], sigmas_[step + 1]);
          }
          if (step_callback) step_callback(step + 1, GetTotalSteps());
          continue;
        }
        std::vector<float> timestep(batch,
                                    flux::NormalizedTimestep(sigmas_[step]));
        const std::array<const char*, 5> names{
            "hidden_states", "encoder_hidden_states", "timestep", "img_ids",
            "txt_ids"};
        const std::array<const char*, 1> output_names{"noise"};
        const std::array<Ort::Value, 5> inputs{
            Tensor(latents, latent_shape), Tensor(embeddings, embedding_shape),
            Tensor(timestep, {batch}),
            Tensor(image_ids, {batch, config_.PatchCount(), 4}),
            Tensor(text_ids, {batch, config_.sequence_length, 4})};
        auto prediction =
            RunComponent(*transformer_, run_options_, "transformer", names,
                         inputs, output_names, module_callback);
        {
          flux::EulerStep(
              latents,
              OutputFloats(prediction.front(), latent_shape, "transformer"),
              sigmas_[step], sigmas_[step + 1]);
        }
        if (step_callback) step_callback(step + 1, GetTotalSteps());
      }

      // Unpack and decode this image before starting the next one.
      std::vector<float> unpacked;
      if (dx_sampler_) {
        dx_sampler_->WaitHost(dx_sampler_->Postprocess());
      } else {
        unpacked = flux::UnpackVaeLatents(latents, config_);
      }
      std::vector<Ort::Value> image_tensor;
      std::span<const float> pixels;
      // With dx_aux_compute the VAE output stays on the GPU and a shader makes
      // the RGB bytes.
      const bool rgb_on_gpu = dx_sampler_ && dx_sampler_->HasRgb();
      if (device_io_) {
        auto& io = *device_io_;
        auto& env = GetOrtEnv();
        if (!dx_sampler_) std::ranges::copy(unpacked, io.z.Data());
        uint64_t vae_done = 0;
        timed("vae_decoder", [&] {
          if (!dx_sampler_)
            CopyAsync(env, io.z.host, io.z.gpu, compute_stream_);
          vae_decoder_->Run(run_options_, io.vae_binding);
          if (rgb_on_gpu) {
            vae_done = dx_sampler_->SignalOrt();
            dx_sampler_->WaitHost(vae_done);
          } else {
            CopyAsync(env, io.sample.gpu, io.sample.host, compute_stream_);
            StreamWait wait(compute_stream_);
            wait.Wait();
          }
        });
        if (rgb_on_gpu) {
          dx_sampler_->WaitHost(dx_sampler_->ConvertRgb(vae_done));
          dx_sampler_->ReadRgb(output_);
        } else {
          pixels = CheckedFloats(io.sample.Span(), "vae_decoder");
        }
      } else {
        const std::array<const char*, 1> names{"z"};
        const std::array<const char*, 1> output_names{"sample"};
        const std::array<Ort::Value, 1> inputs{
            Tensor(unpacked, {batch, config_.latent_channels / 4,
                              config_.height / config_.vae_scale_factor,
                              config_.width / config_.vae_scale_factor})};
        image_tensor =
            RunComponent(*vae_decoder_, run_options_, "vae_decoder", names,
                         inputs, output_names, module_callback);
        pixels = OutputFloats(image_tensor.front(),
                              {batch, 3, config_.height, config_.width},
                              "vae_decoder");
      }

      // Keep each image in prompt order in the shared output buffer.
      if (!rgb_on_gpu) {
        flux::AppendRgb(pixels, output_);
      }
    }
    if (output_.size() != config_.ImageBytes() * image_count_)
      throw std::runtime_error(
          "FLUX generated an unexpected number of image bytes");
  } catch (const std::exception& e) {
    output_.clear();
    SetErrorMessage(std::string("WindowsML FLUX generation failed: ") +
                    e.what());
  }
}

// Each image reports its denoising steps separately.
unsigned ImageInference::GetTotalSteps() const { return steps_; }

// Releases sessions, tokenizer data, and per-run buffers.
void ImageInference::Deinit() {
  initialized_ = false;
  device_io_.reset();
  vae_decoder_.reset();
  transformer_.reset();
  text_encoder_.reset();
  dx_sampler_.reset();
  run_options_ = Ort::RunOptions{};
  compute_stream_ = Ort::SyncStream{nullptr};
  tokenizer_.reset();
  if (tokenizer_library_) FreeLibrary(tokenizer_library_);
  tokenizer_library_ = nullptr;
  sigmas_.clear();
  seeds_.clear();
  steps_ = 0;
  output_.clear();
  error_message_.clear();
}

}  // namespace cil::IHV::infer

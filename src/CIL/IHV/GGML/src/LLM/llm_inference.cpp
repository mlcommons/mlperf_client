#include "llm_inference.h"
#include "draft_path.h"
#include "speculative_limits.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include "common.h"
#include "speculative.h"

#include "ggml-backend.h"
#include "llama.h"
#include "llama-ext.h"
#include "mtmd-helper.h"
#include "mtmd.h"

namespace cil {
namespace IHV {
namespace infer {

LLMInference::LLMInference(
    const std::string& model_path, const std::string& model_name,
    const GGMLBasedExecutionProviderSettings& ep_settings, Logger logger,
    const std::string& mmproj_path)
    : BaseInferenceCommon(model_path, model_name, logger),
      ep_settings_(ep_settings),
      config_(logger),
      model_(nullptr),
      context_(nullptr),
      mmproj_path_(mmproj_path),
      mtmd_ctx_(nullptr),
      gpu_layers_deduction_in_progress_(false) {
  device_type_ = "CPU";
  if (ep_settings.GetDeviceType() != "CPU" && llama_supports_gpu_offload())
    device_type_ = "GPU";

  static auto logging_function = [](ggml_log_level level, const char* text,
                                    void* user_data) {
    auto llm_inference = static_cast<LLMInference*>(user_data);
    Logger logger = llm_inference->GetLogger();
    if (level == ggml_log_level::GGML_LOG_LEVEL_ERROR)
      logger(llm_inference->GPULayersDeductionIsInProgress()
                 ? LogLevel::kWarning
                 : LogLevel::kError,
             text);
  };
  llama_log_set(logging_function, this);

  // mtmd (including the CLIP loader) has a separate logger that defaults to
  // stderr. Route its diagnostics through the per-model benchmark log instead.
  // The IHV logging API has no debug level, so routine diagnostics use info.
  mtmd_helper_log_set([](ggml_log_level level, const char* text,
                         void* user_data) {
    auto* inference = static_cast<LLMInference*>(user_data);
    const auto severity = level == GGML_LOG_LEVEL_ERROR ? LogLevel::kError
                        : level == GGML_LOG_LEVEL_WARN ? LogLevel::kWarning
                                                       : LogLevel::kInfo;
    inference->GetLogger()(severity, text);
  }, this);

  llama_backend_init();

  llama_numa_init(GGML_NUMA_STRATEGY_DISABLED);

  InitGGMLDevicesList(ep_settings_.GetDeviceVendor(), device_type_ == "CPU");
}

const API_IHV_DeviceList_t* const LLMInference::EnumerateDevices() {
  if (nullptr != device_list_) return device_list_.get();

  API_IHV_DeviceList_t* dl = AllocateDeviceList(devices_.size());

  dl->count = devices_.size();
  for (int i = 0; i < devices_.size(); i++) {
    dl->device_info_data[i].device_id = i;
    std::strncpy(dl->device_info_data[i].device_name,
                 devices_[i].second.c_str(),
                 API_IHV_MAX_DEVICE_NAME_LENGTH - 1);
    dl->device_info_data[i].device_name[API_IHV_MAX_DEVICE_NAME_LENGTH - 1] =
        '\0';
  }
  device_list_.reset(dl);

  return device_list_.get();
}

void LLMInference::Init(const nlohmann::json& model_config) {
  bool loaded = config_.LoadFromJson(model_config);
  if (!loaded) {
    error_message_ = "Failed to load model configuration";
    logger_(LogLevel::kError, error_message_);
    return;
  }
  if (ep_settings_.UseSpeculation() && config_.search.method != cil::infer::SearchMethod::kGreedy) {
    error_message_ = "Speculative decoding requires the shared search.method=greedy";
    return;
  }

  int initial_gpu_layers =
      device_type_ == "GPU" ? ep_settings_.GetGPULayers().value_or(999) : 0;

  gpu_layers_deduction_in_progress_ = true;

  auto device_id = ep_settings_.GetDeviceId().value_or(0);
  if (device_id < 0 || device_id >= devices_.size()) {
    error_message_ = "Unknown device Id: " + std::to_string(device_id);
    logger_(LogLevel::kError, error_message_);
  }
  // Try to load the model and context with the specified gpu_layers
  if (LoadModelAndContext(initial_gpu_layers, device_id)) {
    gpu_layers_deduction_in_progress_ = false;
    if (InitProjector()) InitDraft();
    return;
  }

  // If initial load failed and gpu_layers > 0, attempt fallback with fewer
  // layers
  logger_(LogLevel::kWarning,
          "Initial GPU model or context load failed. Trying fallback...");

  // Load the model with 0 GPU layers to retrieve the total number of layers
  llama_model_params model_params = llama_model_default_params();
  model_params.n_gpu_layers = 0;
  model_params.main_gpu = 0;
  model_params.load_mode = ep_settings_.GetNoMmap().value_or(false)
                               ? LLAMA_LOAD_MODE_NONE
                               : LLAMA_LOAD_MODE_AUTO;
  if (ep_settings_.GetNoMmap().value_or(false))
    logger_(LogLevel::kInfo, "Not using mmap!");
  model_ = llama_model_load_from_file(model_path_.c_str(), model_params);
  if (!model_) {
    error_message_ = "Failed to load the model";
    logger_(LogLevel::kError, error_message_);
    return;
  }

  int total_layers = llama_model_n_layer(model_);
  llama_model_free(model_);
  model_ = nullptr;

  // Perform binary search to find the maximum number of GPU layers that fit in
  // memory
  int low = 1, high = total_layers, best = 0;
  while (low <= high) {
    int mid = (low + high) / 2;
    if (LoadModelAndContext(mid, device_id)) {
      llama_free(context_);
      llama_model_free(model_);
      context_ = nullptr;
      model_ = nullptr;
      best = mid;
      low = mid + 1;
    } else {
      high = mid - 1;
    }
  }

  gpu_layers_deduction_in_progress_ = false;

  // Apply a safety margin to avoid crashes during inference
  best = std::max(best - 2, 0);

  if (!LoadModelAndContext(best, device_id)) {
    error_message_ = "Failed to load the model after multiple attempts";
    logger_(LogLevel::kError, error_message_);

    return;
  }

  logger_(LogLevel::kInfo, "Successfully loaded model with " +
                               std::to_string(best) + " GPU layers");

  if (InitProjector()) InitDraft();
}

bool LLMInference::InitDraft() {
  if (!ep_settings_.UseSpeculation()) return true;
  std::filesystem::path path;
  if (ep_settings_.UseDFlash()) {
    try {
      path = ResolveDraftPath(ep_settings_.GetDraftModel(), model_path_);
    } catch (const std::exception& error) {
      error_message_ = error.what();
      return false;
    }
    logger_(LogLevel::kInfo, "Resolved speculative draft model: " + path.string());
  } else if (llama_model_n_layer_nextn(model_) == 0) {
    error_message_ = "Integrated MTP requires a target GGUF containing nextn/MTP layers";
    return false;
  }
  common_params params;
  params.model.path = model_path_;
  params.n_ctx = config_.context_length;
  params.n_batch = llama_n_batch(context_);
  params.n_ubatch = llama_n_ubatch(context_);
  params.n_parallel = 1;
  params.flash_attn_type = ep_settings_.GetFa().value_or(false)
      ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
  params.load_mode = ep_settings_.GetNoMmap().value_or(false)
      ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_AUTO;
  params.speculative.types = {ep_settings_.UseMTP()
      ? COMMON_SPECULATIVE_TYPE_DRAFT_MTP : COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH};
  params.speculative.draft.mparams.path = path.string();
  params.speculative.draft.n_max = ep_settings_.GetDraftMax();
  params.speculative.draft.n_gpu_layers = device_type_ == "GPU"
      ? ep_settings_.GetGPULayers().value_or(999) : 0;
  params.speculative.draft.devices = {devices_[ep_settings_.GetDeviceId().value_or(0)].first, nullptr};
  params.speculative.draft.backend_sampling = ep_settings_.GetDraftBackendSampling();
  auto draft_params = common_base_params_to_speculative(params);
  auto init = common_speculative_init_from_params(draft_params, model_, context_);
  // Integrated MTP borrows the target model; init->model() is null.
  if (!init || !init->context() ||
      (ep_settings_.UseDFlash() &&
       llama_model_target_layer_ids_n(llama_get_model(init->context())) == 0)) {
    error_message_ = "Failed to initialize a compatible speculative draft context";
    return false;
  }
  params.speculative.draft.ctx_tgt = context_;
  params.speculative.draft.ctx_dft = init->context();
  if (common_context_can_seq_rm(context_) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
      common_context_can_seq_rm(context_) == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
    error_message_ = "Speculative decoding requires target partial sequence rollback support";
    return false;
  }
  spec_ = common_speculative_init(params.speculative, 1);
  if (!spec_) {
    error_message_ = "Failed to initialize speculation";
    return false;
  }
  draft_init_ = init.release();
  logger_(LogLevel::kInfo, (ep_settings_.UseMTP()
      ? std::string("MTP enabled: draft=<integrated target MTP layers>")
      : "DFlash enabled: draft=" + path.string()) +
      ", max=" + std::to_string(common_speculative_n_max(spec_)) +
      ", draft_backend_sampling=" + std::to_string(ep_settings_.GetDraftBackendSampling()));
  return true;
}

bool LLMInference::InitProjector() {
  if (mmproj_path_.empty()) return true;

  mtmd_context_params params = mtmd_context_params_default();
  params.use_gpu = device_type_ == "GPU";
  params.print_timings = false;
  params.n_threads = llama_n_threads(context_);

  mtmd_ctx_ = mtmd_init_from_file(mmproj_path_.c_str(), model_, params);
  if (!mtmd_ctx_) {
    error_message_ = "Failed to load the multimodal projector: " + mmproj_path_;
    logger_(LogLevel::kError, error_message_);
    return false;
  }

  logger_(LogLevel::kInfo, "Loaded multimodal projector: " + mmproj_path_);
  return true;
}

bool LLMInference::GPULayersDeductionIsInProgress() const {
  return gpu_layers_deduction_in_progress_;
}

void LLMInference::InitGGMLDevicesList(const std::string& vendor,
                                       bool type_cpu) {
  const size_t n = ggml_backend_dev_count();
  devices_.clear();
  devices_.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    auto dev = ggml_backend_dev_get(i);
    if (!dev) continue;

    const auto type = ggml_backend_dev_type(dev);
    if ((type_cpu && type != GGML_BACKEND_DEVICE_TYPE_CPU) ||
        (!type_cpu && type != GGML_BACKEND_DEVICE_TYPE_GPU &&
         type != GGML_BACKEND_DEVICE_TYPE_IGPU))
      continue;

    const char* desc = ggml_backend_dev_description(dev);
    if (!desc) continue;

    if (!vendor.empty() &&
        std::string_view(desc).find(vendor) == std::string_view::npos)
      continue;

    devices_.emplace_back(dev, desc);
  }
}

bool LLMInference::LoadModelAndContext(int gpu_layers, int device_id) {
  llama_model_params model_params = llama_model_default_params();
  model_params.main_gpu = 0;

  // Allocate a NULL-terminated list (1 device + terminator)
  ggml_backend_dev_t device_list[2] = {devices_[device_id].first, nullptr};

  model_params.devices = device_list;
  model_params.n_gpu_layers = gpu_layers;
  model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
  // The integrated draft context borrows the target; nextn tensors are
  // otherwise skipped by llama.cpp even when present in GGUF metadata.
  model_params.load_mtp = ep_settings_.UseMTP();
  model_params.load_mode = ep_settings_.GetNoMmap().value_or(false)
      ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_AUTO;
  model_ = llama_model_load_from_file(model_path_.c_str(), model_params);
  if (!model_) return false;

  llama_context_params ctx_params = llama_context_default_params();
  ctx_params.n_ctx = config_.context_length;
  ctx_params.n_batch =
      ep_settings_.GetBatchSize().value_or(config_.search.max_total_length - config_.search.max_length);
  if (ep_settings_.GetUbatchSize()) ctx_params.n_ubatch = *ep_settings_.GetUbatchSize();
  if (ep_settings_.UseSpeculation()) {
    if (ctx_params.n_batch < static_cast<uint32_t>(ep_settings_.GetDraftMax() + 1) ||
        ctx_params.n_ubatch < static_cast<uint32_t>(ep_settings_.GetDraftMax() + 1)) {
      llama_model_free(model_);
      model_ = nullptr;
      return false;
    }
    ctx_params.n_rs_seq = ep_settings_.GetDraftMax();
    ctx_params.n_outputs_max = ep_settings_.GetDraftMax() + 1;
    ctx_params.n_outputs_max_per_seq = ep_settings_.GetDraftMax() + 1;
  }

  ctx_params.flash_attn_type = ep_settings_.GetFa().value_or(false)
                                   ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                   : LLAMA_FLASH_ATTN_TYPE_DISABLED;
  if (ep_settings_.GetFa().value_or(false))
    logger_(LogLevel::kInfo, "Using Flash attention!");
  context_ = llama_init_from_model(model_, ctx_params);
  if (!context_) {
    llama_model_free(model_);
    model_ = nullptr;
    return false;
  }

  logger_(LogLevel::kInfo, "llama.cpp effective context=" + std::to_string(llama_n_ctx(context_)) +
      ", batch=" + std::to_string(llama_n_batch(context_)) +
      ", ubatch=" + std::to_string(llama_n_ubatch(context_)) +
      ", gpu_layers=" + std::to_string(gpu_layers) +
      ", load_mode=" + llama_load_mode_name(model_params.load_mode));
  return true;
}

bool LLMInference::EvalImage(const API_IHV_Image_t& image, int n_batch,
                             int32_t& n_past) {
  if (!mtmd_ctx_) {
    error_message_ = "img2txt input received but no projector is loaded";
    logger_(LogLevel::kError, error_message_);
    return false;
  }

  mtmd::bitmap bitmap(image.width, image.height, image.data);

  const char* marker = mtmd_default_marker();
  mtmd_input_text text{marker, std::strlen(marker), /*add_special=*/false,
                       /*parse_special=*/true};

  mtmd::input_chunks chunks(mtmd_input_chunks_init());
  const mtmd_bitmap* bitmaps[] = {bitmap.ptr.get()};
  if (mtmd_tokenize(mtmd_ctx_, chunks.ptr.get(), &text, bitmaps, 1) != 0) {
    error_message_ = "Failed to tokenize the image for the vision encoder";
    logger_(LogLevel::kError, error_message_);
    return false;
  }

  const mtmd_input_chunk* image_chunk = nullptr;
  for (size_t i = 0; i < chunks.size(); ++i) {
    if (mtmd_input_chunk_get_type(chunks[i]) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
      image_chunk = chunks[i];
      break;
    }
  }
  if (!image_chunk) {
    error_message_ = "The projector produced no image chunk";
    logger_(LogLevel::kError, error_message_);
    return false;
  }

  const size_t encoded_tokens = mtmd_input_chunk_get_n_tokens(image_chunk);
  if (encoded_tokens != image.token_count) {
    error_message_ = "Vision encoder produced " +
                     std::to_string(encoded_tokens) +
                     " embeddings but the harness reserved " +
                     std::to_string(image.token_count) + " placeholder tokens";
    logger_(LogLevel::kError, error_message_);
    return false;
  }

  const auto encode_start = std::chrono::high_resolution_clock::now();
  if (mtmd_encode_chunk(mtmd_ctx_, image_chunk) != 0) {
    error_message_ = "Failed to run the vision encoder";
    logger_(LogLevel::kError, error_message_);
    return false;
  }
  LogTime("Vision encoding took ", encode_start,
          std::chrono::high_resolution_clock::now());

  llama_pos new_n_past = n_past;
  auto post_decode = [](const mtmd_helper_embd_batch* b, void* data) -> int32_t {
    auto* self = static_cast<LLMInference*>(data);
    if (!self->spec_) return 0;
    common_batch batch(self->context_);
    for (int32_t i = 0; i < b->n_tokens; ++i) {
      llama_pos pos[GGML_MROPE_SECTIONS] = {};
      for (int32_t j = 0; j < b->n_pos; ++j) pos[j] = b->pos[j * b->n_tokens + i];
      batch.add_embd({b->embd + static_cast<size_t>(i) * b->n_embd, 1,
                     static_cast<size_t>(b->n_embd)}, pos, b->seq_id, false);
    }
    return common_speculative_process(self->spec_, batch) ? 0 : 1;
  };
  if (mtmd_helper_decode_image_chunk(
          mtmd_ctx_, context_, image_chunk, mtmd_get_output_embd(mtmd_ctx_),
          n_past, /*seq_id=*/0, n_batch, &new_n_past, post_decode, this) != 0) {
    error_message_ = "Failed to decode the image embeddings";
    logger_(LogLevel::kError, error_message_);
    return false;
  }
  n_past = new_n_past;

  return true;
}

void LLMInference::Run(const std::span<uint32_t const> input_data,
                       std::function<void(uint32_t)> token_callback) {
  Run(input_data, {}, token_callback);
}

void LLMInference::Run(const std::span<uint32_t const> input_data,
                       const std::span<API_IHV_Image_t const> images,
                       std::function<void(uint32_t)> token_callback) {
  start_time_ = std::chrono::high_resolution_clock::now();

  if (input_data.size() == 0) {
    error_message_ = "Input is empty, no tokens to decode";
    logger_(LogLevel::kError, error_message_);
    return;
  }

  int n_all_tokens = input_data.size() + config_.search.max_length;

  if (n_all_tokens > config_.search.max_total_length) {
    error_message_ = "Input tokens + max_length exceeds max_total_length";
    logger_(LogLevel::kError, error_message_);
    return;
  }

  // Make sure the KV cache is big enough to hold all the prompt and generated
  // tokens
  if (n_all_tokens > llama_n_ctx(context_)) {
    error_message_ = "KV cache size is too small";
    logger_(LogLevel::kError, error_message_);

    return;
  }

  if (ep_settings_.UseSpeculation()) {
    RunSpeculative(input_data, images, token_callback);
    return;
  }

  auto chain_params = llama_sampler_chain_default_params();
  auto* sampler_chain = llama_sampler_chain_init(chain_params);

  switch (config_.search.method) {
    case cil::infer::SearchMethod::kGreedy: {
      auto* greedy_sampler = llama_sampler_init_greedy();
      llama_sampler_chain_add(sampler_chain, greedy_sampler);
      break;
    }
    case cil::infer::SearchMethod::kTopK: {
      auto* top_k_sampler = llama_sampler_init_top_k(config_.search.top_k);
      llama_sampler_chain_add(sampler_chain, top_k_sampler);
      break;
    }
    case cil::infer::SearchMethod::kTopP: {
      auto* top_p_sampler = llama_sampler_init_top_p(config_.search.top_p, 1);
      llama_sampler_chain_add(sampler_chain, top_p_sampler);
      break;
    }
    default: {
      error_message_ = "Unsupported sampling method";
      logger_(LogLevel::kError, error_message_);

      return;
    }
  }

  error_message_.clear();

  if (!images.empty() &&
      images.back().token_offset + images.back().token_count >=
          input_data.size()) {
    error_message_ = "Prompt must not end on an image span";
    logger_(LogLevel::kError, error_message_);
    llama_sampler_free(sampler_chain);
    return;
  }

  llama_batch batch = llama_batch_init(input_data.size(), 0, 1);
  const int n_batch = static_cast<int>(llama_n_batch(context_));

  try {
    int32_t n_past = 0;
    int32_t idx = -1;
    bool prompt_ok = true;
    size_t cursor = 0;

    for (size_t image_idx = 0; image_idx <= images.size() && prompt_ok;
         ++image_idx) {
      const bool is_last_segment = image_idx == images.size();
      const size_t segment_end =
          is_last_segment ? input_data.size() : images[image_idx].token_offset;

      for (size_t offset = cursor; offset < segment_end;) {
        const size_t count =
            std::min(static_cast<size_t>(n_batch), segment_end - offset);
        for (size_t i = 0; i < count; i++) {
          batch.token[i] = input_data[offset + i];
          batch.pos[i] = n_past + static_cast<int32_t>(i);
          batch.n_seq_id[i] = 1;
          batch.seq_id[i][0] = 0;
          batch.logits[i] = 0;
        }
        batch.n_tokens = static_cast<int32_t>(count);

        // Only the very last prompt token needs logits.
        if (is_last_segment && offset + count == segment_end) {
          batch.logits[count - 1] = 1;
          idx = static_cast<int32_t>(count) - 1;
        }

        if (llama_decode(context_, batch) != 0) {
          error_message_ = "Failed to evaluate the prompt";
          logger_(LogLevel::kError, error_message_);
          prompt_ok = false;
          break;
        }

        n_past += static_cast<int32_t>(count);
        offset += count;
      }

      if (!prompt_ok || is_last_segment) break;

      if (!EvalImage(images[image_idx], n_batch, n_past)) {
        prompt_ok = false;
        break;
      }
      cursor = images[image_idx].token_offset + images[image_idx].token_count;
    }

    if (!prompt_ok) {
      llama_batch_free(batch);
      llama_sampler_free(sampler_chain);
      return;
    }

    auto* vocab = llama_model_get_vocab(model_);

    int n_cur = static_cast<int>(input_data.size());

    while (n_cur < n_all_tokens) {
      batch.n_tokens = 0;

      if (idx < 0) break;

      const auto new_token_id =
          llama_sampler_sample(sampler_chain, context_, idx);

      token_callback(new_token_id);

      if (!llama_vocab_is_eog(vocab, new_token_id)) {
        idx = 0;

        batch.token[0] = new_token_id;
        batch.pos[0] = n_past;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = true;

        batch.n_tokens = 1;
        n_past += 1;
      } else
        idx = -1;

      n_cur += 1;

      if (idx >= 0 && llama_decode(context_, batch) != 0) {
        error_message_ = "Failed to evaluate the batch";
        logger_(LogLevel::kError, error_message_);

        break;
      }
    }

    llama_memory_clear(llama_get_memory(context_), true);

    end_time_ = std::chrono::high_resolution_clock::now();
  } catch (const std::exception& e) {
    error_message_ = "Exception during inference: " + std::string(e.what());
    logger_(LogLevel::kError, error_message_);

  } catch (...) {
    error_message_ = "Unknown exception during inference";
    logger_(LogLevel::kError, error_message_);
  }
  // No need to free batch here as we did it in the loop
  llama_batch_free(batch);
  llama_sampler_free(sampler_chain);
}

void LLMInference::RunSpeculative(const std::span<uint32_t const> input_data,
                           const std::span<API_IHV_Image_t const> images,
                           std::function<void(uint32_t)> token_callback) {
  error_message_.clear();
  if (!spec_ || !draft_init_) {
    error_message_ = "Speculative decoding was requested but is not initialized";
    return;
  }
  auto* draft_ctx = draft_init_->context();
  auto* sampler = llama_sampler_init_greedy();
  size_t proposed = 0, accepted = 0;
  int generated = 0;
  try {
    llama_memory_clear(llama_get_memory(context_), true);
    llama_memory_clear(llama_get_memory(draft_ctx), true);
    if (!images.empty() && images.back().token_offset + images.back().token_count >= input_data.size())
      throw std::runtime_error("Prompt must not end on an image span");
    common_batch batch(context_);
    const size_t limit = input_data.size() - 1;
    // Both methods consume target features after every physical target batch.
    const size_t batch_size = std::min(llama_n_batch(context_), llama_n_ubatch(context_));
    size_t cursor = 0;
    int32_t n_past = 0;
    for (size_t image_idx = 0; image_idx <= images.size(); ++image_idx) {
      const bool last = image_idx == images.size();
      const size_t end = last ? limit : images[image_idx].token_offset;
      if (end < cursor || end > limit)
        throw std::runtime_error("Invalid image spans in speculative prompt");
      while (cursor < end) {
        batch.clear();
        const size_t count = std::min(batch_size, end - cursor);
        for (size_t i = 0; i < count; ++i)
          batch.add(input_data[cursor + i], n_past + i, 0, false);
        if (llama_process(context_, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0 || !common_speculative_process(spec_, batch))
          throw std::runtime_error("Failed to evaluate speculative prompt");
        cursor += count;
        n_past += static_cast<int32_t>(count);
      }
      if (last) break;
      if (!EvalImage(images[image_idx], static_cast<int>(batch_size), n_past))
        throw std::runtime_error(error_message_);
      cursor = images[image_idx].token_offset + images[image_idx].token_count;
    }
    llama_tokens prompt(input_data.begin(), input_data.end() - 1);
    llama_token pending = input_data.back();
    common_speculative_begin(spec_, 0, prompt);
    const auto* vocab = llama_model_get_vocab(model_);
    bool done = false;
    while (!done && generated < config_.search.max_length) {
      llama_tokens draft;
      int max_draft = std::max(0, std::min({ep_settings_.GetDraftMax(),
          config_.search.max_length - generated - 1,
          static_cast<int>(llama_n_ctx(context_)) - n_past - 1}));
      // Truncating dp.n_max alone does not limit DFlash's internal block.
      // Near the boundary, verify only the pending token instead.
      if (!DraftBlockFitsContext(static_cast<int>(llama_n_ctx(context_)) - n_past,
                                 common_speculative_n_max(spec_)))
        max_draft = 0;
      if (max_draft > 0) {
        auto& dp = common_speculative_get_draft_params(spec_, 0);
        dp.drafting = true;
        dp.n_max = max_draft;
        dp.pos0 = n_past;
        dp.id_last = pending;
        dp.prompt = &prompt;
        dp.result = &draft;
        common_speculative_draft(spec_);
      }
      if (draft.size() > static_cast<size_t>(max_draft)) draft.resize(max_draft);
      // Drafting populated provisional positions. Discard them before feeding
      // verified target features back into the draft context (as upstream does).
      if (!llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, n_past, -1))
        throw std::runtime_error("Failed to reset speculative draft before verification");
      batch.clear();
      batch.add(pending, n_past, 0, true);
      for (size_t i = 0; i < draft.size(); ++i)
        batch.add(draft[i], n_past + i + 1, 0, true);
      if (llama_process(context_, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0 || !common_speculative_process(spec_, batch))
        throw std::runtime_error("Failed to verify speculative draft");
      llama_tokens output;
      size_t matched = 0;
      for (size_t i = 0; i <= draft.size(); ++i) {
        const auto token = llama_sampler_sample(sampler, context_, static_cast<int>(i));
        output.push_back(token);
        const bool match = i < draft.size() && token == draft[i];
        if (match) ++matched;
        if (llama_vocab_is_eog(vocab, token)) { done = true; break; }
        if (!match) break;
      }
      // All but the final output token are already evaluated in the target batch.
      const size_t committed_draft = output.size() - 1;
      common_speculative_accept(spec_, 0, static_cast<uint16_t>(committed_draft));
      proposed += draft.size();
      accepted += matched;
      n_past += static_cast<int32_t>(output.size());
      if (!llama_memory_seq_rm(llama_get_memory(context_), 0, n_past, -1) ||
          !llama_memory_seq_rm(llama_get_memory(draft_ctx), 0, n_past, -1))
        throw std::runtime_error("Failed to roll back rejected speculative tokens");
      for (auto token : output) {
        prompt.push_back(pending);
        pending = token;
        token_callback(token);
        ++generated;
      }
    }
  } catch (const std::exception& e) {
    error_message_ = "Speculative inference failed: " + std::string(e.what());
    logger_(LogLevel::kError, error_message_);
  }
  llama_sampler_free(sampler);
  llama_memory_clear(llama_get_memory(context_), true);
  llama_memory_clear(llama_get_memory(draft_ctx), true);
  end_time_ = std::chrono::high_resolution_clock::now();
  logger_(LogLevel::kInfo, std::string(ep_settings_.UseMTP() ? "MTP" : "DFlash") + " generated=" + std::to_string(generated) +
      ", proposed=" + std::to_string(proposed) + ", accepted=" + std::to_string(accepted));
}

void LLMInference::Reset() {
  logger_(LogLevel::kInfo, "Execution finished, model: " + model_path_);
  LogTime("Inference time: ", start_time_, end_time_);
}

void LLMInference::Deinit() {
  if (spec_) { common_speculative_free(spec_); spec_ = nullptr; }
  delete draft_init_;
  draft_init_ = nullptr;
  if (mtmd_ctx_) {
    mtmd_free(mtmd_ctx_);
    mtmd_ctx_ = nullptr;
  }
  if (context_) {
    llama_free(context_);
    context_ = nullptr;
  }
  if (model_) {
    llama_model_free(model_);
    model_ = nullptr;
  }
  llama_backend_free();
  error_message_.clear();
}

}  // namespace infer
}  // namespace IHV
}  // namespace cil

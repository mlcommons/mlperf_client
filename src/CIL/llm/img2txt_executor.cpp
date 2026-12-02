#include "img2txt_executor.h"

#include <log4cxx/logger.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/llm/llm_config.h"
#include "llm_executor_common.h"
#include "llm_inference.h"
#include "llm_tools.h"
#include "prompt_file_reader.h"
#include "tools/imageio.h"
#include "vlm_inference.h"

namespace fs = std::filesystem;
using namespace log4cxx;
using namespace cil::infer::llm_executor_common;

namespace {

/// model_config.vision.video: one span per group of frames.
struct VideoConfig {
  std::string placeholder;
  std::string prefix;
  std::string token;
  std::string suffix;
  uint32_t tokens_per_frame = 0;
  uint32_t frames_per_span = 1;
  std::string frame_text;
};

struct VisionConfig {
  uint32_t image_width = 0;
  uint32_t image_height = 0;
  std::string placeholder;
  std::string prefix;
  std::string token;
  std::string suffix;
  uint32_t tokens_per_image = 0;
  bool inline_prompt = false;
  std::string inline_separator;
  std::optional<VideoConfig> video;
};

/// Substitutes {index} in a placeholder with the 1-based image number.
std::string FormatPlaceholder(const std::string& placeholder, size_t index) {
  const std::string key = "{index}";
  const size_t hit = placeholder.find(key);
  if (hit == std::string::npos) return placeholder;
  return placeholder.substr(0, hit) + std::to_string(index) +
         placeholder.substr(hit + key.size());
}

/// Resolves tokens_per_image / tokens_per_frame against the image size.
uint32_t ResolveTokenCount(const nlohmann::json& json, uint32_t width,
                           uint32_t height) {
  if (json.at("mode").get<std::string>() == "fixed")
    return json.at("count").get<uint32_t>();

  const uint32_t cell = json.at("patch_size").get<uint32_t>() *
                        json.at("merge_size").get<uint32_t>();
  if (cell == 0 || width % cell != 0 || height % cell != 0)
    throw std::runtime_error("image size " + std::to_string(width) + "x" +
                             std::to_string(height) +
                             " is not divisible by patch_size * merge_size (" +
                             std::to_string(cell) + ")");
  return (width / cell) * (height / cell);
}

/// Substitutes {mmss}, {seconds} and {seconds:.N} in the per-group text.
std::string FormatFrameText(const std::string& text, double timestamp_sec) {
  std::string out;
  for (size_t i = 0; i < text.size();) {
    if (text[i] != '{') {
      out += text[i++];
      continue;
    }
    const size_t close = text.find('}', i);
    if (close == std::string::npos) {
      out += text[i++];
      continue;
    }
    const std::string key = text.substr(i + 1, close - i - 1);
    std::ostringstream field;
    if (key == "mmss") {
      const int total = static_cast<int>(timestamp_sec);
      field << std::setfill('0') << std::setw(2) << (total / 60) << ":"
            << std::setfill('0') << std::setw(2) << (total % 60);
    } else if (key == "seconds") {
      field << timestamp_sec;
    } else if (key.rfind("seconds:.", 0) == 0) {
      field << std::fixed
            << std::setprecision(std::stoi(key.substr(strlen("seconds:."))))
            << timestamp_sec;
    } else {
      field << "{" << key << "}";
    }
    out += field.str();
    i = close + 1;
  }
  return out;
}

VisionConfig ParseVisionConfig(const nlohmann::json& model_config) {
  const auto& json = model_config.at("vision");

  VisionConfig vision;
  vision.image_width = json.at("image_width").get<uint32_t>();
  vision.image_height = json.at("image_height").get<uint32_t>();
  vision.placeholder = json.at("placeholder").get<std::string>();
  vision.inline_prompt =
      json.value("prompt_style", std::string{"content_parts"}) == "inline";
  vision.inline_separator = json.value("inline_separator", std::string{"\n"});

  const auto& expansion = json.at("expansion");
  vision.prefix = expansion.value("prefix", std::string{});
  vision.token = expansion.at("token").get<std::string>();
  vision.suffix = expansion.value("suffix", std::string{});

  vision.tokens_per_image = ResolveTokenCount(
      json.at("tokens_per_image"), vision.image_width, vision.image_height);

  if (json.contains("video")) {
    const auto& video_json = json.at("video");
    VideoConfig video;
    video.placeholder = video_json.at("placeholder").get<std::string>();
    const auto& video_expansion = video_json.at("expansion");
    video.prefix = video_expansion.value("prefix", std::string{});
    video.token = video_expansion.at("token").get<std::string>();
    video.suffix = video_expansion.value("suffix", std::string{});
    video.tokens_per_frame =
        ResolveTokenCount(video_json.at("tokens_per_frame"), vision.image_width,
                          vision.image_height);
    video.frames_per_span = video_json.value("frames_per_span", 1u);
    video.frame_text = video_json.value("frame_text", std::string{});
    if (video.placeholder.empty() || video.token.empty() ||
        video.tokens_per_frame == 0 || video.frames_per_span == 0)
      throw std::runtime_error("vision.video is incomplete");
    vision.video = std::move(video);
  }

  if (vision.placeholder.empty())
    throw std::runtime_error("placeholder is empty");
  if (vision.token.empty())
    throw std::runtime_error("expansion.token is empty");
  if (vision.tokens_per_image == 0)
    throw std::runtime_error("tokens_per_image resolves to 0");

  return vision;
}

/// Replaces every occurrence of @p placeholder in a single forward pass.
std::string ExpandPlaceholders(const std::string& text,
                               const std::string& placeholder,
                               const std::string& expansion,
                               size_t& out_placeholder_count) {
  std::string expanded;
  expanded.reserve(text.size());
  out_placeholder_count = 0;

  size_t pos = 0;
  while (true) {
    const size_t hit = text.find(placeholder, pos);
    if (hit == std::string::npos) break;
    expanded.append(text, pos, hit - pos);
    expanded += expansion;
    pos = hit + placeholder.size();
    ++out_placeholder_count;
  }
  expanded.append(text, pos, std::string::npos);

  return expanded;
}

/// Replaces the tags for images 1..@p count in order, in a single forward pass.
std::string ExpandIndexedPlaceholders(const std::string& text,
                                      const std::string& placeholder,
                                      size_t count,
                                      const std::string& expansion,
                                      size_t& out_placeholder_count) {
  std::string expanded;
  expanded.reserve(text.size());
  out_placeholder_count = 0;

  size_t pos = 0;
  for (size_t i = 0; i < count; ++i) {
    const std::string tag = FormatPlaceholder(placeholder, i + 1);
    const size_t hit = text.find(tag, pos);
    if (hit == std::string::npos) break;
    expanded.append(text, pos, hit - pos);
    expanded += expansion;
    pos = hit + tag.size();
    ++out_placeholder_count;
  }
  expanded.append(text, pos, std::string::npos);

  return expanded;
}

std::string BuildVideoExpansion(const VideoConfig& video,
                                const std::vector<double>& timestamps) {
  std::string span = video.prefix;
  for (uint32_t i = 0; i < video.tokens_per_frame; ++i) span += video.token;
  span += video.suffix;

  std::string expanded;
  for (size_t first = 0; first < timestamps.size();
       first += video.frames_per_span) {
    if (!video.frame_text.empty())
      expanded += FormatFrameText(video.frame_text, timestamps[first]);
    expanded += span;
  }
  return expanded;
}

/// One image or video frame as referenced by a prompt, before decoding.
struct ImageRef {
  std::string path;
  uint32_t clip_index = 0;
  uint32_t frame_index = 0;
  double timestamp_sec = 0.0;
};

std::vector<ImageRef> CollectImageRefs(const nlohmann::json& prompt) {
  std::vector<ImageRef> refs;
  if (prompt.contains("images")) {
    for (const auto& path : prompt["images"])
      refs.emplace_back(ImageRef{path.get<std::string>()});
    return refs;
  }
  if (!prompt.contains("video")) return refs;

  const auto& video = prompt.at("video");
  const double fps = video.at("fps").get<double>();
  uint32_t frame_index = 0;
  for (const auto& path : video.at("frames")) {
    refs.emplace_back(
        ImageRef{path.get<std::string>(), 0, frame_index, frame_index / fps});
    ++frame_index;
  }
  return refs;
}

/// Reads a whole file; false if it cannot be opened.
bool ReadFileBytes(const std::string& path, std::vector<uint8_t>& bytes) {
  std::ifstream file(path, std::ios::binary);
  if (!file) return false;
  bytes.assign(std::istreambuf_iterator<char>(file),
               std::istreambuf_iterator<char>());
  return true;
}

}  // namespace

namespace cil::infer {

void Img2TxtExecutor::RunScenario(EP ep, const nlohmann::json& settings) {
  auto fail = [&](const std::string& message) {
    LOG4CXX_ERROR(executor_logger_, message);
    benchmark_result_.error_message = message;
    status_ = Status::kFailed;
  };

  std::string image_io_error;
  const cil::tools::ImageIO image_io(image_io_error);
  if (!image_io_error.empty()) {
    fail("Failed to load imageio: " + image_io_error);
    return;
  }

  std::string model_file_path = fs::path(model_path_).string();

  std::unique_ptr<VLMInference> inference;
  try {
    inference = std::make_unique<VLMInference>(
        scenario_name_, model_base_name_, model_file_path, deps_dir_, ep,
        settings, library_path_, executor_logger_->getName());
  } catch (const std::exception& e) {
    benchmark_result_.error_message = e.what();
    status_ = Status::kFailed;
    return;
  }

  auto error_message = inference->GetErrorMessage();
  if (!error_message.empty()) {
    benchmark_result_.error_message = inference->GetErrorMessage(false);
    benchmark_result_.ep_error_messages = inference->GetEPErrorMessages();
    status_ = Status::kFailed;
    return;
  }

  {
    std::lock_guard<std::mutex> lock(task_description_mutex_);
    task_description_ = ep_name_ + " on " + inference->GetDeviceType() +
                        " for " + display_name_;
  }

  if (status_ == Status::kCanceled) {
    return;
  }

  status_ = Status::kRunning;

  int sessions_count = 0;
  for (const auto& path : input_paths_) {
    const int input_prompts = PromptFileReader::CountPromptsInFile(path);
    if (!is_agentic_) {
      sessions_count += (iterations_ + iterations_warmup_) * input_prompts;
    } else if (input_prompts >= 3 && input_prompts % 2 == 1) {
      sessions_count += iterations_ * (1 + (input_prompts - 1) / 2);
    }
  }
  int current_session_index = 0;

  int all_correct_predictions_count = 0;
  int all_predictions_count = 0;

  size_t all_prompt_index = 0;

  std::string last_model_config;
  bool model_initialized = false;
  bool low_tokens_count = false;

  LOG4CXX_INFO(
      executor_logger_,
      "Running " << ep_name_ << " on " << inference->GetDeviceType() << " for "
                 << display_name_ << " with " << iterations_ << " iterations."
                 << " The first iteration will be used to warm up the log.");

  const auto& required_categories = BenchmarkResult::kImg2TxtRequiredCategories;
  std::unordered_map<std::string, std::vector<PromptPerformanceResult>>
      prompt_perf_results;

  std::vector<std::vector<size_t>> skipped_prompts;
  bool has_skipped_prompts = false;
  bool has_skipped_required_prompts = false;

  /**************************************************
   * Run inference for each input file.
   *************************************************/
  for (const std::string& input_path : input_paths_) {
    if (status_ == Status::kCanceled) return;

    nlohmann::json input_json;
    {
      std::ifstream input_file(input_path);
      input_file >> input_json;
    }

    if (is_agentic_ && !input_json.value("agentic", false)) {
      fail("Agentic img2txt scenario requires \"agentic\": true in " +
           input_path);
      return;
    }

    const std::string category = input_json.contains("category")
                                     ? input_json["category"].get<std::string>()
                                     : std::string{"Unknown"};

    if (auto error = LoadPromptFiles(input_json, input_path, executor_logger_);
        !error.empty()) {
      fail(error);
      return;
    }

    std::optional<VisionConfig> vision;
    if (input_json["model_config"].contains("vision")) {
      try {
        vision = ParseVisionConfig(input_json["model_config"]);
      } catch (const std::exception& e) {
        fail("Invalid model_config.vision in " + input_path + ": " + e.what());
        return;
      }
    }

    uint32_t expansion_token_id = 0;
    uint32_t video_token_id = 0;
    if (vision) {
      std::vector<uint32_t> expansion_token_ids;
      if (!TokenizeOrFail(vision->token, expansion_token_ids,
                          /*add_special_tokens=*/false))
        return;
      if (expansion_token_ids.size() != 1) {
        fail("vision.expansion.token is not a single token: \"" +
             vision->token + "\" encodes to " +
             std::to_string(expansion_token_ids.size()) + " ids");
        return;
      }
      expansion_token_id = expansion_token_ids.front();

      if (vision->video) {
        std::vector<uint32_t> video_token_ids;
        if (!TokenizeOrFail(vision->video->token, video_token_ids,
                            /*add_special_tokens=*/false))
          return;
        if (video_token_ids.size() != 1) {
          fail("vision.video.expansion.token is not a single token: \"" +
               vision->video->token + "\" encodes to " +
               std::to_string(video_token_ids.size()) + " ids");
          return;
        }
        video_token_id = video_token_ids.front();
      }
    }

    if (!tokenizer_->HasChatTemplate()) {
      const std::string reason = tokenizer_->GetChatTemplateError();
      fail(
          "img2txt needs a tokenizer with a chat template; the image "
          "placeholders are emitted by the template" +
          (reason.empty() ? std::string{} : ". " + reason));
      return;
    }

    const std::optional<bool> file_enable_thinking =
        [&]() -> std::optional<bool> {
      if (input_json.contains("enable_thinking") &&
          input_json["enable_thinking"].is_boolean())
        return input_json["enable_thinking"].get<bool>();
      return std::nullopt;
    }();

    const std::optional<bool> file_preserve_thinking =
        [&]() -> std::optional<bool> {
      if (input_json.contains("preserve_thinking") &&
          input_json["preserve_thinking"].is_boolean())
        return input_json["preserve_thinking"].get<bool>();
      return std::nullopt;
    }();

    /**************************************************
     * Build, expand and tokenize each prompt. The tasks hold views into these.
     *************************************************/
    std::vector<PromptWithTokensPair> input_prompts_with_tokens;
    std::vector<std::vector<ImageInput>> input_prompts_images;
    std::vector<PromptWithTokensPair> vlm_tool_prompts_with_tokens;
    std::vector<std::vector<ImageInput>> vlm_tool_prompts_images;

    nlohmann::json agent_history = nlohmann::json::array();
    size_t agent_prompt_index = 0;

    for (const auto& prompt : input_json["prompts"]) {
      const fs::path base_dir = fs::path(input_path).parent_path();

      if (is_agentic_) {
        nlohmann::json agent_messages = nlohmann::json::array();
        for (const char* key : {"system", "user", "assistant", "agent"}) {
          if (!prompt.contains(key) || !prompt[key].is_string()) continue;
          const std::string role =
              std::string_view{key} == "agent" ? "assistant" : key;
          agent_messages.push_back(
              {{"role", role}, {"content", prompt[key].get<std::string>()}});
        }
        if (agent_messages.empty()) {
          fail("Agentic prompt contains no recognized role in " + input_path);
          return;
        }
        const std::string last_role = agent_messages.back()["role"];
        const bool add_gen_prompt = last_role != "assistant";
        std::optional<bool> enable_thinking = file_enable_thinking;
        if (prompt.contains("enable_thinking") &&
            prompt["enable_thinking"].is_boolean())
          enable_thinking = prompt["enable_thinking"].get<bool>();
        std::optional<bool> preserve_thinking = file_preserve_thinking;
        if (prompt.contains("preserve_thinking") &&
            prompt["preserve_thinking"].is_boolean())
          preserve_thinking = prompt["preserve_thinking"].get<bool>();

        const bool is_warmup = agent_prompt_index++ == 0;
        nlohmann::json& messages_to_render =
            is_warmup ? agent_messages : agent_history;
        if (!is_warmup)
          for (auto& message : agent_messages)
            agent_history.push_back(std::move(message));

        std::string full_agent_rendered = tokenizer_->ApplyChatTemplate(
            messages_to_render.dump(-1, ' ', false,
                                    nlohmann::json::error_handler_t::replace),
            add_gen_prompt, enable_thinking, preserve_thinking);
        bool templated = !full_agent_rendered.empty();
        if (!templated && is_warmup) {
          // Some templates (Qwen3.5 family) reject a turn without a user role.
          nlohmann::json as_user = agent_messages;
          for (auto& message : as_user)
            if (message["role"] == "system") message["role"] = "user";
          full_agent_rendered = tokenizer_->ApplyChatTemplate(
              as_user.dump(-1, ' ', false,
                           nlohmann::json::error_handler_t::replace),
              add_gen_prompt, enable_thinking, preserve_thinking);
          templated = !full_agent_rendered.empty();
        }
        if (!templated && is_warmup) {
          for (const auto& message : agent_messages)
            full_agent_rendered +=
                message["content"].get<std::string>() + "\n\n";
        }
        if (full_agent_rendered.empty()) {
          fail("Chat template produced no agent prompt in " + input_path);
          return;
        }

        std::string agent_rendered = std::move(full_agent_rendered);
        const bool recorded_reply = !is_warmup && !add_gen_prompt;
        if (recorded_reply) {
          // Tools and expected-token accounting use only this recorded reply.
          agent_rendered.clear();
          for (const char* key : {"assistant", "agent"}) {
            if (!prompt.contains(key) || !prompt[key].is_string()) continue;
            if (!agent_rendered.empty()) agent_rendered += "\n\n";
            agent_rendered += prompt[key].get<std::string>();
          }
        }
        if (!recorded_reply && agent_rendered.empty()) {
          fail("Chat template produced an empty agent turn in " + input_path);
          return;
        }
        std::vector<uint32_t> agent_tokens;
        if (!agent_rendered.empty() &&
            !TokenizeOrFail(agent_rendered, agent_tokens,
                            /*add_special_tokens=*/!templated))
          return;
        input_prompts_with_tokens.emplace_back(std::move(agent_rendered),
                                               std::move(agent_tokens));
        input_prompts_images.emplace_back();
        vlm_tool_prompts_with_tokens.emplace_back();
        vlm_tool_prompts_images.emplace_back();
        if (!prompt.contains("vlm_tool")) continue;
      }

      const nlohmann::json& vision_prompt =
          is_agentic_ ? prompt.at("vlm_tool") : prompt;

      const auto refs = CollectImageRefs(vision_prompt);
      if (!refs.empty() && !vision) {
        fail("A prompt in " + input_path +
             " has images but model_config.vision is missing");
        return;
      }

      std::vector<ImageInput> images;
      for (const auto& ref : refs) {
        const std::string full = (base_dir / ref.path).string();
        ImageInput image;
        if (std::vector<uint8_t> pixels;
            !ReadFileBytes(full, image.encoded) ||
            !image_io.LoadRGB8FromMemory(image.encoded.data(),
                                         image.encoded.size(), pixels,
                                         image.width, image.height)) {
          fail("Failed to decode image: " + full);
          return;
        }
        if (image.width != vision->image_width ||
            image.height != vision->image_height) {
          fail("Image " + full + " is " + std::to_string(image.width) + "x" +
               std::to_string(image.height) + ", expected " +
               std::to_string(vision->image_width) + "x" +
               std::to_string(vision->image_height));
          return;
        }
        image.clip_index = ref.clip_index;
        image.frame_index = ref.frame_index;
        image.timestamp_sec = ref.timestamp_sec;
        images.emplace_back(std::move(image));
      }

      nlohmann::json messages = nlohmann::json::array();
      if (vision_prompt.contains("system"))
        messages.push_back(
            {{"role", "system"},
             {"content", vision_prompt["system"].get<std::string>()}});

      const bool use_video_recipe =
          vision_prompt.contains("video") &&
          vision_prompt["video"].value("recipe", std::string{"images"}) ==
              "video";
      if (use_video_recipe && !vision->video) {
        fail("A prompt in " + input_path +
             " selects the video recipe but model_config.vision.video is "
             "missing");
        return;
      }

      if (images.empty()) {
        messages.push_back(
            {{"role", "user"},
             {"content", vision_prompt["user"].get<std::string>()}});
      } else if (vision->inline_prompt) {
        std::string user_text;
        for (size_t i = 0; i < images.size(); ++i)
          user_text += FormatPlaceholder(vision->placeholder, i + 1) +
                       vision->inline_separator;
        user_text += vision_prompt["user"].get<std::string>();
        messages.push_back({{"role", "user"}, {"content", user_text}});
      } else {
        nlohmann::json user_content = nlohmann::json::array();
        if (use_video_recipe) {
          user_content.push_back({{"type", "video"}});
        } else {
          for (size_t i = 0; i < images.size(); ++i)
            user_content.push_back({{"type", "image"}});
        }
        user_content.push_back(
            {{"type", "text"},
             {"text", vision_prompt["user"].get<std::string>()}});
        messages.push_back({{"role", "user"}, {"content", user_content}});
      }

      if (vision_prompt.contains("assistant"))
        messages.push_back(
            {{"role", "assistant"},
             {"content", vision_prompt["assistant"].get<std::string>()}});

      const std::string last_role = messages.back()["role"];
      const bool add_gen_prompt = (last_role != "assistant");

      std::optional<bool> enable_thinking = file_enable_thinking;
      if (vision_prompt.contains("enable_thinking") &&
          vision_prompt["enable_thinking"].is_boolean())
        enable_thinking = vision_prompt["enable_thinking"].get<bool>();
      std::optional<bool> preserve_thinking = file_preserve_thinking;
      if (vision_prompt.contains("preserve_thinking") &&
          vision_prompt["preserve_thinking"].is_boolean())
        preserve_thinking = vision_prompt["preserve_thinking"].get<bool>();

      std::string rendered = tokenizer_->ApplyChatTemplate(
          messages.dump(-1, ' ', false,
                        nlohmann::json::error_handler_t::replace),
          add_gen_prompt, enable_thinking, preserve_thinking);
      if (rendered.empty()) {
        fail("Chat template produced no output for a prompt in " + input_path);
        return;
      }

      std::vector<uint32_t> tokens;
      if (images.empty()) {
        if (!TokenizeOrFail(rendered, tokens, /*add_special_tokens=*/false))
          return;
      } else {
        std::string placeholder = vision->placeholder;
        std::string expansion = vision->prefix;
        for (uint32_t i = 0; i < vision->tokens_per_image; ++i)
          expansion += vision->token;
        expansion += vision->suffix;
        uint32_t span_token_id = expansion_token_id;
        uint32_t tokens_per_span = vision->tokens_per_image;
        size_t expected_placeholders = images.size();
        size_t expected_spans = images.size();

        std::vector<double> timestamps;
        if (use_video_recipe) {
          for (const auto& image : images)
            timestamps.push_back(image.timestamp_sec);
          placeholder = vision->video->placeholder;
          expansion = BuildVideoExpansion(*vision->video, timestamps);
          span_token_id = video_token_id;
          tokens_per_span = vision->video->tokens_per_frame;
          expected_placeholders = 1;
          expected_spans =
              (images.size() + vision->video->frames_per_span - 1) /
              vision->video->frames_per_span;
        }

        size_t placeholder_count = 0;
        std::string expanded;
        if (vision->inline_prompt) {
          expanded = ExpandIndexedPlaceholders(rendered, vision->placeholder,
                                               images.size(), expansion,
                                               placeholder_count);
        } else {
          expanded = ExpandPlaceholders(rendered, placeholder, expansion,
                                        placeholder_count);
        }
        if (placeholder_count != expected_placeholders) {
          fail("Chat template emitted " + std::to_string(placeholder_count) +
               " \"" + placeholder + "\" placeholders, expected " +
               std::to_string(expected_placeholders) + " in " + input_path);
          return;
        }

        if (!TokenizeOrFail(expanded, tokens, /*add_special_tokens=*/false))
          return;

        std::vector<std::pair<uint32_t, uint32_t>> spans;
        for (uint32_t i = 0; i < tokens.size();) {
          if (tokens[i] != span_token_id) {
            ++i;
            continue;
          }
          uint32_t start = i;
          while (i < tokens.size() && tokens[i] == span_token_id) ++i;
          for (; i - start > tokens_per_span; start += tokens_per_span)
            spans.emplace_back(start, tokens_per_span);
          spans.emplace_back(start, i - start);
        }

        if (spans.size() != expected_spans) {
          fail("Found " + std::to_string(spans.size()) + " token spans for " +
               std::to_string(images.size()) + " images in " + input_path +
               ", expected " + std::to_string(expected_spans));
          return;
        }
        for (size_t i = 0; i < spans.size(); ++i) {
          if (spans[i].second != tokens_per_span) {
            fail("Token span " + std::to_string(i) + " has " +
                 std::to_string(spans[i].second) + " tokens, expected " +
                 std::to_string(tokens_per_span));
            return;
          }
        }
        const uint32_t frames_per_span =
            use_video_recipe ? vision->video->frames_per_span : 1;
        for (size_t i = 0; i < images.size(); ++i) {
          const auto& span = spans[i / frames_per_span];
          images[i].token_offset = span.first;
          images[i].token_count = span.second;
        }
      }

      if (executor_logger_->isDebugEnabled()) {
        std::ostringstream ids;
        for (size_t i = 0; i < tokens.size(); ++i)
          ids << (i ? " " : "") << tokens[i];
        LOG4CXX_DEBUG(executor_logger_, "input_ids: " << ids.str());
        std::ostringstream span_text;
        for (const auto& image : images)
          span_text << "[" << image.token_offset << ", " << image.token_count
                    << "] ";
        LOG4CXX_DEBUG(executor_logger_, "image spans: " << span_text.str());
      }

      if (is_agentic_) {
        vlm_tool_prompts_with_tokens.back() =
            PromptWithTokensPair{std::move(rendered), std::move(tokens)};
        vlm_tool_prompts_images.back() = std::move(images);
      } else {
        input_prompts_with_tokens.emplace_back(std::move(rendered),
                                               std::move(tokens));
        input_prompts_images.emplace_back(std::move(images));
      }
    }

    if (input_prompts_with_tokens.empty()) {
      fail("No prompts in " + input_path);
      return;
    }

    /**************************************************
     * Create inference tasks for each prompt.
     *************************************************/
    std::vector<InferTaskList> infer_tasks_per_input;
    if (!is_agentic_) {
      infer_tasks_per_input.resize(input_prompts_with_tokens.size());
      for (size_t i = 0; i < input_prompts_with_tokens.size(); ++i) {
        for (int j = 0; j < iterations_ + iterations_warmup_; ++j) {
          auto& task = infer_tasks_per_input[i].emplace_back(
              PromptWithTokensView{input_prompts_with_tokens[i]},
              false /* run_tools */, j < iterations_warmup_ /* is_warmup */);
          task.images = input_prompts_images[i];
        }
      }
    } else {
      if (input_prompts_with_tokens.size() < 3 ||
          input_prompts_with_tokens.size() % 2 == 0) {
        fail("Invalid agentic img2txt prompt count in " + input_path +
             "; expected an odd count of at least three");
        return;
      }
      infer_tasks_per_input.resize(iterations_);
      for (size_t j = 0; j < iterations_; ++j) {
        auto& tasks = infer_tasks_per_input[j];
        tasks.emplace_back(PromptWithTokensView{input_prompts_with_tokens[0]},
                           false, true);
        for (size_t i = 0; i + 2 < input_prompts_with_tokens.size(); i += 2) {
          auto& task = tasks.emplace_back(
              i == 0 ? PromptWithTokensView{}
                     : PromptWithTokensView{input_prompts_with_tokens[i]},
              PromptWithTokensView{input_prompts_with_tokens[i + 1]},
              PromptWithTokensView{input_prompts_with_tokens[i + 2]},
              tools_execution_, false);
          if (!vlm_tool_prompts_with_tokens[i + 2].second.empty()) {
            task.vlm_tool_prompt =
                PromptWithTokensView{vlm_tool_prompts_with_tokens[i + 2]};
            task.vlm_tool_images = vlm_tool_prompts_images[i + 2];
          }
        }
      }
    }

    // Fix max total length for the model config.
    size_t max_input_tokens = 0;
    if (is_agentic_) {
      max_input_tokens = input_prompts_with_tokens.front().second.size();
      for (size_t i = 1; i + 1 < input_prompts_with_tokens.size(); i += 2)
        max_input_tokens =
            std::max(max_input_tokens, input_prompts_with_tokens[i].second.size());
      for (const auto& prompt : vlm_tool_prompts_with_tokens)
        max_input_tokens = std::max(max_input_tokens, prompt.second.size());
    } else {
      max_input_tokens = std::ranges::max(
          input_prompts_with_tokens |
          std::views::transform([](const auto& p) { return p.second.size(); }));
    }

    auto model_config_json = input_json["model_config"];
    int max_gen = model_config_json["search"].value("max_length", 1024);
    int ctx_len = cil::infer::LlmConfig::GetContextLength(model_config_json);

    const int room = ctx_len - static_cast<int>(max_input_tokens);
    max_gen = std::max(0, std::min(max_gen, room));
    if (max_gen == 0) {
      LOG4CXX_ERROR(executor_logger_,
                    "Input tokens (" << max_input_tokens
                                     << ") leave no room for generation within "
                                        "context_length ("
                                     << ctx_len << ")");
    }
    model_config_json["search"]["max_length"] = max_gen;

    const int max_total =
        std::min(static_cast<int>(max_input_tokens) + max_gen, ctx_len);
    model_config_json["search"]["max_total_length"] = max_total;
    std::string model_config = model_config_json.dump();

    const bool is_required_category =
        std::ranges::find(required_categories, category) !=
        required_categories.end();
    std::vector<size_t> skipped_prompts_for_input;
    size_t prompt_index = 0;

    for (size_t group_idx = 0; group_idx < infer_tasks_per_input.size();
         ++group_idx) {
      if (!model_initialized) {
        inference->Init(model_config);
        last_model_config = model_config;
      } else if (model_config != last_model_config || is_agentic_) {
        inference->Deinit();
        inference->Init(model_config);
        last_model_config = model_config;
      }

      error_message = inference->GetErrorMessage();
      if (!error_message.empty()) {
        benchmark_result_.error_message = inference->GetErrorMessage(false);
        benchmark_result_.ep_error_messages = inference->GetEPErrorMessages();
        status_ = Status::kFailed;
        return;
      }

      model_initialized = true;

      auto& infer_tasks = infer_tasks_per_input[group_idx];
      prompt_index = all_prompt_index;

      bool is_success = true;

      auto check_error = [&]() {
        if (const auto& infer_error_message = inference->GetErrorMessage();
            !infer_error_message.empty()) {
          benchmark_result_.error_message = inference->GetErrorMessage(false);
          benchmark_result_.ep_error_messages = inference->GetEPErrorMessages();
          is_success = false;
          return true;
        }
        return false;
      };

      size_t task_iter = 0;
      for (; task_iter < infer_tasks.size(); ++task_iter) try {
          auto& task = infer_tasks[task_iter];

          if (task.is_warmup) {
            LOG4CXX_DEBUG(executor_logger_,
                          "Prompt: " + std::string{task.user_prompt.prompt});
            LOG4CXX_DEBUG(executor_logger_, "Category: " + category);
          }

          if (status_ == Status::kCanceled) {
            LOG4CXX_DEBUG(executor_logger_, "Canceled");
            inference->Deinit();
            return;
          }

          inference->Prepare();
          if (check_error()) break;

          std::this_thread::sleep_for(inference_delay_);

          if (!is_agentic_) {
            task.result = inference->Run(task.user_prompt.tokens, task.images,
                                         &image_io, task.user_prompt.prompt);
          } else {
            // Unlike txt2txt (per-turn deltas accumulated across the session),
            // img2txt agentic user prompts are already chat-templated over the
            // whole conversation (see agent_history rendering above). Feed that
            // complete prompt/tokens each turn — do not prepend history_prompt
            // (prior raw assistant text) or accumulate across turns.
            task.result = inference->Run(task.user_prompt.tokens,
                                         task.user_prompt.prompt);
          }
          task.result.category = category;

          bool infer_error = check_error();
          inference->Reset();
          if (infer_error || check_error()) break;

          if (!task.vlm_tool_prompt.tokens.empty()) {
            LOG4CXX_DEBUG(executor_logger_, "Running nested VLM tool with "
                                                << task.vlm_tool_images.size()
                                                << " images");
            inference->Prepare();
            if (check_error()) break;
            const auto vlm_result = inference->Run(
                task.vlm_tool_prompt.tokens, task.vlm_tool_images, &image_io,
                task.vlm_tool_prompt.prompt);
            if (check_error()) {
              inference->Reset();
              break;
            }
            task.result.vlm_calls_time =
                std::chrono::duration_cast<LLMInference::MillisecDuration>(
                    vlm_result.end_time - vlm_result.start_time);
            std::string vlm_output;
            if (!DetokenizeOrFail(vlm_result.tokens, vlm_output)) {
              inference->Deinit();
              return;
            }
            LOG4CXX_INFO(executor_logger_,
                         "Nested VLM tool output: " << vlm_output);
            benchmark_result_.vlm_tool_outputs.emplace_back(vlm_output);
            LOG4CXX_DEBUG(executor_logger_,
                          "Nested VLM call time: "
                              << task.result.vlm_calls_time->count() << " ms");
            inference->Reset();
            if (check_error()) break;
          }

          if (task.run_tools) {
            LOG4CXX_DEBUG(executor_logger_, "Running conventional tools");
            const auto tool_results =
                RunTools(task.expected_output_prompt.prompt,
                         fs::path(input_path).parent_path().string(),
                         executor_logger_);
            if (const bool all_succeeded = std::ranges::all_of(
                    tool_results,
                    [](const auto& result) { return result.result.success; });
                !all_succeeded) {
              LOG4CXX_ERROR(executor_logger_, "One or more tool calls failed");
              is_success = false;
              error_message = "One or more tool calls failed";
              break;
            }
            const LLMInference::MillisecDuration conventional_tools_time =
                std::accumulate(
                    tool_results.begin(), tool_results.end(),
                    LLMInference::MillisecDuration{0},
                    [](LLMInference::MillisecDuration total,
                       const auto& result) { return total + result.duration; });
            task.result.tools_time = conventional_tools_time;
            LOG4CXX_DEBUG(executor_logger_,
                          "Conventional tools time: "
                              << conventional_tools_time.count() << " ms");
          }

          std::string decoded_output;
          if (!DetokenizeOrFail(task.result.tokens, decoded_output)) {
            inference->Deinit();
            return;
          }

          if ((!is_agentic_ && task_iter == 0) ||
              (is_agentic_ && !task.is_warmup)) {
            LOG4CXX_DEBUG(executor_logger_,
                          "Input: " + std::string{task.user_prompt.prompt});
            LOG4CXX_DEBUG(executor_logger_, "Output: " + decoded_output);
            benchmark_result_.output.emplace_back(decoded_output);
            benchmark_result_.input_prompts.emplace_back(
                std::string{task.user_prompt.prompt});
            benchmark_result_.input_categories.emplace_back(category);
            benchmark_result_.input_history.emplace_back(
                is_agentic_ ? std::string{task.history_prompt.prompt}
                            : std::string{});
          }

          ++current_session_index;
          progress_ = current_session_index * 100 / sessions_count;
        } catch (const std::exception& e) {
          LOG4CXX_ERROR(executor_logger_, "Exception during task iteration "
                                              << task_iter << ": " << e.what());
          is_success = false;
          error_message = std::string("Exception: ") + e.what();
          try {
            inference->Reset();
          } catch (...) {
          }
          break;
        }  // tasks

      LOG4CXX_INFO(executor_logger_,
                   "Validating prompt results " + std::to_string(prompt_index) +
                       "/" + std::to_string(expected_tokens_.size()));

      if (expected_tokens_.size() <= prompt_index) {
        LOG4CXX_WARN(executor_logger_, "Prompt results are not provided.");
      } else {
        const std::vector<uint32_t>& expected_output_ids =
            expected_tokens_[prompt_index];
        size_t correct_predictions_count =
            std::count_if(infer_tasks.begin(), infer_tasks.end(),
                          [&expected_output_ids](const auto& t) {
                            return t.result.tokens == expected_output_ids;
                          });

        LOG4CXX_DEBUG(
            executor_logger_,
            "Correct results: " << correct_predictions_count << "/"
                                << infer_tasks.size() << " - Verified on "
                                << expected_output_ids.size() << " tokens");

        all_correct_predictions_count += correct_predictions_count;
      }
      ++prompt_index;
      all_predictions_count += infer_tasks.size();

      bool empty_tokens = std::ranges::any_of(
          infer_tasks, [](const auto& t) { return t.result.tokens.empty(); });

      if (!empty_tokens) {
        low_tokens_count = low_tokens_count ||
                           std::ranges::any_of(infer_tasks, [](const auto& t) {
                             return !t.is_warmup && t.result.tokens.size() < 2;
                           });
      }

      all_prompt_index = prompt_index;
      SetCurrentStep(prompt_index);

      if (!is_success || empty_tokens) {
        if ((skip_failed_required_prompts_ || !is_required_category) &&
            !is_agentic_) {
          skipped_prompts_for_input.push_back(group_idx);
          has_skipped_prompts = true;
          if (is_required_category) has_skipped_required_prompts = true;
          current_session_index +=
              static_cast<int>(infer_tasks.size() - task_iter);
          progress_ = current_session_index * 100 / sessions_count;
          inference->ClearErrorMessage();
          inference->Deinit();
          inference->Init(model_config);
          continue;
        } else {
          status_ = Status::kFailed;
          if (benchmark_result_.error_message.empty()) {
            benchmark_result_.error_message =
                "There is empty output in the result.";
          }
          inference->Deinit();
          return;
        }
      }

      if (!is_agentic_) {
        const auto& aggregated_results =
            prompt_perf_results[category].emplace_back(
                infer_tasks | std::views::drop(iterations_warmup_));
        LOG4CXX_DEBUG(executor_logger_, "Prompt timing results: " +
                                            aggregated_results.ToString());
      }
    }  // groups

    if (is_agentic_ && !infer_tasks_per_input.empty()) {
      const size_t tasks_per_iteration = infer_tasks_per_input.front().size();
      for (size_t task_idx = 1; task_idx < tasks_per_iteration; ++task_idx) {
        const auto& aggregated_results =
            prompt_perf_results[category].emplace_back(
                std::ranges::views::iota(size_t{0},
                                         infer_tasks_per_input.size()) |
                std::ranges::views::transform(
                    [task_idx, &infer_tasks_per_input](
                        size_t iteration_index) -> const LLMInferTask& {
                      return infer_tasks_per_input[iteration_index][task_idx];
                    }));
        LOG4CXX_DEBUG(executor_logger_, "Agentic img2txt timing results: "
                                            << task_idx << " - "
                                            << aggregated_results.ToString());
      }
    }

    skipped_prompts.push_back(skipped_prompts_for_input);

  }  // input path

  if (model_initialized) {
    inference->Deinit();
  }

  if (status_ == Status::kRunning) {
    status_ = Status::kCompleted;
  }

  benchmark_result_.is_llm_benchmark = true;
  benchmark_result_.benchmark_success = status_ == Status::kCompleted;
  benchmark_result_.device_type = inference->GetDeviceType();

  constexpr double kMsToSecRatio = 1e3;

  CategoryPerformanceResult per_category_perf_results{};

  PromptPerformanceResult::MillisecDuration avg_duration_sum{0.0};
  size_t avg_duration_cnt{0};
  for (const auto& [result_category, perf_results] : prompt_perf_results) {
    per_category_perf_results[result_category].is_agentic = is_agentic_;
    avg_duration_sum += std::accumulate(
        perf_results.begin(), perf_results.end(),
        PromptPerformanceResult::MillisecDuration{0.0},
        [](auto a, const auto& r) { return a + r.avg_duration; });
    avg_duration_cnt += perf_results.size();

    per_category_perf_results[result_category].average_generated_tokens =
        static_cast<uint64_t>(arithmean<double>(
            perf_results.begin(), perf_results.end(),
            [](const auto& r) { return r.average_generated_tokens; }));

    per_category_perf_results[result_category].average_input_tokens =
        static_cast<uint64_t>(
            is_agentic_ && !perf_results.empty()
                ? perf_results.back().average_input_tokens
                : arithmean<double>(
                      perf_results.begin(), perf_results.end(),
                      [](const auto& r) { return r.average_input_tokens; }));

    if (!low_tokens_count) {
      per_category_perf_results[result_category].token_generation_rate =
          arithmean<double>(perf_results.begin(), perf_results.end(),
                            [](const auto& r) {
                              return kMsToSecRatio / r.avg_2nd_latency.count();
                            });
    }

    per_category_perf_results[result_category].time_to_first_token_duration =
        arithmean<double>(
            perf_results.begin(), perf_results.end(),
            [](const auto& r) { return r.avg_ttft.count() / kMsToSecRatio; });

    per_category_perf_results[result_category].average_expected_duration =
        std::accumulate(perf_results.begin(), perf_results.end(), 0.0,
                        [](double total, const auto& result) {
                          return total + result.avg_expected_duration.count() /
                                             kMsToSecRatio;
                        });
    per_category_perf_results[result_category].average_tools_duration =
        std::accumulate(perf_results.begin(), perf_results.end(), 0.0,
                        [](double total, const auto& result) {
                          return total +
                                 result.avg_tools_time.count() / kMsToSecRatio;
                        });
    per_category_perf_results[result_category].average_vlm_calls_duration =
        std::accumulate(perf_results.begin(), perf_results.end(), 0.0,
                        [](double total, const auto& result) {
                          return total + result.avg_vlm_calls_time.count() /
                                             kMsToSecRatio;
                        });
  }

  if (has_skipped_prompts)
    LOG4CXX_WARN(executor_logger_,
                 "Some prompts were skipped due to empty output.");

  bool calculate_overall_results = !required_categories.empty();
  if (!calculate_overall_results) {
    LOG4CXX_INFO(executor_logger_,
                 "No required categories for img2txt; overall performance "
                 "results will not be calculated.");
  } else if (has_skipped_required_prompts) {
    LOG4CXX_WARN(executor_logger_,
                 "Since some required prompts were skipped, overall "
                 "performance results will not be calculated.");
    calculate_overall_results = false;
  }

  CategoryPerformanceResult required_perf_results{};
  if (calculate_overall_results) {
    for (const auto& required_category : required_categories) {
      if (auto it = per_category_perf_results.find(required_category);
          it != per_category_perf_results.end()) {
        required_perf_results[it->first] = it->second;
      } else {
        calculate_overall_results = false;
        LOG4CXX_WARN(executor_logger_,
                     "Some required categories are missing. Overall "
                     "performance results will not be calculated.");
        break;
      }
    }
  }

  if (calculate_overall_results) {
    PerformanceResult overall_performance_results{};

    overall_performance_results.average_generated_tokens =
        static_cast<uint64_t>(arithmean<double>(
            required_perf_results.begin(), required_perf_results.end(),
            [](const auto& r) { return r.second.average_generated_tokens; }));
    overall_performance_results.average_input_tokens =
        static_cast<uint64_t>(arithmean<double>(
            required_perf_results.begin(), required_perf_results.end(),
            [](const auto& r) { return r.second.average_input_tokens; }));
    overall_performance_results.time_to_first_token_duration = geomean<double>(
        required_perf_results.begin(), required_perf_results.end(),
        [](const auto& r) { return r.second.time_to_first_token_duration; });
    overall_performance_results.token_generation_rate = geomean<double>(
        required_perf_results.begin(), required_perf_results.end(),
        [](const auto& r) { return r.second.token_generation_rate; });

    if (!per_category_perf_results
             .try_emplace(BenchmarkResult::kLLMOverallCategory,
                          overall_performance_results)
             .second) {
      LOG4CXX_ERROR(executor_logger_,
                    "'Overall' category already present in the list. Prompts "
                    "shall not have it.");
      status_ = Status::kFailed;
    }
  }

  benchmark_result_.duration =
      (avg_duration_sum / avg_duration_cnt).count() / kMsToSecRatio;
  benchmark_result_.performance_results = per_category_perf_results;
  benchmark_result_.results_verified =
      all_correct_predictions_count == all_predictions_count;

  benchmark_result_.skipped_prompts = std::move(skipped_prompts);
}

}  // namespace cil::infer

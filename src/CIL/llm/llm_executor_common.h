/**
 * @file llm_executor_common.h
 *
 * @brief Helpers shared by the LLM-domain executors (txt2txt, img2txt).
 */
#ifndef LLM_EXECUTOR_COMMON_H_
#define LLM_EXECUTOR_COMMON_H_

#include <log4cxx/logger.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <concepts>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "llm_inference.h"
#include "system_info_provider.h"

namespace cil::infer::llm_executor_common {

using Result = cil::infer::LLMInference::Result;
using ResultSpan = std::span<Result const>;
using ResultIter = ResultSpan::iterator;

using PromptWithTokensPair = std::pair<std::string, std::vector<uint32_t>>;

/**
 * @brief Represents a prompt and its tokens.
 * It doesn't own the containers for the prompt and the tokens.
 * User is responsible for ensuring that the containers are valid for the
 * lifetime of the PromptTokens object.
 *
 * @param prompt The prompt.
 * @param tokens The tokens.
 */
struct PromptWithTokensView {
  std::string_view prompt;
  std::span<uint32_t const> tokens;

  PromptWithTokensView() = default;

  explicit PromptWithTokensView(const PromptWithTokensPair& prompt_with_tokens)
      : prompt(prompt_with_tokens.first), tokens(prompt_with_tokens.second) {}

  PromptWithTokensView(std::string_view prompt,
                       std::span<uint32_t const> tokens)
      : prompt(prompt), tokens(tokens) {}
};

/**
 * @class LLMInferTask
 * @brief Represents a single step of the LLM inference run.
 *
 * This class represents a single step of the LLM inference run. It contains the
 * necessary information to run the inference step.
 */
struct LLMInferTask {
  PromptWithTokensView
      history_prompt;                // Prompt with history of the conversation
  PromptWithTokensView user_prompt;  // New user prompt and/or tools output
  PromptWithTokensView expected_output_prompt;  // Expected output prompt
  bool run_tools = false;
  bool is_warmup = false;
  std::span<const ImageInput> images;    // img2txt only; empty for txt2txt
  PromptWithTokensView vlm_tool_prompt;  // Optional nested agentic VLM call
  std::span<const ImageInput> vlm_tool_images;
  Result result;  // Result of the inference task

  LLMInferTask(const PromptWithTokensView& history_prompt,
               const PromptWithTokensView& user_prompt,
               const PromptWithTokensView& expected_output_prompt,
               bool run_tools, bool is_warmup)
      : history_prompt(history_prompt),
        user_prompt(user_prompt),
        expected_output_prompt(expected_output_prompt),
        run_tools(run_tools),
        is_warmup(is_warmup) {}

  LLMInferTask(const PromptWithTokensView& user_prompt, bool run_tools,
               bool is_warmup)
      : user_prompt(user_prompt), run_tools(run_tools), is_warmup(is_warmup) {}
};

using InferTaskList = std::vector<LLMInferTask>;

template <typename T = double>
struct Statistics {
  T average;
  T min;
  T max;
};

template <typename Acc = double, std::input_iterator Iter>
Acc arithmean(Iter begin, Iter end, auto Op, Acc initial = Acc{0.0}) {
  if (begin == end) {
    return Acc{0.0};
  }
  Acc sum = initial;
  size_t cnt = 0;
  for (auto it = begin; it != end; ++it) {
    sum = sum + static_cast<Acc>(Op(*it));
    ++cnt;
  }
  return sum / static_cast<Acc>(cnt);
}

template <typename Acc = double, std::input_iterator Iter>
Acc geomean(Iter begin, Iter end, auto Op) {
  if (begin == end) {
    return Acc{0.0};
  }
  Acc s = Acc{1.0};
  size_t cnt = 0;
  for (auto it = begin; it != end; ++it) {
    s = s * static_cast<Acc>(Op(*it));
    ++cnt;
  }
  Acc r = std::pow(s, 1.0 / static_cast<Acc>(cnt));
  return r;
}

struct PromptPerformanceResult {
  using MillisecDuration = cil::infer::LLMInference::MillisecDuration;
  using SecondsDuration = std::chrono::duration<double>;
  using HardwareMetricStat = Statistics<double>;

  template <std::ranges::input_range R>
    requires std::same_as<std::ranges::range_value_t<R>, LLMInferTask>
  explicit PromptPerformanceResult(R&& measured_results) {
    if (std::ranges::empty(measured_results)) return;

    total_runs_count = std::ranges::size(measured_results);

    average_input_tokens = arithmean<double>(
        std::ranges::begin(measured_results),
        std::ranges::end(measured_results),
        [](const auto& task) { return task.result.input_tokens_count; });
    average_generated_tokens = arithmean<double>(
        std::ranges::begin(measured_results),
        std::ranges::end(measured_results),
        [](const auto& task) { return task.result.tokens.size(); });

    const auto sum_tools_time = std::accumulate(
        std::ranges::begin(measured_results),
        std::ranges::end(measured_results), MillisecDuration{0},
        [](MillisecDuration l, const auto& task) {
          return l + task.result.tools_time.value_or(MillisecDuration{0});
        });
    avg_tools_time = sum_tools_time / total_runs_count;

    const auto sum_vlm_calls_time = std::accumulate(
        std::ranges::begin(measured_results),
        std::ranges::end(measured_results), MillisecDuration{0},
        [](MillisecDuration l, const auto& task) {
          return l + task.result.vlm_calls_time.value_or(MillisecDuration{0});
        });
    avg_vlm_calls_time = sum_vlm_calls_time / total_runs_count;

    const auto sum_duration = std::accumulate(
        std::ranges::begin(measured_results),
        std::ranges::end(measured_results), MillisecDuration{0},
        [](MillisecDuration l, const auto& task) {
          return l + std::chrono::duration_cast<MillisecDuration>(
                         task.result.end_time - task.result.start_time);
        });
    avg_duration = sum_duration / total_runs_count;

    // Collect Result iterators for TTFT / latency / memory helpers
    avg_ttft = GetAvgTTFT(std::ranges::begin(measured_results),
                          std::ranges::end(measured_results));
    avg_2nd_latency =
        GetAvgNthTokenLatency(std::ranges::begin(measured_results),
                              std::ranges::end(measured_results));

    const auto sum_avg_token_lat = std::accumulate(
        std::ranges::begin(measured_results),
        std::ranges::end(measured_results), MillisecDuration{0.0},
        [](MillisecDuration l, const auto& task) {
          return l + std::chrono::duration_cast<MillisecDuration>(
                         task.result.end_time - task.result.start_time) /
                         task.result.tokens.size();
        });
    avg_token_latency = sum_avg_token_lat / total_runs_count;

    const auto avg_expected_tokens = arithmean<double>(
        std::ranges::begin(measured_results),
        std::ranges::end(measured_results), [](const auto& task) {
          return static_cast<double>(task.expected_output_prompt.tokens.size());
        });

    avg_expected_duration =
        avg_expected_tokens *
            avg_2nd_latency +  // Duration for expected tokens generation
        avg_tools_time +       // Duration for tools execution
        avg_vlm_calls_time +   // Duration for nested VLM calls
        avg_ttft;              // Average TTFT for all runs

    used_physical_memory =
        GetUsedMemoryStats(std::ranges::begin(measured_results),
                           std::ranges::end(measured_results));
    total_physical_memory =
        static_cast<double>(cil::SystemInfoProvider::Instance()
                                ->GetMemoryInfo()
                                .physical_total) /
        (1024.0 * 1024.0);  // in MB
  }

  PromptPerformanceResult(const PromptPerformanceResult& o) = default;
  PromptPerformanceResult(PromptPerformanceResult&& o) = default;

  std::string ToString() const {
    std::stringstream ss;
    ss << "[ Runs: " << total_runs_count
       << ", Average input: " << average_input_tokens
       << ", Average generated: " << average_generated_tokens
       << ", AVG duration (ms) " << std::fixed << std::setprecision(3)
       << avg_duration.count() << ", AVG expected duration (ms) " << std::fixed
       << std::setprecision(3) << avg_expected_duration.count()
       << ", AVG TTFT (ms) " << std::fixed << std::setprecision(3)
       << avg_ttft.count() << ", AVG latency (ms) " << std::fixed
       << std::setprecision(3) << avg_token_latency.count()
       << ", AVG 2nd latency (ms) " << std::fixed << std::setprecision(3)
       << avg_2nd_latency.count() << " ]" << std::endl;

    ss << "[ Used Physical Memory (MB): " << used_physical_memory.average
       << ", Total Physical Memory (MB): " << total_physical_memory << " ]";

    return ss.str();
  }

  static MillisecDuration GetAvgTTFT(auto begin, auto end) {
    MillisecDuration s{0.0};
    size_t cnt = 0;
    for (auto it = begin; it != end; ++it) {
      const auto& task = *it;
      if (task.result.timestamps.size() > 0) {
        cnt++;
        s += std::chrono::duration_cast<MillisecDuration>(
            task.result.timestamps[0] - task.result.start_time);
      }
    }
    return cnt != 0 ? MillisecDuration{s / cnt} : MillisecDuration{0.0};
  }

  MillisecDuration GetAvgNthTokenLatency(auto begin, auto end,
                                         size_t offset = 0) const {
    MillisecDuration s{0.0};
    size_t cnt = 0;
    for (auto it = begin; it != end; ++it) {
      const auto& task = *it;
      if (task.result.timestamps.size() > offset + 1) {
        cnt++;
        s += std::chrono::duration_cast<MillisecDuration>(
                 task.result.end_time - task.result.timestamps[offset]) /
             (task.result.timestamps.size() - offset - 1);
      }
    }
    return cnt != 0 ? MillisecDuration{s / cnt} : MillisecDuration{0.0};
  }

  HardwareMetricStat GetUsedMemoryStats(auto begin, auto end) const {
    HardwareMetricStat stat{0.0, std::numeric_limits<double>::max(), 0.0};
    size_t count = 0;
    for (auto it = begin; it != end; ++it) {
      const auto& task = *it;
      for (const auto& [mem_info, _] : task.result.hw_info_records) {
        double used_mem = static_cast<double>(mem_info.physical_total -
                                              mem_info.physical_available) /
                          (1024.0 * 1024.0);
        stat.average += used_mem;
        stat.min = std::min(stat.min, used_mem);
        stat.max = std::max(stat.max, used_mem);
        count++;
      }
    }
    if (count > 0) {
      stat.average /= static_cast<double>(count);
    }
    return stat;
  }

  bool has_empty_output = true;
  std::string category;
  size_t total_runs_count = 0;
  double average_input_tokens = 0;
  double average_generated_tokens = 0;
  MillisecDuration avg_duration{0.0};
  MillisecDuration avg_ttft{0.0};
  MillisecDuration avg_token_latency{0.0};
  MillisecDuration avg_2nd_latency{0.0};

  // Agentic-only metrics (zero for non-agentic scenarios).
  MillisecDuration avg_expected_duration{0.0};
  MillisecDuration avg_tools_time{0.0};
  MillisecDuration avg_vlm_calls_time{0.0};

  double total_physical_memory = 0.0;
  HardwareMetricStat used_physical_memory{0.0, 0.0, 0.0};
};

/**
 * @brief When the input file sets "prompt_files": true, replaces every prompt
 * string with the contents of the file it names, relative to @p input_path.
 * @return An error naming the first file that cannot be opened, or empty.
 */
inline std::string LoadPromptFiles(nlohmann::json& input_json,
                                   const std::string& input_path,
                                   const log4cxx::LoggerPtr& logger) {
  namespace fs = std::filesystem;
  if (!input_json.value("prompt_files", false)) return {};

  const fs::path base_dir = fs::path(input_path).parent_path();
  std::string error;
  auto load_file = [&](const std::string& rel_path) {
    const fs::path full = base_dir / rel_path;
    std::ifstream f(full, std::ios::binary);
    if (!f.is_open()) {
      if (error.empty())
        error = "prompt_files: failed to open \"" +
                fs::absolute(full).string() + "\" (referenced from \"" +
                fs::absolute(input_path).string() + "\")";
      return std::string{};
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
  };

  for (auto& prompt : input_json["prompts"]) {
    if (prompt.is_string()) {
      prompt = load_file(prompt.get<std::string>());
    } else if (prompt.is_object()) {
      for (auto& [key, val] : prompt.items()) {
        if (val.is_string()) {
          val = load_file(val.get<std::string>());
        }
      }
    }
  }
  if (!error.empty()) LOG4CXX_ERROR(logger, error);
  return error;
}

}  // namespace cil::infer::llm_executor_common

#endif  // LLM_EXECUTOR_COMMON_H_

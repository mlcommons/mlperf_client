/**
 * @file img2txt_executor.h
 *
 * @brief Concrete LLM executor for the "img2txt" scenario: a batch of
 * independent prompts, each pairing one or more images (or the frames of one
 * video clip) with a user question, one completion each.
 *
 * With IsAgentic the input file is a replayed agent trace: text-only turns,
 * each rendered as the new suffix of the full conversation (the warm-up entry
 * stands alone), and an optional nested `vlm_tool` img2txt inference after an
 * assistant turn, booked as tool time.
 */
#ifndef IMG2TXT_EXECUTOR_H_
#define IMG2TXT_EXECUTOR_H_

#include "llm_executor.h"

namespace cil::infer {

class Img2TxtExecutor : public LLMExecutor {
 public:
  using LLMExecutor::LLMExecutor;

 protected:
  void RunScenario(EP ep, const nlohmann::json& settings) override;
};

}  // namespace cil::infer

#endif  // IMG2TXT_EXECUTOR_H_

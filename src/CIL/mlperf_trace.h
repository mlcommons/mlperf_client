#ifndef CIL_MLPERF_TRACE_H_
#define CIL_MLPERF_TRACE_H_

#if defined(_WIN32) && defined(MLPERF_ETW_TRACE) && MLPERF_ETW_TRACE
#include <cstdint>

namespace cil::trace {
void SessionCreateStart();
void SessionCreateStop();
void InferenceStart(uint32_t input_tokens);
void InferenceStop(uint32_t generated_tokens);
void Token(uint32_t index, uint32_t token);
}

#define MLPERF_TRACE(event, ...) ::cil::trace::event(__VA_ARGS__)
#else
#define MLPERF_TRACE(...) ((void)0)
#endif

#endif
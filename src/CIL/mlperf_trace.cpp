#include "mlperf_trace.h"

#if defined(_WIN32) && defined(MLPERF_ETW_TRACE) && MLPERF_ETW_TRACE
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winmeta.h>
#include <TraceLoggingProvider.h>

TRACELOGGING_DEFINE_PROVIDER(
    g_mlperfTraceProvider, "MLPerfClient",
    (0x7b4c9a2e, 0x3f6d, 0x4b1a, 0x9e, 0x7c, 0x2d, 0x5a, 0x8f, 0x1c, 0x4b,
     0x60));

namespace {
struct ProviderRegistration {
  ProviderRegistration() { TraceLoggingRegister(g_mlperfTraceProvider); }
  ~ProviderRegistration() { TraceLoggingUnregister(g_mlperfTraceProvider); }
} g_providerRegistration;
}

namespace cil::trace {
void SessionCreateStart() {
  TraceLoggingWrite(g_mlperfTraceProvider, "SessionCreate",
                    TraceLoggingOpcode(WINEVENT_OPCODE_START));
}

void SessionCreateStop() {
  TraceLoggingWrite(g_mlperfTraceProvider, "SessionCreate",
                    TraceLoggingOpcode(WINEVENT_OPCODE_STOP));
}

void InferenceStart(uint32_t input_tokens) {
  TraceLoggingWrite(g_mlperfTraceProvider, "Inference",
                    TraceLoggingOpcode(WINEVENT_OPCODE_START),
                    TraceLoggingUInt32(input_tokens, "input_tokens"));
}

void InferenceStop(uint32_t generated_tokens) {
  TraceLoggingWrite(g_mlperfTraceProvider, "Inference",
                    TraceLoggingOpcode(WINEVENT_OPCODE_STOP),
                    TraceLoggingUInt32(generated_tokens, "generated_tokens"));
}

void Token(uint32_t index, uint32_t token) {
  TraceLoggingWrite(g_mlperfTraceProvider, "Token",
                    TraceLoggingUInt32(index, "index"),
                    TraceLoggingUInt32(token, "token"));
}
}
#endif
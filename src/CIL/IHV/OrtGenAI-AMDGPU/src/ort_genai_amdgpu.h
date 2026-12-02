#pragma once

#include "IHV_handler_class.h"

namespace cil {
namespace IHV {

#define API_IHV_ORT_GENAI_AMDGPU "OrtGenAI-AMDGPU"
#define API_IHV_ORT_GENAI_AMDGPU_VERSION "0.0.1"

namespace infer {
class OrtGenAIAMDGPUInference;
}

DECLARE_IHV_HANDLER_BASIC_CLASS(OrtGenAIAMDGPU, infer::OrtGenAIAMDGPUInference)

}  // namespace IHV
}  // namespace cil

#ifdef __cplusplus
extern "C" {
#endif

EXPORT_API_IHV

#ifdef __cplusplus
}
#endif

#pragma once

#include <functional>
#include <string>
#include <vector>

#include "logger.h"

namespace cil {
namespace IHV {
namespace infer {

// Names of the devices QNN can run `device_type` (NPU, NPU_CPU, CPU) on.
// Empty when the HTP backend is missing or reports no hardware.
std::vector<std::string> EnumerateQnnDevices(const std::string& device_type,
                                             const cil::Logger& logger);

}  // namespace infer
}  // namespace IHV
}  // namespace cil

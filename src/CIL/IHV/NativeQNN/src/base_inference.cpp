/* Copyright (c) 2024 Qualcomm Innovation Center, Inc. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "base_inference.h"

#include <cstring>
#include <iostream>

#include "qnn_device_enumeration.h"

namespace cil {
namespace IHV {
namespace infer {

BaseInference::BaseInference(
    const std::string& model_path, const std::string& model_name,
    const NativeQnnExecutionProviderSettings& ep_settings, cil::Logger logger)
    : BaseInferenceCommon(model_path, model_name, logger),
      ep_settings_(ep_settings) {}

const API_IHV_DeviceList_t* const BaseInference::EnumerateDevices() {
  if (device_list_ != nullptr) return device_list_.get();

  const auto names =
      EnumerateQnnDevices(ep_settings_.GetDeviceType(), logger_);

  API_IHV_DeviceList_t* dl = AllocateDeviceList(names.size());
  dl->count = names.size();
  for (size_t i = 0; i < names.size(); ++i) {
    dl->device_info_data[i].device_id = static_cast<API_IHV_DeviceID_t>(i);
    std::strncpy(dl->device_info_data[i].device_name, names[i].c_str(),
                 API_IHV_MAX_DEVICE_NAME_LENGTH - 1);
    dl->device_info_data[i].device_name[API_IHV_MAX_DEVICE_NAME_LENGTH - 1] =
        '\0';
  }
  device_list_.reset(dl);
  return device_list_.get();
}

}  // namespace infer
}  // namespace IHV
}  // namespace cil

#pragma once

#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>
#undef max

namespace cil {

namespace IHV {

class WindowsMLExecutionProviderSettings {
 public:
  WindowsMLExecutionProviderSettings() = default;
  inline WindowsMLExecutionProviderSettings(const nlohmann::json& j) {
    FromJson(j);
  }
  ~WindowsMLExecutionProviderSettings() = default;

  const std::string& GetDeviceType() const { return device_type_; }
  const std::string& GetDeviceVendor() const { return device_vendor_; }
  const std::string& GetDeviceEP() const { return device_ep_; }
  const std::optional<int>& GetDeviceId() const { return device_id_; }
  std::optional<bool> GetIsAgentic() const { return is_agentic_; }
  bool SkipCatalog() const { return skip_catalog_; }
  // FLUX image path on TensorRT RTX: persistent device buffers with I/O binding,
  // and DirectX 12 compute for the stages around the models (Euler step, latent
  // post-processing, embedding copy, RGB conversion; needs device_io). Both default to false.
  bool DeviceIo() const { return device_io_; }
  bool DxAuxCompute() const { return dx_aux_compute_; }
  void FromJson(const nlohmann::json& j) { from_json(j, *this); }

  static void from_json(const nlohmann::json& j,
                        WindowsMLExecutionProviderSettings& obj) {
    if (j.contains("device_type")) j.at("device_type").get_to(obj.device_type_);
    if (j.contains("device_id")) obj.device_id_ = j.value("device_id", 0);
    if (j.contains("device_vendor"))
      obj.device_vendor_ = j.value("device_vendor", "");
    if (j.contains("device_ep")) obj.device_ep_ = j.value("device_ep", "");
    if (j.contains("IsAgentic")) obj.is_agentic_ = j.value("IsAgentic", false);
    obj.skip_catalog_ = j.value("skip_catalog", false);
    obj.device_io_ = j.value("device_io", false);
    obj.dx_aux_compute_ = j.value("dx_aux_compute", false);
  }

  static inline std::string GetDeviceType(const nlohmann::json& j) {
    std::string device_type;
    j.at("device_type").get_to(device_type);
    return device_type;
  }

 private:
  std::string device_type_;
  std::string device_vendor_;
  std::string device_ep_;
  std::optional<int> device_id_;
  std::optional<bool> is_agentic_;
  bool skip_catalog_ = false;
  bool device_io_ = false;
  bool dx_aux_compute_ = false;
};
}  // namespace IHV

}  // namespace cil
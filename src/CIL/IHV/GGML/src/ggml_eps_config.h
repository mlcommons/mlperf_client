#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <optional>
#include <stdexcept>
#undef max

namespace cil {

namespace IHV {

class GGMLBasedExecutionProviderSettings {
 public:
  GGMLBasedExecutionProviderSettings() = default;
  inline GGMLBasedExecutionProviderSettings(const nlohmann::json& j) {
    FromJson(j);
  }
  ~GGMLBasedExecutionProviderSettings() = default;

  const std::string& GetDeviceType() const { return device_type_; }

  const std::string& GetDeviceVendor() const { return device_vendor_; }

  const std::optional<size_t>& GetDeviceId() const { return device_id_; }

  const std::optional<int>& GetGPULayers() const { return gpu_layers_; }

  const std::optional<bool>& GetFa() const { return fa_; }

  const std::optional<bool>& GetNoMmap() const { return no_mmap_; }
  const std::optional<int>& GetBatchSize() const { return batch_size_; }
  const std::optional<int>& GetUbatchSize() const { return ubatch_size_; }
  bool UseDFlash() const { return spec_type_ == "draft-dflash"; }
  bool UseMTP() const { return spec_type_ == "draft-mtp"; }
  bool UseSpeculation() const { return UseDFlash() || UseMTP(); }
  const std::string& GetDraftModel() const { return spec_draft_model_; }
  int GetDraftMax() const { return spec_draft_n_max_; }
  bool GetDraftBackendSampling() const { return spec_draft_backend_sampling_; }

  void FromJson(const nlohmann::json& j) { from_json(j, *this); }

  static void from_json(const nlohmann::json& j,
                        GGMLBasedExecutionProviderSettings& obj) {
    if (j.contains("device_type")) j.at("device_type").get_to(obj.device_type_);
    if (j.contains("device_vendor"))
      j.at("device_vendor").get_to(obj.device_vendor_);
    if (j.contains("device_id")) obj.device_id_ = j.value("device_id", 0);
    if (j.contains("gpu_layers")) obj.gpu_layers_ = j.value("gpu_layers", 0);
    if (j.contains("fa")) obj.fa_ = j.value("fa", 0) == 1;
    if (j.contains("no_mmap")) obj.no_mmap_ = j.value("no_mmap", 0) == 1;
    if (j.contains("batch_size")) obj.batch_size_ = j.at("batch_size").get<int>();
    if (j.contains("ubatch_size")) obj.ubatch_size_ = j.at("ubatch_size").get<int>();
    if (obj.batch_size_.value_or(1) <= 0 || obj.ubatch_size_.value_or(1) <= 0)
      throw std::invalid_argument("batch_size and ubatch_size must be positive");
    obj.spec_type_ = j.value("spec_type", "none");
    if (obj.spec_type_ != "none" && !obj.UseSpeculation())
      throw std::invalid_argument("Supported spec_type values: none, draft-dflash, draft-mtp");
    obj.spec_draft_model_ = j.value("spec_draft_model", "");
    obj.spec_draft_n_max_ = j.value("spec_draft_n_max", obj.UseMTP() ? 2 : 7);
    obj.spec_draft_backend_sampling_ = j.value("spec_draft_backend_sampling", true);
    if (obj.UseDFlash() && (obj.spec_draft_model_.empty() ||
        obj.spec_draft_n_max_ < 1 || obj.spec_draft_n_max_ > 64))
      throw std::invalid_argument("DFlash needs spec_draft_model and spec_draft_n_max in [1,64]");
    if (obj.UseMTP() && (!obj.spec_draft_model_.empty() ||
        obj.spec_draft_n_max_ < 1 || obj.spec_draft_n_max_ > 64))
      throw std::invalid_argument("Integrated MTP requires no spec_draft_model and spec_draft_n_max in [1,64]");
  }

 private:
  std::string device_type_;
  std::string device_vendor_;
  std::optional<size_t> device_id_;
  std::optional<int> gpu_layers_;
  std::optional<bool> fa_;
  std::optional<bool> no_mmap_;
  std::optional<int> batch_size_;
  std::optional<int> ubatch_size_;
  std::string spec_type_ = "none";
  std::string spec_draft_model_;
  int spec_draft_n_max_ = 7;
  bool spec_draft_backend_sampling_ = true;
};
}  // namespace IHV

}  // namespace cil

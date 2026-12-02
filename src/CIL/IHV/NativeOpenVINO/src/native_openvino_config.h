#pragma once

#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>
#undef max

namespace cil {
namespace IHV {

class NativeOpenVINOExecutionProviderSettings {
 public:
  NativeOpenVINOExecutionProviderSettings() = default;

  inline NativeOpenVINOExecutionProviderSettings(const nlohmann::json& j) {
    FromJson(j);
  }

  ~NativeOpenVINOExecutionProviderSettings() = default;

  const std::string& GetDeviceType() const { return device_type_; }
  std::optional<size_t> GetDeviceId() const { return device_id_; }
  std::optional<bool> GetIsAgentic() const { return is_agentic_; }
  const std::optional<int>& GetNumOfThreads() const { return num_of_threads_; }
  const std::optional<int>& GetNumStreams() const { return num_streams_; }
  bool GetMtp() const { return mtp_; }
  std::optional<size_t> GetNumAssistantTokens() const {
    return num_assistant_tokens_;
  }

  void FromJson(const nlohmann::json& j) { from_json(j, *this); }

  static void from_json(const nlohmann::json& j,
                        NativeOpenVINOExecutionProviderSettings& obj) {
    if (j.contains("device_type")) {
      j.at("device_type").get_to(obj.device_type_);
    }

    if (j.contains("device_id")) {
      obj.device_id_ = j.value("device_id", 0);
    }

    if (j.contains("num_of_threads")) {
      obj.num_of_threads_ = j.value("num_of_threads", 0);
    }

    if (j.contains("num_streams")) {
      obj.num_streams_ = j.value("num_streams", 0);
    }

    if (j.contains("IsAgentic")) {
      obj.is_agentic_ = j.value("IsAgentic", false);
    }

    if (j.contains("mtp")) {
      obj.mtp_ = j.value("mtp", false);
    }

    if (j.contains("num_assistant_tokens")) {
      obj.num_assistant_tokens_ = j.value("num_assistant_tokens", size_t{0});
    }
  }

  static inline std::string GetDeviceType(const nlohmann::json& j) {
    std::string device_type;
    j.at("device_type").get_to(device_type);
    return device_type;
  }

 private:
  std::string device_type_;
  std::optional<size_t> device_id_{std::nullopt};
  std::optional<int> num_of_threads_{std::nullopt};
  std::optional<int> num_streams_{std::nullopt};
  std::optional<bool> is_agentic_{std::nullopt};
  bool mtp_ = false;
  std::optional<size_t> num_assistant_tokens_{std::nullopt};
};

}  // namespace IHV
}  // namespace cil
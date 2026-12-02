#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <string>

#include "IHV/IHV.h"
#include "utils.h"

#ifndef IHV_SUBPROCESS
#define IHV_SUBPROCESS 0
#endif

class dylib;

namespace cil {

class API_Handler {
 public:
  enum class LogLevel {
    kInfo,
    kWarning,
    kError,
    kFatal,
    kDebug,
  };

  using Logger = std::function<void(LogLevel, std::string)>;
  using DeviceListPtr = const API_IHV_DeviceList_t*;

#if IHV_SUBPROCESS
  static void SetDefaultSubprocessMode(bool enabled);
  static bool GetDefaultSubprocessMode();

  static int RunSubprocessClient(const std::string& token);
#endif

  API_Handler(const std::string& library_path, Logger logger,
              bool force_unload_ep_deps = false
#if IHV_SUBPROCESS
              ,
              std::optional<bool> use_subprocess = std::nullopt
#endif
  );
  virtual ~API_Handler();

  API_Handler(const API_Handler&) = delete;
  API_Handler& operator=(const API_Handler&) = delete;

  bool IsLoaded() const;

  bool Setup(const std::string& ep_name, const std::string& scenario_name,
             const std::string& model_base_name, const std::string& model_path,
             const std::string& deps_dir, const nlohmann::json& ep_settings,
             std::string& device_type_out);

  /// img2txt: the API_IHV_Image_Format this IHV asked for at setup.
  unsigned GetImageFormat() const { return image_format_; }
  // Enumerate available devices
  bool EnumerateDevices(DeviceListPtr& device_list);
  // Load model on specified device (or default if not provided)
  bool Init(const std::string& model_config = std::string(),
            std::optional<API_IHV_DeviceID_t> device_id = std::nullopt);
  bool Prepare();                          // Setup inference
  bool Infer(API_IHV_IO_Data_t& io_data);  // Run inference
  bool Reset();                            // Reset inference
  bool Deinit();                           // Clear loaded model
  bool Release();                          // Release the library

  static std::string CanBeLoaded(
      const std::string& library_path
#if IHV_SUBPROCESS
      ,
      std::optional<bool> use_subprocess = std::nullopt
#endif
  );

  struct DeviceInfo {
    API_IHV_DeviceID_t device_id;
    std::string device_name;
    bool supported = true;
    std::string reason;
    nlohmann::json details = nlohmann::json::object();
  };

  typedef std::vector<DeviceInfo> DeviceList;

  // Asks the IHV's optional API_IHV_QueryDeviceSupport about each device.
  // Returns std::nullopt when the export is missing or the call fails; the
  // caller then treats every device as supported.
  std::optional<DeviceList> QueryDeviceSupport(const DeviceList& devices);

  static DeviceList EnumerateDevices(
      const std::string& library_path, const std::string& ep_name,
      const std::string& scenario_name, const nlohmann::json& ep_settings,
      std::string& error, std::string& log
#if IHV_SUBPROCESS
      ,
      std::optional<bool> use_subprocess = std::nullopt
#endif
  );

  // Setup -> EnumerateDevices -> QueryDeviceSupport in a throwaway session;
  // std::nullopt when the IHV doesn't export API_IHV_QueryDeviceSupport.
  static std::optional<DeviceList> QueryDeviceSupport(
      const std::string& library_path, const std::string& ep_name,
      const std::string& scenario_name, const nlohmann::json& ep_settings,
      std::string& error, std::string& log
#if IHV_SUBPROCESS
      ,
      std::optional<bool> use_subprocess = std::nullopt
#endif
  );

  std::string GetIHVErrors() const { return ihv_errors_; }
  void ClearErrorMessage() { ihv_errors_.clear(); }

#if IHV_SUBPROCESS
  // Constructed inside the IHV subprocess for inference calls that use an IHV
  // callback. Supplies the callback handed to the IHV library and serializes
  // collected data (e.g. timestamped tokens) for the parent process. Scenario
  // modules implement a concrete adapter and register it against the IHV
  // callback type it handles, so api_handler stays decoupled from scenario
  // code.
  class CallbackAdapter {
   public:
    using Factory = std::function<std::unique_ptr<CallbackAdapter>()>;

    static void Register(API_IHV_Callback_Type callback_type, Factory factory);
    static std::unique_ptr<CallbackAdapter> Create(
        API_IHV_Callback_Type callback_type);

    virtual ~CallbackAdapter() = default;
    virtual API_IHV_Callback_t GetCallback() = 0;
    virtual void Start() = 0;
    virtual void Finish() = 0;
    virtual nlohmann::json Serialize() const = 0;
  };

  // Data serialized by the subprocess callback adapter after the last Infer().
  const nlohmann::json& GetCallbackAdapterData() const;
#endif

 private:
  static void Log(void* context, API_IHV_LogLevel level, const char* message);
  static Logger CollectingLogger(std::stringstream& ss,
                                 std::stringstream& ss_err);

  std::string library_path_;

  const struct API_IHV_Struct_t* ihv_struct_ = nullptr;
  unsigned ihv_api_version_ = 0;
  unsigned image_format_ = API_IHV_IMAGE_FORMAT_RGB8;

  Logger logger_;

  API_IHV_GetAPIVersion_func get_api_version_ = nullptr;
  API_IHV_Setup_func setup_ = nullptr;
  API_IHV_EnumerateDevices_func enumerate_devices_ = nullptr;
  API_IHV_Init_func init_ = nullptr;
  API_IHV_Prepare_func prepare_ = nullptr;
  API_IHV_Infer_func infer_ = nullptr;
  API_IHV_Reset_func reset_ = nullptr;
  API_IHV_Deinit_func deinit_ = nullptr;
  API_IHV_Release_func release_ = nullptr;
  API_IHV_QueryDeviceSupport_func query_device_support_ = nullptr;

  std::unique_ptr<dylib> library_;
  utils::LibraryPathHandle library_path_handle_;
  const bool force_unload_ep_;
  std::string library_path_directory_;

  std::string ihv_errors_;

#if IHV_SUBPROCESS
  static bool s_default_subprocess_mode_;

  class IPC;
  class Server;
  class Client;

  const bool use_subprocess_;
  std::unique_ptr<Server> subprocess_server_;

  nlohmann::json callback_adapter_data_;
#endif
};

}  // namespace cil

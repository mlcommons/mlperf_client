#include "qnn_device_enumeration.h"

#include <filesystem>
#include <format>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "HTP/QnnHtpCommon.h"
#include "HTP/QnnHtpDevice.h"
#include "QnnInterface.h"

namespace cil {
namespace IHV {
namespace infer {

namespace {

using GetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***,
                                             uint32_t*);

class SharedLibrary {
 public:
  explicit SharedLibrary(const std::filesystem::path& path) {
#ifdef _WIN32
    handle_ = LoadLibraryExW(path.c_str(), nullptr,
                             LOAD_WITH_ALTERED_SEARCH_PATH);
#else
    handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
  }
  ~SharedLibrary() {
    if (handle_ == nullptr) return;
#ifdef _WIN32
    FreeLibrary(static_cast<HMODULE>(handle_));
#else
    dlclose(handle_);
#endif
  }
  SharedLibrary(const SharedLibrary&) = delete;
  SharedLibrary& operator=(const SharedLibrary&) = delete;

  bool IsLoaded() const { return handle_ != nullptr; }

  void* Symbol(const char* name) const {
#ifdef _WIN32
    return reinterpret_cast<void*>(
        GetProcAddress(static_cast<HMODULE>(handle_), name));
#else
    return dlsym(handle_, name);
#endif
  }

 private:
  void* handle_ = nullptr;
};

std::filesystem::path ModuleDirectory() {
#ifdef _WIN32
  HMODULE module = nullptr;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCWSTR>(&ModuleDirectory),
                          &module))
    return {};
  wchar_t path[MAX_PATH];
  DWORD size = GetModuleFileNameW(module, path, MAX_PATH);
  if (size == 0 || size == MAX_PATH) return {};
  return std::filesystem::path(path).parent_path();
#else
  Dl_info info;
  if (dladdr(reinterpret_cast<void*>(&ModuleDirectory), &info) == 0 ||
      info.dli_fname == nullptr)
    return {};
  return std::filesystem::path(info.dli_fname).parent_path();
#endif
}

std::string CpuName() {
#ifdef _WIN32
  char name[256] = {};
  DWORD size = sizeof(name);
  if (RegGetValueA(HKEY_LOCAL_MACHINE,
                   "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                   "ProcessorNameString", RRF_RT_REG_SZ, nullptr, name,
                   &size) == ERROR_SUCCESS &&
      name[0] != '\0')
    return name;
#endif
  return "CPU";
}

std::string HtpDeviceName(const QnnDevice_HardwareDeviceInfo_t& device,
                          bool extension_compatible) {
  std::string name = "Qualcomm Hexagon NPU";
  const auto* ext = device.v1.deviceInfoExtension;
  if (extension_compatible && ext != nullptr &&
      ext->devType == QNN_HTP_DEVICE_TYPE_ON_CHIP &&
      ext->onChipDevice.arch != QNN_HTP_DEVICE_ARCH_NONE &&
      ext->onChipDevice.arch != QNN_HTP_DEVICE_ARCH_UNKNOWN)
    name += std::format(" (HTP v{})",
                        static_cast<int>(ext->onChipDevice.arch));
  return name;
}

std::vector<std::string> EnumerateHtpDevices(const cil::Logger& logger) {
  auto log = [&](const std::string& message) {
    logger(cil::LogLevel::kInfo, "QNN device enumeration: " + message);
  };

#ifdef _WIN32
  const char* library_name = "QnnHtp.dll";
#else
  const char* library_name = "libQnnHtp.so";
#endif
  SharedLibrary library(ModuleDirectory() / library_name);
  if (!library.IsLoaded()) {
    log(std::format("{} not available", library_name));
    return {};
  }

  auto get_providers = reinterpret_cast<GetProvidersFn>(
      library.Symbol("QnnInterface_getProviders"));
  const QnnInterface_t** providers = nullptr;
  uint32_t num_providers = 0;
  if (get_providers == nullptr ||
      get_providers(&providers, &num_providers) != QNN_SUCCESS ||
      providers == nullptr) {
    log("failed to query HTP interface providers");
    return {};
  }

  const QnnInterface_t* htp = nullptr;
  for (uint32_t i = 0; i < num_providers; ++i) {
    if (providers[i] != nullptr &&
        providers[i]->backendId == QNN_BACKEND_ID_HTP &&
        providers[i]->apiVersion.coreApiVersion.major ==
            QNN_API_VERSION_MAJOR) {
      htp = providers[i];
      break;
    }
  }
  if (htp == nullptr) {
    log("no compatible HTP interface provider");
    return {};
  }

  const auto& api = htp->QNN_INTERFACE_VER_NAME;
  if (api.deviceGetPlatformInfo == nullptr) {
    log("HTP backend does not report platform info");
    return {};
  }

  const QnnDevice_PlatformInfo_t* platform_info = nullptr;
  if (api.deviceGetPlatformInfo(nullptr, &platform_info) != QNN_SUCCESS ||
      platform_info == nullptr) {
    log("no HTP hardware found");
    return {};
  }

  const bool extension_compatible =
      htp->apiVersion.backendApiVersion.major == QNN_HTP_API_VERSION_MAJOR;
  std::vector<std::string> names;
  if (platform_info->version == QNN_DEVICE_PLATFORM_INFO_VERSION_1) {
    for (uint32_t i = 0; i < platform_info->v1.numHwDevices; ++i) {
      const auto& device = platform_info->v1.hwDevices[i];
      if (device.version != QNN_DEVICE_HARDWARE_DEVICE_INFO_VERSION_1)
        continue;
      names.push_back(HtpDeviceName(device, extension_compatible));
    }
  }

  if (api.deviceFreePlatformInfo != nullptr)
    api.deviceFreePlatformInfo(nullptr, platform_info);

  if (names.empty()) log("no HTP hardware found");
  return names;
}

}  // namespace

std::vector<std::string> EnumerateQnnDevices(const std::string& device_type,
                                             const cil::Logger& logger) {
  if (device_type == "CPU") return {CpuName()};
  return EnumerateHtpDevices(logger);
}

}  // namespace infer
}  // namespace IHV
}  // namespace cil

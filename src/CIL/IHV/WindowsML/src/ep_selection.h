#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cil::IHV {

inline std::string CanonicalWindowsMLProviderName(std::string name) {
  std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  constexpr std::string_view suffix = "executionprovider";
  if (name.ends_with(suffix)) name.resize(name.size() - suffix.size());
  if (name == "ryzenailight") return "ryzenai";
  if (name == "dml") return "directml";
  return name;
}

inline bool MatchesRequestedWindowsMLProvider(const std::wstring& name,
                                               const std::string& requested) {
  if (name.empty()) return false;
  const auto alias = CanonicalWindowsMLProviderName(
      std::filesystem::path(name).string());
  if (alias == "migraphx" || alias == "vitisai") return false;
  return requested.empty() ||
         alias == CanonicalWindowsMLProviderName(requested);
}

namespace amdgpu {

inline constexpr wchar_t kProviderName[] = L"AMDGPUExecutionProvider";
inline constexpr wchar_t kAcquisitionProviderName[] =
    L"MIGraphXExecutionProvider";
inline constexpr wchar_t kContract[] =
    L"com.microsoft.windowsmlruntime.executionprovider.3";

inline bool IsAcquisitionOnlyProvider(const std::wstring& name,
                                      const std::string& requested,
                                      bool has_amdgpu_catalog_provider) {
  return CanonicalWindowsMLProviderName(requested) == "amdgpu" &&
         !has_amdgpu_catalog_provider && name == kAcquisitionProviderName;
}

inline bool IsRuntimeProviderOption(const nlohmann::json& option) {
  return option.is_object() &&
    (option.contains("AMDGPU") ||
     option.contains("AMDGPUExecutionProvider"));
}

}  // namespace amdgpu

namespace ryzenai {

inline constexpr wchar_t kProviderName[] = L"RyzenAILightExecutionProvider";
inline constexpr wchar_t kContract[] =
    L"com.microsoft.windowsmlruntime.executionprovider.3";

inline bool IsAcquisitionOnlyProvider(const std::wstring& name,
                                      const std::string& requested,
                                      bool has_ryzenai_catalog_provider) {
  return CanonicalWindowsMLProviderName(requested) == "ryzenai" &&
         !has_ryzenai_catalog_provider &&
         name == L"VitisAIExecutionProvider";
}

inline std::wstring GetLibraryPath(
    const std::vector<std::pair<std::wstring, std::wstring>>& providers) {
  for (const auto& [name, path] : providers) {
    if (name == kProviderName) return path;
  }
  return {};
}

}  // namespace ryzenai

class WindowsMLCatalogUnavailableError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

inline bool ShouldFallbackFromCatalogReadyFailure(bool has_internet_access,
                                                  int32_t extended_error) {
  constexpr uint32_t kIllegalMethodCall = 0x8000000E;
  return !has_internet_access &&
         static_cast<uint32_t>(extended_error) == kIllegalMethodCall;
}

struct WindowsMLProviderCandidate {
  std::wstring name;
  std::filesystem::path library;
  std::string package;
  uint64_t version;
  std::wstring contract;
};

using WindowsMLProviderMap = std::map<std::wstring, WindowsMLProviderCandidate>;

inline bool IsCompatibleWindowsMLProvider(
    const WindowsMLProviderCandidate& candidate) {
  if (candidate.name == amdgpu::kAcquisitionProviderName ||
      candidate.name == L"VitisAIExecutionProvider")
    return false;
  if (candidate.name == L"OpenVINOExecutionProvider" &&
      candidate.contract ==
          L"com.microsoft.windowsmlruntime.executionprovider") {
    return true;
  }
  const auto expected =
      candidate.name == ryzenai::kProviderName
          ? ryzenai::kContract
        : candidate.name == amdgpu::kProviderName
          ? amdgpu::kContract
          : L"com.microsoft.windowsmlruntime.executionprovider.2";
  return candidate.contract == expected;
}

inline void ConsiderWindowsMLProvider(
    WindowsMLProviderMap& selected,
    const WindowsMLProviderCandidate& candidate) {
  if (!IsCompatibleWindowsMLProvider(candidate)) return;
  const auto current = selected.find(candidate.name);
  if (current == selected.end() ||
      candidate.version > current->second.version) {
    selected.insert_or_assign(candidate.name, candidate);
  }
}

template <typename Discover, typename Refresh>
WindowsMLProviderMap SelectWindowsMLProviders(
    bool installed_only, Discover discover, Refresh refresh,
    const std::function<void(const std::string&)>& warn_refresh_failure = {}) {
  WindowsMLProviderMap selected;
  const auto add_candidates = [&selected](const auto& candidates) {
    for (const auto& candidate : candidates) {
      ConsiderWindowsMLProvider(selected, candidate);
    }
  };
  add_candidates(discover());
  if (!installed_only) {
    try {
      const auto catalog_candidates = refresh();
      add_candidates(discover());
      add_candidates(catalog_candidates);
    } catch (const WindowsMLCatalogUnavailableError& error) {
      add_candidates(discover());
      if (selected.empty()) throw;
      if (warn_refresh_failure) warn_refresh_failure(error.what());
    }
  }
  return selected;
}

}  // namespace cil::IHV

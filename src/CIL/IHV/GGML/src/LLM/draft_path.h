#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>

namespace cil::IHV::infer {

// Preserve existing explicit local paths; additionally allow the filename of
// a model companion downloaded beside the target by the normal model staging.
inline std::filesystem::path ResolveDraftPath(
    const std::string& configured, const std::filesystem::path& target) {
  namespace fs = std::filesystem;
  if (configured.empty() || configured.find("://") != std::string::npos)
    throw std::runtime_error("spec_draft_model must be a local GGUF path or filename, not a URI");
  const fs::path requested(configured);
  auto existing = [](const fs::path& candidate) -> fs::path {
    std::error_code ec;
    auto absolute = fs::absolute(candidate, ec);
    if (!ec && fs::is_regular_file(absolute, ec) && !ec)
      return absolute.lexically_normal();
    return {};
  };
  if (auto path = existing(requested); !path.empty()) return path;
  if (!requested.is_absolute()) {
    if (auto path = existing(target.parent_path() / requested); !path.empty())
      return path;
  }
  throw std::runtime_error("Cannot find spec_draft_model '" + configured +
                           "' as a local file or beside target '" + target.string() + "'");
}

}  // namespace cil::IHV::infer

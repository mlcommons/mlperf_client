#pragma once

#include <string>

namespace cil::IHV::qnn {

/// Host Snapdragon SoC as reported by the OS; empty fields when not a
/// Snapdragon or not reported.
struct SnapdragonSoc {
  std::string brand;        ///< OS brand string, e.g. "Snapdragon(R) X Elite -
                            ///< X1E78100 - Qualcomm(R) Oryon(TM) CPU".
  std::string family;       ///< "X1Elite", "X1Plus", "X1", "X2Elite",
                            ///< "X2EliteExtreme", "X2Plus", ...
  std::string part_number;  ///< e.g. "X1E78100".
};

SnapdragonSoc DetectSnapdragonSoc();

/// Parses a brand string; exposed for tests.
SnapdragonSoc ParseSnapdragonSoc(const std::string& brand);

/// True when the config's `device_soc` tag names `soc`. Case, spaces, '-' and
/// '_' are ignored. A tag can name the family ("X2Elite"), a generation
/// ("X2") or a part-number prefix ("X1E78100", "X2E88"). A host that is not a
/// Snapdragon, or reports no brand string, matches every tag; a Snapdragon
/// older than the X series matches none.
bool MatchesSocTag(const std::string& tag, const SnapdragonSoc& soc);

}  // namespace cil::IHV::qnn

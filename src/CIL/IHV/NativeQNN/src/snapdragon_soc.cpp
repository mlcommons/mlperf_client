#include "snapdragon_soc.h"

#include <cctype>
#include <fstream>
#include <regex>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace cil::IHV::qnn {

namespace {

std::string Normalize(const std::string& s) {
  std::string out;
  for (unsigned char c : s)
    if (std::isalnum(c)) out.push_back(static_cast<char>(std::tolower(c)));
  return out;
}

std::string Trim(const std::string& s) {
  const auto b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return {};
  const auto e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

std::string Capitalize(std::string s) {
  for (size_t i = 0; i < s.size(); ++i)
    s[i] = static_cast<char>(i == 0 ? std::toupper(static_cast<unsigned char>(s[i]))
                                    : std::tolower(static_cast<unsigned char>(s[i])));
  return s;
}

std::string BrandString() {
#if defined(_WIN32)
  char buf[256] = {};
  DWORD size = sizeof(buf);
  if (RegGetValueA(HKEY_LOCAL_MACHINE,
                   R"(HARDWARE\DESCRIPTION\System\CentralProcessor\0)",
                   "ProcessorNameString", RRF_RT_REG_SZ, nullptr, buf,
                   &size) == ERROR_SUCCESS)
    return Trim(buf);
  return {};
#else
  std::ifstream model("/proc/device-tree/model");
  std::string line;
  if (model && std::getline(model, line, '\0') && !Trim(line).empty())
    return Trim(line);
  std::ifstream cpuinfo("/proc/cpuinfo");
  while (std::getline(cpuinfo, line)) {
    if (line.rfind("Hardware", 0) == 0 || line.rfind("model name", 0) == 0) {
      if (auto pos = line.find(':'); pos != std::string::npos)
        return Trim(line.substr(pos + 1));
    }
  }
  return {};
#endif
}

}  // namespace

SnapdragonSoc ParseSnapdragonSoc(const std::string& brand) {
  SnapdragonSoc soc;
  soc.brand = brand;
  if (Normalize(brand).find("snapdragon") == std::string::npos) return soc;

  // Part numbers: X1E78100, X1P64100, X1-26-100, X2E-88-100, and the Dev
  // Kit's X1E-00-1DE.
  static const std::regex part(
      R"((X[0-9])([EP]?)-?([0-9]{2})-?([0-9][0-9A-Z]{2}))", std::regex::icase);
  // Marketing name: "Snapdragon(R) X Elite", "Snapdragon X2 Elite Extreme".
  static const std::regex name(
      R"(Snapdragon(?:\(R\))?\s+X([0-9]?)(?:\s+(Elite|Plus))?(?:\s+(Extreme))?)",
      std::regex::icase);

  // Stays empty for a Snapdragon older than the X series (8cx, 7c, ...).
  std::string generation;
  std::string tier;
  std::smatch m;
  if (std::regex_search(brand, m, name)) {
    generation = m[1].str().empty() ? "X1" : "X" + m[1].str();
    if (m[2].matched) tier = Capitalize(m[2].str());
    if (m[3].matched) tier += "Extreme";
  }
  if (std::regex_search(brand, m, part)) {
    generation = "X" + m[1].str().substr(1);
    const std::string letter =
        m[2].str().empty() ? "" : std::string(1, static_cast<char>(std::toupper(
                                                     static_cast<unsigned char>(m[2].str()[0]))));
    std::string suffix = m[4].str();
    for (auto& c : suffix)
      c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    soc.part_number = generation + letter + m[3].str() + suffix;
    if (tier.empty() && !letter.empty()) tier = letter == "E" ? "Elite" : "Plus";
  }
  if (!generation.empty()) soc.family = generation + tier;
  return soc;
}

SnapdragonSoc DetectSnapdragonSoc() { return ParseSnapdragonSoc(BrandString()); }

bool MatchesSocTag(const std::string& tag, const SnapdragonSoc& soc) {
  const std::string t = Normalize(tag);
  if (t.empty()) return true;
  // Not a Snapdragon, or no brand string: fail open. A Snapdragon older than
  // the X series cannot run a model built for any tagged SoC.
  if (soc.family.empty() && soc.part_number.empty())
    return Normalize(soc.brand).find("snapdragon") == std::string::npos;
  const std::string family = Normalize(soc.family);
  const std::string part = Normalize(soc.part_number);
  if (t == family) return true;
  if (t.size() >= 3 && !part.empty() && part.rfind(t, 0) == 0) return true;
  // A generation ("X2") or a tier prefix ("X2Elite" for X2 Elite Extreme):
  // the family starts with it and the next character does not extend a number.
  return family.rfind(t, 0) == 0 && family.size() > t.size() &&
         !std::isdigit(static_cast<unsigned char>(family[t.size()]));
}

}  // namespace cil::IHV::qnn

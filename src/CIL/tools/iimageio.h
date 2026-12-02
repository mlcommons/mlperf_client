#ifndef CIL_TOOLS_IIMAGEIO_H_
#define CIL_TOOLS_IIMAGEIO_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cil::tools {

class IImageIO {
 public:
  virtual ~IImageIO() = default;

  virtual bool SavePNG(const std::string& path, const uint8_t* data,
                       uint32_t width, uint32_t height,
                       uint32_t channels = 3) const = 0;

  virtual bool SaveJPG(const std::string& path, const uint8_t* data,
                       uint32_t width, uint32_t height,
                       uint32_t channels = 3, int quality = 95) const = 0;

  virtual bool SaveBMP(const std::string& path, const uint8_t* data,
                       uint32_t width, uint32_t height,
                       uint32_t channels = 3) const = 0;

  virtual bool LoadRGB8(const std::string& path, std::vector<uint8_t>& out,
                        uint32_t& width, uint32_t& height) const = 0;

  virtual bool EncodePNG(const uint8_t* data, uint32_t width, uint32_t height,
                         uint32_t channels,
                         std::vector<uint8_t>& out) const = 0;

  virtual bool LoadRGB8FromMemory(const uint8_t* data, size_t size,
                                  std::vector<uint8_t>& out, uint32_t& width,
                                  uint32_t& height) const = 0;
};

}  // namespace cil::tools

#endif  // CIL_TOOLS_IIMAGEIO_H_

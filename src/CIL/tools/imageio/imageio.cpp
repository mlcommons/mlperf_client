#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#include "imageio.h"

#include <climits>

#include "stb_image.h"
#include "stb_image_write.h"

#ifdef _WIN32
#ifdef IMAGEIO_BUILDING
#define IMAGEIO_API __declspec(dllexport)
#else
#define IMAGEIO_API __declspec(dllimport)
#endif
#else
#define IMAGEIO_API __attribute__((visibility("default")))
#endif

namespace cil::tools {

namespace {
constexpr uint64_t kMaxDecodedPixels = 64'000'000;
}  // namespace

std::unique_ptr<ImageIO> ImageIO::Create(std::string& error) {
  return std::unique_ptr<ImageIO>(new ImageIO());
}

ImageIO::~ImageIO() = default;

bool ImageIO::SavePNG(const std::string& path, const uint8_t* data,
                      uint32_t width, uint32_t height,
                      uint32_t channels) const {
  if (!data || width == 0 || height == 0) return false;
  int stride = static_cast<int>(width * channels);
  return stbi_write_png(path.c_str(), static_cast<int>(width),
                        static_cast<int>(height), static_cast<int>(channels),
                        data, stride) != 0;
}

bool ImageIO::SaveJPG(const std::string& path, const uint8_t* data,
                      uint32_t width, uint32_t height, uint32_t channels,
                      int quality) const {
  if (!data || width == 0 || height == 0) return false;
  return stbi_write_jpg(path.c_str(), static_cast<int>(width),
                        static_cast<int>(height), static_cast<int>(channels),
                        data, quality) != 0;
}

bool ImageIO::SaveBMP(const std::string& path, const uint8_t* data,
                      uint32_t width, uint32_t height,
                      uint32_t channels) const {
  if (!data || width == 0 || height == 0) return false;
  return stbi_write_bmp(path.c_str(), static_cast<int>(width),
                        static_cast<int>(height), static_cast<int>(channels),
                        data) != 0;
}

bool ImageIO::LoadRGB8(const std::string& path, std::vector<uint8_t>& out,
                       uint32_t& width, uint32_t& height) const {
  int w = 0, h = 0, c = 0;
  stbi_uc* pixels = stbi_load(path.c_str(), &w, &h, &c, 3);
  if (!pixels) return false;

  out.assign(pixels, pixels + static_cast<size_t>(w) * h * 3);
  width = static_cast<uint32_t>(w);
  height = static_cast<uint32_t>(h);
  stbi_image_free(pixels);
  return true;
}

namespace {
void AppendPngBytes(void* context, void* data, int size) {
  auto* out = static_cast<std::vector<uint8_t>*>(context);
  const auto* bytes = static_cast<const uint8_t*>(data);
  out->insert(out->end(), bytes, bytes + size);
}
}  // namespace

bool ImageIO::EncodePNG(const uint8_t* data, uint32_t width, uint32_t height,
                        uint32_t channels, std::vector<uint8_t>& out) const {
  if (!data || width == 0 || height == 0) return false;
  out.clear();
  const int stride = static_cast<int>(width * channels);
  return stbi_write_png_to_func(AppendPngBytes, &out, static_cast<int>(width),
                                static_cast<int>(height),
                                static_cast<int>(channels), data, stride) != 0;
}

bool ImageIO::LoadRGB8FromMemory(const uint8_t* data, size_t size,
                                 std::vector<uint8_t>& out, uint32_t& width,
                                 uint32_t& height) const {
  if (!data || size == 0 || size > static_cast<size_t>(INT_MAX)) return false;
  int w = 0, h = 0, c = 0;
  if (!stbi_info_from_memory(data, static_cast<int>(size), &w, &h, &c) ||
      w <= 0 || h <= 0 || static_cast<uint64_t>(w) * h > kMaxDecodedPixels)
    return false;
  stbi_uc* pixels =
      stbi_load_from_memory(data, static_cast<int>(size), &w, &h, &c, 3);
  if (!pixels) return false;

  out.assign(pixels, pixels + static_cast<size_t>(w) * h * 3);
  width = static_cast<uint32_t>(w);
  height = static_cast<uint32_t>(h);
  stbi_image_free(pixels);
  return true;
}

}  // namespace cil::tools

extern "C" {

IMAGEIO_API cil::tools::IImageIO* create_imageio() {
  std::string error;
  if (auto io = cil::tools::ImageIO::Create(error); io) return io.release();
  return nullptr;
}

IMAGEIO_API void destroy_imageio(cil::tools::IImageIO* ptr) { delete ptr; }

}  // extern "C"

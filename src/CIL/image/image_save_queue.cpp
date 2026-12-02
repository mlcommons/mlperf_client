#include "image_save_queue.h"

#include <cerrno>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <system_error>
#include <utility>

#include "tools/imageio.h"

namespace fs = std::filesystem;

namespace cil::infer {

namespace {

std::FILE* OpenForAppend(const fs::path& p) {
#ifdef _WIN32
  std::FILE* f = nullptr;
  errno = _wfopen_s(&f, p.c_str(), L"ab");
  return f;
#else
  return std::fopen(p.c_str(), "ab");
#endif
}

std::string FailureReason(const std::string& path, size_t bytes_needed) {
  const fs::path p(path);
  std::error_code ec;
  const bool existed = fs::exists(p, ec);
  errno = 0;
  std::FILE* f = OpenForAppend(p);
  if (!f) return std::generic_category().message(errno);
  std::fclose(f);
  if (!existed) fs::remove(p, ec);
  if (auto space = fs::space(p.parent_path(), ec);
      !ec && space.available < bytes_needed) {
    return "disk full";
  }
  return "PNG encoding or write failed";
}

}  // namespace

ImageSaveQueue::ImageSaveQueue(const tools::ImageIO& image_io, size_t capacity)
    : image_io_(image_io),
      capacity_(capacity > 0 ? capacity : 1),
      worker_(&ImageSaveQueue::Worker, this) {}

ImageSaveQueue::~ImageSaveQueue() {
  {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return jobs_.empty() && in_flight_ == 0; });
    stop_ = true;
  }
  changed_.notify_all();
  worker_.join();
}

size_t ImageSaveQueue::Enqueue(std::string path, const uint8_t* pixels,
                               uint32_t width, uint32_t height) {
  Job job{0, std::move(path),
          std::vector<uint8_t>(pixels, pixels + static_cast<size_t>(width) *
                                                     height * 3),
          width, height};
  size_t index = 0;
  {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return jobs_.size() < capacity_; });
    index = next_index_++;
    job.index = index;
    jobs_.push_back(std::move(job));
  }
  changed_.notify_all();
  return index;
}

std::vector<ImageSaveQueue::Failure> ImageSaveQueue::Flush() {
  std::unique_lock lock(mutex_);
  changed_.wait(lock, [this] { return jobs_.empty() && in_flight_ == 0; });
  return std::exchange(failures_, {});
}

std::vector<size_t> ImageSaveQueue::DiscardPending() {
  std::vector<size_t> discarded;
  {
    std::lock_guard lock(mutex_);
    for (const auto& job : jobs_) discarded.push_back(job.index);
    jobs_.clear();
  }
  changed_.notify_all();
  return discarded;
}

void ImageSaveQueue::Worker() {
  while (true) {
    Job job;
    {
      std::unique_lock lock(mutex_);
      changed_.wait(lock, [this] { return stop_ || !jobs_.empty(); });
      if (jobs_.empty()) return;
      job = std::move(jobs_.front());
      jobs_.pop_front();
      ++in_flight_;
    }
    changed_.notify_all();

    bool ok = false;
    std::string reason;
    try {
      ok = image_io_.SavePNG(job.path, job.pixels.data(), job.width,
                             job.height);
      if (!ok) reason = FailureReason(job.path, job.pixels.size());
    } catch (const std::exception& e) {
      reason = e.what();
    } catch (...) {
      reason = "unknown error";
    }

    {
      std::lock_guard lock(mutex_);
      if (!ok) {
        auto& failure = failures_.emplace_back();
        failure.index = job.index;
        failure.path = std::move(job.path);
        failure.reason = std::move(reason);
      }
      --in_flight_;
    }
    changed_.notify_all();
  }
}

}  // namespace cil::infer

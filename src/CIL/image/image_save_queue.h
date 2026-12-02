#ifndef IMAGE_SAVE_QUEUE_H_
#define IMAGE_SAVE_QUEUE_H_

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace cil::tools {
class ImageIO;
}

namespace cil::infer {

// Writes PNGs on a background thread so encoding and disk I/O stay off the
// benchmark loop. Bounded: Enqueue() blocks while `capacity` images wait.
class ImageSaveQueue {
 public:
  struct Failure {
    size_t index;  // enqueue order, 0-based
    std::string path;
    std::string reason;
  };

  ImageSaveQueue(const tools::ImageIO& image_io, size_t capacity);
  ~ImageSaveQueue();

  ImageSaveQueue(const ImageSaveQueue&) = delete;
  ImageSaveQueue& operator=(const ImageSaveQueue&) = delete;

  // Copies the pixels; returns the enqueue index.
  size_t Enqueue(std::string path, const uint8_t* pixels, uint32_t width,
                 uint32_t height);

  // Waits until everything enqueued so far is written; returns the failures
  // since the previous Flush().
  std::vector<Failure> Flush();

  // Drops the jobs not yet started; returns their indices.
  std::vector<size_t> DiscardPending();

 private:
  struct Job {
    size_t index;
    std::string path;
    std::vector<uint8_t> pixels;
    uint32_t width;
    uint32_t height;
  };

  void Worker();

  const tools::ImageIO& image_io_;
  const size_t capacity_;

  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<Job> jobs_;
  size_t next_index_ = 0;
  size_t in_flight_ = 0;
  bool stop_ = false;
  std::vector<Failure> failures_;
  std::thread worker_;
};

}  // namespace cil::infer

#endif  // IMAGE_SAVE_QUEUE_H_

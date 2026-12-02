#include "api_handler_ipc.h"

#if IHV_SUBPROCESS

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <vector>

#include "utils.h"

namespace cil {

namespace {

bool IsEnvSet(const char* name) {
#ifdef _WIN32
  size_t length = 0;
  return getenv_s(&length, nullptr, 0, name) == 0 && length > 0;
#else
  return std::getenv(name) != nullptr;
#endif
}

}  // namespace

// ---------------------------------------------------------------------------
// IPC - protocol helpers (platform-agnostic).
// ---------------------------------------------------------------------------

int64_t API_Handler::IPC::NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

uint64_t API_Handler::IPC::GenerateToken() {
  std::random_device rd;
  std::mt19937_64 gen(rd());
  std::uniform_int_distribution<uint64_t> dis;
  return dis(gen);
}

std::string API_Handler::IPC::TokenToString(uint64_t token) {
  std::ostringstream oss;
  oss << std::hex << std::setw(16) << std::setfill('0') << token;
  return oss.str();
}

uint64_t API_Handler::IPC::StringToToken(const std::string& str) {
  uint64_t token = 0;
  std::istringstream iss(str);
  iss >> std::hex >> token;
  return token;
}

std::optional<std::pair<API_Handler::IPC::MessageType, nlohmann::json>>
API_Handler::IPC::ParseMessage(const std::byte* data, size_t size,
                               uint64_t token) {
  if (size < sizeof(MessageHeader)) return std::nullopt;

  MessageHeader header;
  memcpy(&header, data, sizeof(MessageHeader));

  if (header.token != token) return std::nullopt;
  if (size < sizeof(MessageHeader) + header.payload_size) return std::nullopt;

  const std::byte* payload = data + sizeof(MessageHeader);

  if (header.message_type == MessageType::kToken &&
      header.payload_size == sizeof(uint32_t)) {
    uint32_t token_value;
    memcpy(&token_value, payload, sizeof(uint32_t));
    return std::make_pair(header.message_type,
                          nlohmann::json{{"token", token_value}});
  }

  if (header.message_type == MessageType::kImageStep &&
      header.payload_size == 3 * sizeof(uint32_t)) {
    std::array<uint32_t, 3> vals;
    memcpy(vals.data(), payload, sizeof(vals));
    return std::make_pair(
        header.message_type,
        nlohmann::json{
            {"phase", vals[0]}, {"step", vals[1]}, {"total_steps", vals[2]}});
  }

  if (header.message_type == MessageType::kResultBinary) {
    uint32_t json_size = 0;
    if (header.payload_size < sizeof(json_size)) return std::nullopt;
    memcpy(&json_size, payload, sizeof(json_size));
    if (json_size > header.payload_size - sizeof(json_size)) return std::nullopt;
    const auto* json_start =
        reinterpret_cast<const char*>(payload + sizeof(json_size));
    const auto* raw_start =
        reinterpret_cast<const uint8_t*>(json_start + json_size);
    const auto* raw_end =
        reinterpret_cast<const uint8_t*>(payload) + header.payload_size;
    nlohmann::json result;
    try {
      result = nlohmann::json::parse(json_start, json_start + json_size);
    } catch (...) {
      return std::nullopt;
    }
    result["output_binary"] =
        nlohmann::json::binary(std::vector<uint8_t>(raw_start, raw_end));
    return std::make_pair(MessageType::kResult, std::move(result));
  }

  nlohmann::json json_payload;
  if (header.payload_size > 0) {
    try {
      const auto* start = reinterpret_cast<const char*>(payload);
      json_payload = nlohmann::json::parse(start, start + header.payload_size);
    } catch (...) {
      return std::nullopt;
    }
  }

  return std::make_pair(header.message_type, json_payload);
}

// ---------------------------------------------------------------------------
// Server - lifecycle and command orchestration (platform-agnostic).
// ---------------------------------------------------------------------------

API_Handler::Server::Server(API_Handler::Logger& logger,
                            std::string& ihv_errors)
    : IPC(GenerateToken()), logger_(logger), ihv_errors_(ihv_errors) {}

API_Handler::Server::~Server() {
  try {
    Stop();
  } catch (...) {
    // A destructor must not throw; the subprocess is already terminated.
  }
}

bool API_Handler::Server::TakeImageOutput(nlohmann::json& response,
                                          API_IHV_IO_Data_t& io_data,
                                          int64_t parsed_ns) {
  const char* transport = nullptr;
  size_t size = 0;
  if (auto it = response.find("output_shm"); it != response.end()) {
    const auto generation = it->value("generation", 0u);
    const auto offset = it->value("offset", size_t{0});
    size = it->value("size", size_t{0});
    if (intptr_t handle = TakeReceivedHandle();
        !image_output_shm_ || generation != image_output_generation_) {
      image_output_shm_ =
          SharedBuffer::OpenReadOnly(it->value("name", std::string()), handle);
      image_output_generation_ = generation;
    }
    if (image_output_shm_ && offset <= image_output_shm_->size() &&
        size <= image_output_shm_->size() - offset) {
      io_data.output = image_output_shm_->data() + offset;
      io_data.output_size = static_cast<unsigned>(size);
      transport = "shared memory";
    } else {
      logger_(LogLevel::kWarning,
              "Cannot use the shared image buffer; switching to binary frames");
      image_output_shm_.reset();
      auto resent = SendMessage(MessageType::kResendImage, {});
      auto bin = resent.find("output_binary");
      if (bin == resent.end() || !bin->is_binary()) {
        logger_(LogLevel::kError, "IHV subprocess did not resend the image");
        return false;
      }
      infer_output_bytes_.swap(bin->get_binary());
      io_data.output = infer_output_bytes_.data();
      io_data.output_size = static_cast<unsigned>(infer_output_bytes_.size());
      return true;
    }
  } else if (auto bin = response.find("output_binary");
             bin != response.end() && bin->is_binary()) {
    infer_output_bytes_.swap(bin->get_binary());
    io_data.output = infer_output_bytes_.data();
    io_data.output_size = static_cast<unsigned>(infer_output_bytes_.size());
    size = infer_output_bytes_.size();
    transport = "binary frame";
  } else {
    return true;
  }

  if (auto timing = response.find("ipc_timing"); timing != response.end()) {
    const int64_t ihv_return = timing->value("ihv_return_ns", int64_t{0});
    const int64_t serialized = timing->value("serialized_ns", int64_t{0});
    const int64_t handoff = NowNs();
    auto us = [](int64_t a, int64_t b) {
      return std::to_string((b - a) / 1000) + " us";
    };
    logger_(LogLevel::kDebug,
            "IPC image output: " + std::to_string(size) + " bytes via " +
                transport + "; serialize " + us(ihv_return, serialized) +
                ", transfer " + us(serialized, last_read_ns_) + ", parse " +
                us(last_read_ns_, parsed_ns) + ", handoff " +
                us(parsed_ns, handoff) + ", total " + us(ihv_return, handoff));
  }
  return true;
}

bool API_Handler::Server::Start() {
  if (running_) {
    return true;
  }

  if (!CreatePipes()) {
    logger_(LogLevel::kError,
            "Failed to create IPC channels for IHV subprocess");
    return false;
  }

  if (std::string executable_path = utils::GetExecutablePath();
      !SpawnProcess(executable_path)) {
    logger_(LogLevel::kError, "Failed to spawn IHV subprocess");
    ClosePipes();
    return false;
  }

  if (!WaitForClientConnection(kIPCTimeout)) {
    logger_(LogLevel::kError, "IHV subprocess failed to connect");
    StopProcess();
    ClosePipes();
    return false;
  }

  running_ = true;

  stop_log_reader_ = false;
  std::promise<void> log_reader_done;
  log_reader_done_ = log_reader_done.get_future();
  log_reader_thread_ = std::thread(
      [this, done = std::move(log_reader_done)]() mutable {
        LogReaderThread();
        done.set_value();
      });

  return true;
}

void API_Handler::Server::Stop() {
  if (!running_) {
    return;
  }

  running_ = false;

  try {
    WriteMessage(Channel::kCommand, MessageType::kShutdown, {});
  } catch (...) {
    // Best-effort graceful shutdown: if the shutdown message cannot be sent
    // (pipe already broken or the subprocess already gone), ignore it —
    // StopProcess() below terminates the subprocess unconditionally.
  }

  StopProcess();
  if (log_reader_done_.valid() &&
      log_reader_done_.wait_for(std::chrono::seconds(2)) !=
          std::future_status::ready) {
    stop_log_reader_ = true;
    CancelLogRead();
  }
  if (log_reader_thread_.joinable()) {
    log_reader_thread_.join();
  }
  ClosePipes();
  image_output_shm_.reset();
  logger_(LogLevel::kInfo, "IHV subprocess stopped");
}

nlohmann::json API_Handler::Server::SendMessage(MessageType command,
                                                const nlohmann::json& payload,
                                                int timeout_ms) {
  if (!IsRunning()) {
    return {{"success", false}, {"error", "Subprocess not running"}};
  }

  if (std::string payload_str = payload.dump(); !WriteMessage(
          Channel::kCommand, command, std::as_bytes(std::span(payload_str)))) {
    return {{"success", false}, {"error", "Failed to send command"}};
  }

  auto response = ReadMessage(Channel::kResponse, timeout_ms);
  if (!response) {
    return {{"success", false}, {"error", "No response from subprocess"}};
  }

  return response->second;
}

nlohmann::json API_Handler::Server::SendInferCommand(
    const nlohmann::json& payload, const TokenCallback& token_callback,
    const ImageStepCallback& image_step_callback, int timeout_ms) {
  if (!IsRunning()) {
    return {{"success", false}, {"error", "Subprocess not running"}};
  }

  if (std::string infer_payload_str = payload.dump();
      !WriteMessage(Channel::kCommand, MessageType::kInfer,
                    std::as_bytes(std::span(infer_payload_str)))) {
    return {{"success", false}, {"error", "Failed to send command"}};
  }

  while (true) {
    auto response = ReadMessage(Channel::kResponse, timeout_ms);
    if (!response) {
      if (!IsRunning()) {
        return {{"success", false}, {"error", "Subprocess crashed"}};
      }
      continue;
    }

    if (response->first == MessageType::kToken) {
      if (token_callback) {
        uint32_t token = response->second.value("token", 0u);
        token_callback(token);
      }
    } else if (response->first == MessageType::kImageStep) {
      if (image_step_callback) {
        uint32_t phase = response->second.value("phase", 0u);
        uint32_t step = response->second.value("step", 0u);
        uint32_t total_steps = response->second.value("total_steps", 0u);
        image_step_callback(phase, step, total_steps);
      }
    } else if (response->first == MessageType::kResult) {
      return response->second;
    } else {
      return {{"success", false}, {"error", "Unexpected response type"}};
    }
  }
}

bool API_Handler::Server::HandleResponse(const nlohmann::json& response,
                                         const std::string& operation,
                                         API_Handler::LogLevel level) {
  if (!response.value("success", false)) {
    if (response.contains("ihv_errors")) {
      ihv_errors_ = response["ihv_errors"].get<std::string>();
    }
    std::string error =
        response.value("error", "Unknown error in subprocess " + operation);
    logger_(level, error);
    return false;
  }
  return true;
}

void API_Handler::Server::HandleLogBytes(const std::byte* data,
                                         size_t size) const {
  if (size < sizeof(MessageHeader)) {
    return;
  }

  MessageHeader header;
  memcpy(&header, data, sizeof(MessageHeader));

  if (header.token != token_ || header.message_type != MessageType::kLog ||
      header.payload_size == 0 ||
      size < sizeof(MessageHeader) + header.payload_size) {
    return;
  }

  try {
    // The payload is JSON text, not raw bytes: reinterpret the byte buffer as
    // a char range so nlohmann::json::parse can consume it (its iterator-pair
    // overload requires char-like elements, so std::byte cannot be used here).
    const auto* start =
        reinterpret_cast<const char*>(data + sizeof(MessageHeader));
    auto payload = nlohmann::json::parse(start, start + header.payload_size);
    int level = payload.value("level", 0);
    std::string message = payload.value("message", "");
    logger_(static_cast<API_Handler::LogLevel>(level), message);
  } catch (...) {
    // Best-effort logging: a malformed log frame is dropped rather than
    // disrupting the log-reader thread. Losing one diagnostic line is
    // preferable to tearing the thread down.
  }
}

// ---------------------------------------------------------------------------
// Client - command handling (platform-agnostic).
// ---------------------------------------------------------------------------

API_Handler::Client::Client(uint64_t token)
    : IPC(token),
      image_shm_unavailable_(IsEnvSet("MLPERF_IHV_IPC_NO_SHM")) {}

API_Handler::Client::~Client() = default;

int API_Handler::Client::Run(const std::string& token_str) {
  uint64_t token = StringToToken(token_str);
  if (token == 0) {
    return 1;
  }

  Client client(token);
  if (!client.Connect()) {
    return 2;
  }

  client.ProcessCommands();
  return 0;
}

void API_Handler::Client::ProcessCommands() {
  while (true) {
    if (auto msg = ReadMessage(Channel::kCommand, kIPCTimeoutLong);
        !msg || !HandleMessage(msg->first, msg->second)) {
      break;
    }
  }
  local_handler_.reset();
}

bool API_Handler::Client::HandleMessage(MessageType message,
                                        const nlohmann::json& payload) {
  auto checkHandler = [this]() {
    if (local_handler_) return true;

    SendResponse(false, {{"error", "Handler not setup"}});
    return false;
  };

  using enum MessageType;
  try {
    switch (message) {
      case kCanBeLoaded: {
        std::string lib_path = payload.value("library_path", "");
        std::stringstream error_ss;

        auto logger = [this, &error_ss](API_Handler::LogLevel level,
                                        const std::string& msg) {
          if (level == API_Handler::LogLevel::kError ||
              level == API_Handler::LogLevel::kFatal) {
            error_ss << msg;
          }
          SendLog(static_cast<API_IHV_LogLevel>(level), msg);
        };

        auto handler =
            std::make_unique<API_Handler>(lib_path, logger, false, false);

        if (auto error = error_ss.str(); handler->IsLoaded() && error.empty()) {
          SendResponse(true, {});
        } else {
          SendResponse(
              false,
              {{"error", error.empty() ? "Failed to load library" : error}});
        }
        return true;
      }

      case kSetup: {
        library_path_ = payload.value("library_path", "");
        ep_name_ = payload.value("ep_name", "");
        scenario_name_ = payload.value("scenario_name", "");
        model_base_name_ = payload.value("model_base_name", "");
        model_path_ = payload.value("model_path", "");
        deps_dir_ = payload.value("deps_dir", "");
        ep_settings_ = payload.value("ep_settings", nlohmann::json::object());

        auto ipc_logger = [this](API_Handler::LogLevel level,
                                 const std::string& msg) {
          SendLog(static_cast<API_IHV_LogLevel>(level), msg);
        };

        local_handler_ =
            std::make_unique<API_Handler>(library_path_, ipc_logger, false,
                                          false);  // No subprocess recursion!

        if (!local_handler_->IsLoaded()) {
          SendResponse(false, {{"error", "Failed to load IHV library"}});
          local_handler_.reset();
          return true;
        }

        if (!local_handler_->Setup(ep_name_, scenario_name_, model_base_name_,
                                   model_path_, deps_dir_, ep_settings_,
                                   device_type_)) {
          SendResponse(false, {{"error", "Failed to setup IHV"},
                               {"ihv_errors", local_handler_->GetIHVErrors()}});
          local_handler_.reset();
          return true;
        }

        SendResponse(true,
                     {{"device_type", device_type_},
                      {"image_format", local_handler_->GetImageFormat()}});
        return true;
      }

      case kEnumerateDevices: {
        if (!checkHandler()) return true;

        API_Handler::DeviceListPtr device_list = nullptr;
        if (!local_handler_->EnumerateDevices(device_list)) {
          SendResponse(false, {{"error", "Failed to enumerate devices"},
                               {"ihv_errors", local_handler_->GetIHVErrors()}});
          return true;
        }

        nlohmann::json devices = nlohmann::json::array();
        for (size_t i = 0; i < device_list->count; ++i) {
          devices.push_back(
              {{"device_id", device_list->device_info_data[i].device_id},
               {"device_name", device_list->device_info_data[i].device_name}});
        }

        SendResponse(true, {{"devices", devices}});
        return true;
      }

      case kQueryDeviceSupport: {
        if (!checkHandler()) return true;

        API_Handler::DeviceList devices;
        for (const auto& d :
             payload.value("devices", nlohmann::json::array())) {
          auto& device = devices.emplace_back();
          device.device_id = d.value("device_id", 0);
          device.device_name = d.value("device_name", "");
        }

        auto support = local_handler_->QueryDeviceSupport(devices);
        nlohmann::json results = nlohmann::json::array();
        if (support) {
          for (const auto& r : *support) {
            results.push_back({{"device_id", r.device_id},
                               {"device_name", r.device_name},
                               {"supported", r.supported},
                               {"reason", r.reason},
                               {"details", r.details}});
          }
        }
        SendResponse(true, {{"available", support.has_value()},
                            {"results", results}});
        return true;
      }

      case kInit: {
        if (!checkHandler()) return true;

        std::string model_config = payload.value("model_config", "");
        std::optional<API_IHV_DeviceID_t> device_id;
        if (payload.contains("device_id") && !payload["device_id"].is_null()) {
          device_id = payload["device_id"].get<API_IHV_DeviceID_t>();
        }

        bool result = local_handler_->Init(model_config, device_id);
        SendResponse(result,
                     result ? nlohmann::json{}
                            : nlohmann::json{{"ihv_errors",
                                              local_handler_->GetIHVErrors()}});
        return true;
      }

      case kPrepare: {
        if (!checkHandler()) return true;
        SendResult(local_handler_->Prepare(), "Prepare");
        return true;
      }

      case kInfer: {
        if (!checkHandler()) return true;

        auto callback_type = static_cast<API_IHV_Callback_Type>(
            payload.value("callback_type", 0));
        bool is_image = (callback_type == API_IHV_CB_ImageStep);

        std::vector<std::vector<uint8_t>> image_bytes;
        std::vector<API_IHV_Image_t> images;
        if (payload.contains("images")) {
          for (const auto& entry : payload["images"]) {
            image_bytes.emplace_back(
                entry.value("data", std::vector<uint8_t>{}));
            images.push_back(API_IHV_Image_t{
                entry.value("width", 0u), entry.value("height", 0u),
                entry.value("channels", 3u), nullptr,
                static_cast<uint32_t>(image_bytes.back().size()),
                entry.value("token_offset", 0u), entry.value("token_count", 0u),
                entry.value("clip_index", 0u), entry.value("frame_index", 0u),
                entry.value("timestamp_sec", 0.0)});
          }
          for (size_t i = 0; i < images.size(); ++i)
            images[i].data = image_bytes[i].data();
        }
        const std::string rendered_prompt =
            payload.value("rendered_prompt", std::string{});

        if (auto adapter = CallbackAdapter::Create(callback_type); adapter) {
          // Image scenarios pass a prompt string; others pass a token array.
          std::string prompt;
          std::vector<uint32_t> input_tokens;
          const void* input_ptr = nullptr;
          unsigned input_size = 0;
          if (is_image) {
            prompt = payload.value("prompt", "");
            input_ptr = prompt.c_str();
            input_size = static_cast<unsigned>(prompt.size());
          } else {
            input_tokens = payload.value("input", std::vector<uint32_t>{});
            input_ptr = input_tokens.data();
            input_size = static_cast<unsigned>(input_tokens.size());
          }

          API_IHV_IO_Data_t io_data = {input_ptr,
                                       input_size,
                                       nullptr,
                                       0,
                                       adapter->GetCallback(),
                                       images.empty() ? nullptr : images.data(),
                                       static_cast<unsigned>(images.size()),
                                       rendered_prompt.empty()
                                           ? nullptr
                                           : rendered_prompt.data(),
                                       static_cast<unsigned>(
                                           rendered_prompt.size())};

          adapter->Start();
          bool adapter_result = local_handler_->Infer(io_data);
          const int64_t ihv_return_ns = NowNs();
          adapter->Finish();

          nlohmann::json adapter_response;
          adapter_response["adapter_data"] = adapter->Serialize();
          if (!adapter_result) {
            adapter_response["ihv_errors"] = local_handler_->GetIHVErrors();
          }
          if (is_image) {
            SendImageResult(adapter_result, std::move(adapter_response),
                            io_data, prompt, ihv_return_ns);
          } else {
            SendResponse(adapter_result, adapter_response);
          }
          return true;
        }

        bool result;
        nlohmann::json response_data;

        if (is_image) {
          std::string prompt = payload.value("prompt", "");
          API_IHV_IO_Data_t io_data = {
              prompt.c_str(),
              static_cast<unsigned>(prompt.size()),
              nullptr,
              0,
              {API_IHV_CB_ImageStep, this,
               reinterpret_cast<void*>(ImageStepCallbackStatic)}};

          result = local_handler_->Infer(io_data);
          const int64_t ihv_return_ns = NowNs();

          if (!result) {
            response_data["ihv_errors"] = local_handler_->GetIHVErrors();
          }
          SendImageResult(result, std::move(response_data), io_data, prompt,
                          ihv_return_ns);
          return true;
        } else {
          auto input_tokens = payload.value("input", std::vector<uint32_t>{});
          API_IHV_IO_Data_t io_data = {
              input_tokens.data(),
              static_cast<unsigned>(input_tokens.size()),
              nullptr,
              0,
              {API_IHV_CB_Token, this, reinterpret_cast<void*>(TokenCallback)},
              images.empty() ? nullptr : images.data(),
              static_cast<unsigned>(images.size()),
              rendered_prompt.empty() ? nullptr : rendered_prompt.data(),
              static_cast<unsigned>(rendered_prompt.size())};

          result = local_handler_->Infer(io_data);

          if (io_data.output && io_data.output_size > 0) {
            const auto* output_ptr =
                static_cast<const uint32_t*>(io_data.output);
            response_data["output"] = std::vector<uint32_t>(
                output_ptr, output_ptr + io_data.output_size);
          }
        }

        if (!result) {
          response_data["ihv_errors"] = local_handler_->GetIHVErrors();
        }
        SendResponse(result, response_data);
        return true;
      }

      case kReset: {
        if (!checkHandler()) return true;
        SendResult(local_handler_->Reset(), "Reset");
        return true;
      }

      case kDeinit: {
        if (!checkHandler()) return true;
        SendResult(local_handler_->Deinit(), "Deinit");
        return true;
      }

      case kRelease: {
        if (!checkHandler()) return true;
        SendResult(local_handler_->Release(), "Release");
        return true;
      }

      case kResendImage: {
        image_shm_unavailable_ = true;
        image_output_shm_.reset();
        SendBinaryImage({{"success", last_image_ != nullptr}}, last_image_,
                        last_image_size_);
        return true;
      }

      case kPing: {
        SendResponse(true);
        return true;
      }

      case kShutdown: {
        SendResponse(true);
        return false;
      }

      default:
        SendResponse(false, {{"error", "Unknown command"}});
        return true;
    }
  } catch (const std::exception& e) {
    SendResponse(false, {{"error", e.what()}});
    return true;
  }
}

void API_Handler::Client::SendResponse(bool success,
                                       const nlohmann::json& data) const {
  nlohmann::json response = data;
  response["success"] = success;
  std::string response_str = response.dump();
  WriteMessage(Channel::kResponse, MessageType::kResult,
               std::as_bytes(std::span(response_str)));
}

void API_Handler::Client::SendImageResult(bool success, nlohmann::json data,
                                          const API_IHV_IO_Data_t& io_data,
                                          const std::string& prompt,
                                          int64_t ihv_return_ns) {
  const size_t size = io_data.output ? io_data.output_size : 0;
  if (size == 0) {
    SendResponse(success, data);
    return;
  }
  const auto* output = static_cast<const uint8_t*>(io_data.output);
  last_image_ = output;
  last_image_size_ = size;

  if (!image_shm_unavailable_ &&
      (!image_output_shm_ || image_output_shm_->size() < size)) {
    image_output_shm_.reset();
    image_output_shm_ = SharedBuffer::Create(
        token_, ++image_output_generation_, size);
    if (!image_output_shm_) {
      image_shm_unavailable_ = true;
      SendLog(API_IHV_WARNING,
              "Shared memory unavailable; image output falls back to binary "
              "frames on the pipe");
    }
  }

  data["success"] = success;
  if (image_output_shm_ && image_output_shm_->size() >= size) {
    memcpy(image_output_shm_->data(), output, size);
    auto request = nlohmann::json::parse(prompt, nullptr, false);
    const bool has_request = request.is_object();
    data["output_shm"] = {
        {"name", image_output_shm_->name()},
        {"generation", image_output_generation_},
        {"offset", 0},
        {"size", size},
        {"width", has_request ? request.value("width", 0) : 0},
        {"height", has_request ? request.value("height", 0) : 0},
        {"format", "rgb8"}};
    data["ipc_timing"] = {{"ihv_return_ns", ihv_return_ns},
                          {"serialized_ns", NowNs()}};
    std::string response_str = data.dump();
    const bool new_buffer =
        image_output_sent_generation_ != image_output_generation_;
    image_output_sent_generation_ = image_output_generation_;
    WriteMessage(Channel::kResponse, MessageType::kResult,
                 std::as_bytes(std::span(response_str)),
                 new_buffer ? image_output_shm_->handle() : -1);
    return;
  }

  data["ipc_timing"] = {{"ihv_return_ns", ihv_return_ns},
                        {"serialized_ns", NowNs()}};
  SendBinaryImage(std::move(data), output, size);
}

void API_Handler::Client::SendBinaryImage(nlohmann::json data,
                                          const uint8_t* image,
                                          size_t size) const {
  const std::string json_str = data.dump();
  const auto json_size = static_cast<uint32_t>(json_str.size());
  std::vector<std::byte> payload(sizeof(json_size) + json_str.size() + size);
  memcpy(payload.data(), &json_size, sizeof(json_size));
  memcpy(payload.data() + sizeof(json_size), json_str.data(), json_str.size());
  if (size > 0)
    memcpy(payload.data() + sizeof(json_size) + json_str.size(), image, size);
  WriteMessage(Channel::kResponse, MessageType::kResultBinary, payload);
}

void API_Handler::Client::SendLog(API_IHV_LogLevel level,
                                  const std::string& message) const {
  nlohmann::json payload = {{"level", static_cast<int>(level)},
                            {"message", message}};
  std::string payload_str = payload.dump();
  WriteMessage(Channel::kLog, MessageType::kLog,
               std::as_bytes(std::span(payload_str)));
}

void API_Handler::Client::SendToken(uint32_t token_value) const {
  WriteMessage(Channel::kResponse, MessageType::kToken,
               std::as_bytes(std::span(&token_value, 1)));
}

void API_Handler::Client::SendImageStep(uint32_t phase, uint32_t step,
                                        uint32_t total_steps) const {
  std::array<uint32_t, 3> vals = {phase, step, total_steps};
  WriteMessage(Channel::kResponse, MessageType::kImageStep,
               std::as_bytes(std::span(vals)));
}

}  // namespace cil

#endif  // IHV_SUBPROCESS

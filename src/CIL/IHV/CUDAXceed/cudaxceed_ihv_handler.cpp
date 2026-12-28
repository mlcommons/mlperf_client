// MLPerf Client IHV Execution Provider for CUDAXceed (API_IHV_VERSION 260929)
// Plugs directly into `mlcommons/mlperf_client` (`src/CIL/IHV/IHV.h`) for
// Windows x64, Linux x64, and Linux ARM64 (NVIDIA DGX Spark).
//
// Architecture:
//   - Implements the full C ABI (GetAPIVersion, Setup, EnumerateDevices,
//     QueryDeviceSupport, Init, Prepare, Infer, Reset, Deinit, Release).
//   - Uses a persistent local loopback `vx serve` worker managed per session
//     (zero cold-start across Infer() iterations; zero DLL/CUDA runtime conflict
//     with other EPs in MLPerf Client).
//   - Sends exact `uint32_t[]` input tokens via `POST /v1/completions` with SSE
//     streaming and invokes `API_IHV_Token_Callback_func` immediately per token.
//   - Upgrade path: replace the loopback client inside `RunInfer()` with direct
//     in-process `axd::engine::EngineBackend` calls for sub-50us TTFT overhead.

#include "IHV.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(CX_IHV_USE_CUDA_RUNTIME)
#include <cuda_runtime_api.h>
#endif

namespace cx::ihv {

namespace {

constexpr const char* kEpName = "CUDAXceed";
constexpr const char* kEpVersion = "1.1.0";

using json = nlohmann::json;

void log_msg(void* ctx, API_IHV_Logger_func logger, API_IHV_LogLevel lvl, const std::string& msg) {
  if (logger != nullptr) {
    logger(ctx, lvl, msg.c_str());
  }
}

struct SocketGuard {
#if defined(_WIN32)
  SOCKET s = INVALID_SOCKET;
  ~SocketGuard() {
    if (s != INVALID_SOCKET) closesocket(s);
  }
  bool valid() const { return s != INVALID_SOCKET; }
#else
  int s = -1;
  ~SocketGuard() {
    if (s >= 0) close(s);
  }
  bool valid() const { return s >= 0; }
#endif
};

int pick_free_loopback_port() {
#if defined(_WIN32)
  WSADATA wsa{};
  WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
  SocketGuard sg;
  sg.s = ::socket(AF_INET, SOCK_STREAM, 0);
  if (!sg.valid()) return 18080;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(sg.s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) return 18080;
  socklen_t len = sizeof(addr);
  if (::getsockname(sg.s, reinterpret_cast<sockaddr*>(&addr), &len) != 0) return 18080;
  return static_cast<int>(ntohs(addr.sin_port));
}

bool send_all(SocketGuard& sg, const std::string& data) {
  size_t off = 0;
  while (off < data.size()) {
#if defined(_WIN32)
    const int n = ::send(sg.s, data.data() + off, static_cast<int>(data.size() - off), 0);
#else
    const ssize_t n = ::send(sg.s, data.data() + off, data.size() - off, 0);
#endif
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool connect_loopback(SocketGuard& sg, int port) {
#if defined(_WIN32)
  WSADATA wsa{};
  WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
  sg.s = ::socket(AF_INET, SOCK_STREAM, 0);
  if (!sg.valid()) return false;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  return ::connect(sg.s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
}

bool http_get_ok(int port, const std::string& path) {
  SocketGuard sg;
  if (!connect_loopback(sg, port)) return false;
  std::string req = "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                    "\r\nConnection: close\r\n\r\n";
  if (!send_all(sg, req)) return false;
  char buf[256];
#if defined(_WIN32)
  const int n = ::recv(sg.s, buf, sizeof(buf) - 1, 0);
#else
  const ssize_t n = ::recv(sg.s, buf, sizeof(buf) - 1, 0);
#endif
  if (n <= 0) return false;
  buf[n] = '\0';
  return std::strstr(buf, " 200 ") != nullptr;
}

// Streams POST /v1/completions SSE events from local `vx serve` and calls `on_token` per token.
bool http_post_sse_completions(int port,
                               const std::string& body,
                               const std::function<void(uint32_t)>& on_token,
                               std::string& err_out) {
  SocketGuard sg;
  if (!connect_loopback(sg, port)) {
    err_out = "failed to connect to local CUDAXceed worker on 127.0.0.1:" + std::to_string(port);
    return false;
  }
  std::ostringstream req;
  req << "POST /v1/completions HTTP/1.1\r\n"
      << "Host: 127.0.0.1:" << port << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Accept: text/event-stream\r\n"
      << "Connection: close\r\n"
      << "Content-Length: " << body.size() << "\r\n\r\n"
      << body;
  if (!send_all(sg, req.str())) {
    err_out = "failed to send /v1/completions request";
    return false;
  }

  std::string buf;
  bool headers_done = false;
  bool is_chunked = false;
  int status_code = 0;
  std::string sse_accum;

  auto process_sse_lines = [&](const std::string& text) {
    sse_accum += text;
    size_t nl = 0;
    while ((nl = sse_accum.find('\n')) != std::string::npos) {
      std::string line = sse_accum.substr(0, nl);
      sse_accum.erase(0, nl + 1);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.rfind("data: ", 0) != 0) continue;
      std::string payload = line.substr(6);
      if (payload == "[DONE]") return;
      try {
        const json j = json::parse(payload);
        if (j.contains("choices") && j["choices"].is_array() && !j["choices"].empty()) {
          const auto& ch = j["choices"][0];
          if (ch.contains("delta_token_ids") && ch["delta_token_ids"].is_array()) {
            for (const auto& tid : ch["delta_token_ids"]) {
              if (tid.is_number_integer()) on_token(static_cast<uint32_t>(tid.get<int64_t>()));
            }
          } else if (ch.contains("token_id") && ch["token_id"].is_number_integer()) {
            on_token(static_cast<uint32_t>(ch["token_id"].get<int64_t>()));
          }
        }
      } catch (...) {
      }
    }
  };

  std::string chunk_buf;
  auto feed_body = [&](const std::string& raw) {
    if (!is_chunked) {
      process_sse_lines(raw);
      return;
    }
    chunk_buf += raw;
    for (;;) {
      const size_t crlf = chunk_buf.find("\r\n");
      if (crlf == std::string::npos) break;
      std::string hex_sz = chunk_buf.substr(0, crlf);
      if (const size_t semi = hex_sz.find(';'); semi != std::string::npos) {
        hex_sz.resize(semi);
      }
      size_t sz = 0;
      try {
        sz = std::stoull(hex_sz, nullptr, 16);
      } catch (...) {
        break;
      }
      if (sz == 0) {
        chunk_buf.clear();
        break;
      }
      if (chunk_buf.size() < crlf + 2 + sz + 2) break;
      std::string piece = chunk_buf.substr(crlf + 2, sz);
      chunk_buf.erase(0, crlf + 2 + sz + 2);
      process_sse_lines(piece);
    }
  };

  char tmp[4096];
  for (;;) {
#if defined(_WIN32)
    const int n = ::recv(sg.s, tmp, sizeof(tmp), 0);
#else
    const ssize_t n = ::recv(sg.s, tmp, sizeof(tmp), 0);
#endif
    if (n <= 0) break;
    if (!headers_done) {
      buf.append(tmp, static_cast<size_t>(n));
      const size_t hdr_end = buf.find("\r\n\r\n");
      if (hdr_end == std::string::npos) continue;
      const std::string hdrs = buf.substr(0, hdr_end);
      const size_t sp1 = hdrs.find(' ');
      if (sp1 != std::string::npos) status_code = std::atoi(hdrs.c_str() + sp1 + 1);
      std::string hdrs_lo = hdrs;
      std::transform(hdrs_lo.begin(), hdrs_lo.end(), hdrs_lo.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      is_chunked = (hdrs_lo.find("transfer-encoding: chunked") != std::string::npos);
      headers_done = true;
      std::string rest = buf.substr(hdr_end + 4);
      buf.clear();
      if (status_code != 200) {
        err_out = "CUDAXceed worker returned HTTP " + std::to_string(status_code) + ": " + rest;
        return false;
      }
      if (!rest.empty()) feed_body(rest);
    } else {
      feed_body(std::string(tmp, static_cast<size_t>(n)));
    }
  }
  return headers_done && status_code == 200;
}

struct DeviceDesc {
  int id = 0;
  std::string name;
  int cc_major = 0;
  int cc_minor = 0;
  uint64_t total_vram_bytes = 0;
};

std::vector<DeviceDesc> probe_cuda_devices() {
  std::vector<DeviceDesc> out;
#if defined(CX_IHV_USE_CUDA_RUNTIME)
  int count = 0;
  if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
    for (int i = 0; i < count; ++i) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
        DeviceDesc d;
        d.id = i;
        d.name = prop.name;
        d.cc_major = prop.major;
        d.cc_minor = prop.minor;
        d.total_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
        out.push_back(std::move(d));
      }
    }
  }
#endif
  if (out.empty()) {
    DeviceDesc fallback;
    fallback.id = 0;
    fallback.name = "NVIDIA CUDA GPU 0";
    fallback.cc_major = 8;
    fallback.cc_minor = 0;
    out.push_back(std::move(fallback));
  }
  return out;
}

struct SessionState {
  std::string scenario_name;
  std::string model_base_name;
  std::string model_path;
  std::string deps_dir;
  std::string vx_bin;
  std::string device_type = "GPU";
  std::string backend = "gpu";
  std::string tok_dir;
  std::string kv_mode = "f16";
  std::string drafter_path;
  int ctx_len = 8192;
  int max_tokens = 1024;
  int min_tokens = 1;
  int device_id = 0;
  int port = 0;
  bool no_relax = true;

  std::vector<DeviceDesc> devices;
  std::vector<uint8_t> device_list_storage;
  std::vector<uint32_t> last_output_tokens;

#if defined(_WIN32)
  HANDLE proc_handle = nullptr;
#else
  pid_t child_pid = -1;
#endif

  void stop_worker() {
#if defined(_WIN32)
    if (proc_handle != nullptr) {
      TerminateProcess(proc_handle, 0);
      WaitForSingleObject(proc_handle, 5000);
      CloseHandle(proc_handle);
      proc_handle = nullptr;
    }
#else
    if (child_pid > 0) {
      kill(child_pid, SIGTERM);
      int st = 0;
      waitpid(child_pid, &st, 0);
      child_pid = -1;
    }
#endif
    port = 0;
  }

  ~SessionState() { stop_worker(); }
};

}  // namespace
}  // namespace cx::ihv

extern "C" {

EXPORT_API unsigned API_IHV_GetAPIVersion(void) { return API_IHV_VERSION; }

EXPORT_API const struct API_IHV_Struct_t* API_IHV_Setup(const struct API_IHV_Setup_t* api) {
  if (!api || !api->ep_name) return nullptr;
  const std::string ep = api->ep_name;
  if (ep != "CUDAXceed" && ep != "cudaxceed" && ep != "IHV CUDAXceed") {
    cx::ihv::log_msg(api->context, api->logger, API_IHV_FATAL, "Unsupported EP name: " + ep);
    return nullptr;
  }

  auto* st = new cx::ihv::SessionState();
  st->scenario_name = api->scenario_name ? api->scenario_name : "txt2txt";
  st->model_path = api->model_path ? api->model_path : "";
  st->deps_dir = api->deps_dir ? api->deps_dir : "";
  if (api->api_version >= 260423 && api->model_base_name) {
    st->model_base_name = api->model_base_name;
  }

  if (api->ep_settings && api->ep_settings[0] != '\0') {
    try {
      const auto cfg = cx::ihv::json::parse(api->ep_settings);
      if (cfg.contains("vx_bin") && cfg["vx_bin"].is_string()) st->vx_bin = cfg["vx_bin"].get<std::string>();
      if (cfg.contains("device_type") && cfg["device_type"].is_string()) st->device_type = cfg["device_type"].get<std::string>();
      if (cfg.contains("backend") && cfg["backend"].is_string()) st->backend = cfg["backend"].get<std::string>();
      if (cfg.contains("tok_dir") && cfg["tok_dir"].is_string()) st->tok_dir = cfg["tok_dir"].get<std::string>();
      if (cfg.contains("device_id") && cfg["device_id"].is_number_integer()) st->device_id = cfg["device_id"].get<int>();
      if (cfg.contains("ctx") && cfg["ctx"].is_number_integer()) st->ctx_len = cfg["ctx"].get<int>();
      if (cfg.contains("min_tokens") && cfg["min_tokens"].is_number_integer()) st->min_tokens = std::max(0, cfg["min_tokens"].get<int>());
      if (cfg.contains("kv") && cfg["kv"].is_string()) st->kv_mode = cfg["kv"].get<std::string>();
      if (cfg.contains("drafter") && cfg["drafter"].is_string()) st->drafter_path = cfg["drafter"].get<std::string>();
      if (cfg.contains("no_relax") && cfg["no_relax"].is_boolean()) st->no_relax = cfg["no_relax"].get<bool>();
    } catch (const std::exception& e) {
      cx::ihv::log_msg(api->context, api->logger, API_IHV_ERROR, std::string("Invalid ep_settings JSON: ") + e.what());
      delete st;
      return nullptr;
    }
  }

  if (st->vx_bin.empty()) {
    if (const char* env_vx = std::getenv("VX_BIN"); env_vx && env_vx[0] != '\0') {
      st->vx_bin = env_vx;
    } else if (!st->deps_dir.empty()) {
#if defined(_WIN32)
      st->vx_bin = (std::filesystem::path(st->deps_dir) / "vx.exe").string();
#else
      st->vx_bin = (std::filesystem::path(st->deps_dir) / "vx").string();
#endif
    } else {
#if defined(_WIN32)
      st->vx_bin = "vx.exe";
#else
      st->vx_bin = "vx";
#endif
    }
  }

  auto* ihv = new API_IHV_Struct_t{};
  ihv->ep_name = cx::ihv::kEpName;
  ihv->device_type = st->device_type.c_str();
  ihv->version = cx::ihv::kEpVersion;
  ihv->ihv_data = st;
  ihv->api_version = API_IHV_VERSION;
  ihv->image_format = API_IHV_IMAGE_FORMAT_RGB8;
  return ihv;
}

EXPORT_API int API_IHV_EnumerateDevices(struct API_IHV_DeviceEnumeration_t* api) {
  if (!api || !api->ihv_struct || !api->ihv_struct->ihv_data) return 1;
  auto* st = static_cast<cx::ihv::SessionState*>(api->ihv_struct->ihv_data);
  st->devices = cx::ihv::probe_cuda_devices();
  const size_t bytes = sizeof(API_IHV_DeviceList_t) + st->devices.size() * sizeof(API_IHV_DeviceInfo_t);
  st->device_list_storage.assign(bytes, 0);
  auto* list = reinterpret_cast<API_IHV_DeviceList_t*>(st->device_list_storage.data());
  list->count = st->devices.size();
  for (size_t i = 0; i < st->devices.size(); ++i) {
    list->device_info_data[i].device_id = st->devices[i].id;
    std::snprintf(list->device_info_data[i].device_name, API_IHV_MAX_DEVICE_NAME_LENGTH, "%s",
                  st->devices[i].name.c_str());
  }
  api->device_list = list;
  return API_IHV_RETURN_SUCCESS;
}

EXPORT_API int API_IHV_QueryDeviceSupport(struct API_IHV_DeviceSupportQuery_t* api) {
  if (!api || !api->ihv_struct || !api->ihv_struct->ihv_data || !api->results) return 1;
  auto* st = static_cast<cx::ihv::SessionState*>(api->ihv_struct->ihv_data);
  for (size_t i = 0; i < api->count; ++i) {
    auto& r = api->results[i];
    const cx::ihv::DeviceDesc* found = nullptr;
    for (const auto& d : st->devices) {
      if (d.id == r.device_id) {
        found = &d;
        break;
      }
    }
    if (found && found->cc_major > 0 && (found->cc_major < 6 || (found->cc_major == 6 && found->cc_minor < 1))) {
      r.supported = 0;
      std::snprintf(r.reason, API_IHV_MAX_SUPPORT_REASON_LENGTH,
                    "CUDAXceed requires Compute Capability >= 6.1 (found %d.%d)", found->cc_major, found->cc_minor);
    } else {
      r.supported = 1;
      std::snprintf(r.details_json, API_IHV_MAX_SUPPORT_DETAILS_LENGTH,
                    "{\"preferred\":true,\"priority\":100,\"engine\":\"cudaxceed\",\"version\":\"%s\"}",
                    cx::ihv::kEpVersion);
    }
  }
  return API_IHV_RETURN_SUCCESS;
}

EXPORT_API int API_IHV_Init(const struct API_IHV_Init_t* api) {
  if (!api || !api->ihv_struct || !api->ihv_struct->ihv_data) return 1;
  auto* st = static_cast<cx::ihv::SessionState*>(api->ihv_struct->ihv_data);
  if (api->device_id != nullptr) st->device_id = *api->device_id;

  if (api->model_config && api->model_config[0] != '\0') {
    try {
      const auto mc = cx::ihv::json::parse(api->model_config);
      if (mc.contains("max_total_tokens") && mc["max_total_tokens"].is_number_integer()) {
        st->ctx_len = std::max(st->ctx_len, mc["max_total_tokens"].get<int>());
      }
      if (mc.contains("max_new_tokens") && mc["max_new_tokens"].is_number_integer()) {
        st->max_tokens = mc["max_new_tokens"].get<int>();
      }
    } catch (...) {
    }
  }

  st->port = cx::ihv::pick_free_loopback_port();
  std::vector<std::string> argv_list = {st->vx_bin, "serve"};
  if (!st->model_path.empty()) argv_list.push_back(st->model_path);
  argv_list.insert(argv_list.end(), {
      "--backend", st->backend,
      "--host", "127.0.0.1",
      "--port", std::to_string(st->port),
      "--ctx", std::to_string(st->ctx_len),
      "--slots", "1",
      "--no-reuse",
  });
  if (st->backend == "gpu") {
    argv_list.push_back("--device");
    argv_list.push_back(std::to_string(st->device_id));
    argv_list.push_back("--kv");
    argv_list.push_back(st->kv_mode);
  }
  if (!st->model_base_name.empty()) {
    argv_list.push_back("--model-id");
    argv_list.push_back(st->model_base_name);
  }
  if (!st->tok_dir.empty()) {
    argv_list.push_back("--tok-dir");
    argv_list.push_back(st->tok_dir);
  }
  if (st->no_relax) argv_list.push_back("--no-relax");
  if (!st->drafter_path.empty()) {
    argv_list.push_back("--drafter");
    argv_list.push_back(st->drafter_path);
  }

#if defined(_WIN32)
  std::ostringstream cmdline;
  for (size_t i = 0; i < argv_list.size(); ++i) {
    if (i > 0) cmdline << ' ';
    cmdline << '"';
    for (char ch : argv_list[i]) {
      if (ch == '"') cmdline << '\\';
      cmdline << ch;
    }
    cmdline << '"';
  }
  std::string cmd_str = cmdline.str();
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  if (!CreateProcessA(nullptr, cmd_str.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
    cx::ihv::log_msg(api->context, api->logger, API_IHV_ERROR, "Failed to launch CUDAXceed worker: " + cmd_str);
    return 1;
  }
  CloseHandle(pi.hThread);
  st->proc_handle = pi.hProcess;
#else
  pid_t pid = fork();
  if (pid < 0) return 1;
  if (pid == 0) {
    std::vector<char*> cargv;
    cargv.reserve(argv_list.size() + 1);
    for (auto& s : argv_list) cargv.push_back(s.data());
    cargv.push_back(nullptr);
    execvp(cargv[0], cargv.data());
    _exit(127);
  }
  st->child_pid = pid;
#endif

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
  while (std::chrono::steady_clock::now() < deadline) {
    if (cx::ihv::http_get_ok(st->port, "/health")) {
      cx::ihv::log_msg(api->context, api->logger, API_IHV_INFO,
                       "CUDAXceed worker ready on 127.0.0.1:" + std::to_string(st->port));
      return API_IHV_RETURN_SUCCESS;
    }
#if defined(_WIN32)
    if (st->proc_handle != nullptr && WaitForSingleObject(st->proc_handle, 0) == WAIT_OBJECT_0) {
      DWORD exit_code = 0;
      GetExitCodeProcess(st->proc_handle, &exit_code);
      cx::ihv::log_msg(api->context, api->logger, API_IHV_ERROR,
                       "CUDAXceed worker exited before becoming ready (code=" + std::to_string(exit_code) + ")");
      st->stop_worker();
      return 1;
    }
#else
    if (st->child_pid > 0) {
      int wstatus = 0;
      if (waitpid(st->child_pid, &wstatus, WNOHANG) == st->child_pid) {
        st->child_pid = -1;
        cx::ihv::log_msg(api->context, api->logger, API_IHV_ERROR,
                         "CUDAXceed worker exited before becoming ready (status=" + std::to_string(wstatus) + ")");
        st->port = 0;
        return 1;
      }
    }
#endif
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  cx::ihv::log_msg(api->context, api->logger, API_IHV_ERROR, "Timed out waiting for CUDAXceed /health");
  st->stop_worker();
  return 1;
}

EXPORT_API int API_IHV_Prepare(const struct API_IHV_Simple_t* api) {
  return (api && api->ihv_struct && api->ihv_struct->ihv_data) ? API_IHV_RETURN_SUCCESS : 1;
}

EXPORT_API int API_IHV_Infer(struct API_IHV_Infer_t* api) {
  if (!api || !api->ihv_struct || !api->ihv_struct->ihv_data || !api->io_data) return 1;
  auto* st = static_cast<cx::ihv::SessionState*>(api->ihv_struct->ihv_data);
  if (api->io_data->callback.type != API_IHV_CB_Token || !api->io_data->callback.function ||
      !api->io_data->callback.object) {
    cx::ihv::log_msg(api->context, api->logger, API_IHV_ERROR, "Invalid token callback in API_IHV_Infer");
    return 1;
  }

  if (api->io_data->input_size > 0 && api->io_data->input == nullptr) {
    cx::ihv::log_msg(api->context, api->logger, API_IHV_ERROR, "Null input pointer with non-zero input_size");
    return 1;
  }

  const auto* in_toks = static_cast<const uint32_t*>(api->io_data->input);
  cx::ihv::json prompt_arr = cx::ihv::json::array();
  for (unsigned i = 0; i < api->io_data->input_size; ++i) {
    prompt_arr.push_back(in_toks[i]);
  }

  cx::ihv::json payload = {
      {"prompt", std::move(prompt_arr)},
      {"max_tokens", st->max_tokens},
      {"min_tokens", std::min(st->min_tokens, st->max_tokens)},
      {"temperature", 0.0},
      {"top_p", 1.0},
      {"seed", 42},
      {"stream", true},
      {"vx_reuse", false},
      {"vx_return_token_ids", true},
  };

  using TokenCb = void (*)(void*, uint32_t);
  auto cb = reinterpret_cast<TokenCb>(api->io_data->callback.function);
  void* cb_obj = api->io_data->callback.object;
  st->last_output_tokens.clear();
  st->last_output_tokens.reserve(static_cast<size_t>(std::max(64, st->max_tokens)));

  std::string err;
  const bool ok = cx::ihv::http_post_sse_completions(
      st->port,
      payload.dump(),
      [&](uint32_t tok_id) {
        st->last_output_tokens.push_back(tok_id);
        cb(cb_obj, tok_id);
      },
      err);
  if (!ok) {
    cx::ihv::log_msg(api->context, api->logger, API_IHV_ERROR, err);
    return 1;
  }

  api->io_data->output = st->last_output_tokens.data();
  api->io_data->output_size = static_cast<unsigned>(st->last_output_tokens.size());
  return API_IHV_RETURN_SUCCESS;
}

EXPORT_API int API_IHV_Reset(const struct API_IHV_Simple_t* api) {
  return (api && api->ihv_struct && api->ihv_struct->ihv_data) ? API_IHV_RETURN_SUCCESS : 1;
}

EXPORT_API int API_IHV_Deinit(const struct API_IHV_Deinit_t* api) {
  if (!api || !api->ihv_struct || !api->ihv_struct->ihv_data) return 1;
  auto* st = static_cast<cx::ihv::SessionState*>(api->ihv_struct->ihv_data);
  st->stop_worker();
  st->last_output_tokens.clear();
  return API_IHV_RETURN_SUCCESS;
}

EXPORT_API void API_IHV_Release(const struct API_IHV_Release_t* api) {
  if (!api || !api->ihv_struct) return;
  auto* st = static_cast<cx::ihv::SessionState*>(api->ihv_struct->ihv_data);
  delete st;
  delete const_cast<API_IHV_Struct_t*>(api->ihv_struct);
}

}  // extern "C"

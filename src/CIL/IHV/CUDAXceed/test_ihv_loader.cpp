// Dynamic-loader C ABI test harness for IHV_CUDAXceed (MLPerf Client API_IHV_VERSION 260929).
// Exercises all 10 exported symbols via LoadLibraryA (Windows) or dlopen (Linux).

#include "IHV.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
using LibHandle = HMODULE;
static LibHandle open_lib(const char* p) { return LoadLibraryA(p); }
static void* get_sym(LibHandle h, const char* name) { return reinterpret_cast<void*>(GetProcAddress(h, name)); }
static void close_lib(LibHandle h) { if (h) FreeLibrary(h); }
#else
#include <dlfcn.h>
using LibHandle = void*;
static LibHandle open_lib(const char* p) { return dlopen(p, RTLD_NOW); }
static void* get_sym(LibHandle h, const char* name) { return dlsym(h, name); }
static void close_lib(LibHandle h) { if (h) dlclose(h); }
#endif

namespace {

void test_logger(void* /*ctx*/, API_IHV_LogLevel level, const char* message) {
  const char* tag = (level == API_IHV_ERROR || level == API_IHV_FATAL) ? "ERR" : "INF";
  std::fprintf(stderr, "[IHV-%s] %s\n", tag, message ? message : "");
}

struct TokenCollector {
  std::chrono::steady_clock::time_point t_start;
  bool got_first = false;
  double ttft_ms = 0.0;
  std::vector<uint32_t> tokens;
};

void token_cb(void* obj, uint32_t tok) {
  auto* tc = static_cast<TokenCollector*>(obj);
  if (!tc->got_first) {
    tc->got_first = true;
    tc->ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc->t_start).count();
  }
  tc->tokens.push_back(tok);
}

template <typename Fn>
bool load_fn(LibHandle h, const char* name, Fn& out) {
  void* p = get_sym(h, name);
  if (!p) {
    std::fprintf(stderr, "FAIL: missing exported symbol %s\n", name);
    return false;
  }
  out = reinterpret_cast<Fn>(p);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "Usage: %s <ihv_lib_path> <model_path_or_dash> <ep_settings_json>\n", argv[0]);
    return 2;
  }
  const char* lib_path = argv[1];
  const char* model_path = argv[2];
  const char* ep_settings = argv[3];

  LibHandle h = open_lib(lib_path);
  if (!h) {
    std::fprintf(stderr, "FAIL: could not load shared library: %s\n", lib_path);
    return 1;
  }

  API_IHV_GetAPIVersion_func fn_ver = nullptr;
  API_IHV_Setup_func fn_setup = nullptr;
  API_IHV_EnumerateDevices_func fn_enum = nullptr;
  API_IHV_QueryDeviceSupport_func fn_query = nullptr;
  API_IHV_Init_func fn_init = nullptr;
  API_IHV_Prepare_func fn_prepare = nullptr;
  API_IHV_Infer_func fn_infer = nullptr;
  API_IHV_Reset_func fn_reset = nullptr;
  API_IHV_Deinit_func fn_deinit = nullptr;
  API_IHV_Release_func fn_release = nullptr;

  bool ok = true;
  ok &= load_fn(h, "API_IHV_GetAPIVersion", fn_ver);
  ok &= load_fn(h, "API_IHV_Setup", fn_setup);
  ok &= load_fn(h, "API_IHV_EnumerateDevices", fn_enum);
  ok &= load_fn(h, "API_IHV_QueryDeviceSupport", fn_query);
  ok &= load_fn(h, "API_IHV_Init", fn_init);
  ok &= load_fn(h, "API_IHV_Prepare", fn_prepare);
  ok &= load_fn(h, "API_IHV_Infer", fn_infer);
  ok &= load_fn(h, "API_IHV_Reset", fn_reset);
  ok &= load_fn(h, "API_IHV_Deinit", fn_deinit);
  ok &= load_fn(h, "API_IHV_Release", fn_release);
  if (!ok) {
    close_lib(h);
    return 1;
  }

  const unsigned ver = fn_ver();
  if (ver != API_IHV_VERSION) {
    std::fprintf(stderr, "FAIL: API_IHV_GetAPIVersion=%u expected=%u\n", ver, API_IHV_VERSION);
    close_lib(h);
    return 1;
  }
  std::printf("[PASS] API_IHV_GetAPIVersion = %u\n", ver);

  const char* eff_model = (model_path && std::strcmp(model_path, "-") != 0) ? model_path : "";
  const API_IHV_Setup_t setup_arg{
      API_IHV_VERSION,
      nullptr,
      test_logger,
      "2.5.0",
      "CUDAXceed",
      "txt2txt",
      eff_model,
      "",
      ep_settings,
      "cudaxceed-test",
  };

  const API_IHV_Struct_t* ihv = fn_setup(&setup_arg);
  if (!ihv) {
    std::fprintf(stderr, "FAIL: API_IHV_Setup returned nullptr\n");
    close_lib(h);
    return 1;
  }
  std::printf("[PASS] API_IHV_Setup -> ep=%s version=%s device_type=%s\n",
              ihv->ep_name ? ihv->ep_name : "", ihv->version ? ihv->version : "",
              ihv->device_type ? ihv->device_type : "");

  API_IHV_DeviceEnumeration_t enum_arg{nullptr, test_logger, ihv, nullptr};
  if (fn_enum(&enum_arg) != API_IHV_RETURN_SUCCESS || !enum_arg.device_list || enum_arg.device_list->count == 0) {
    std::fprintf(stderr, "FAIL: API_IHV_EnumerateDevices failed\n");
    close_lib(h);
    return 1;
  }
  std::printf("[PASS] API_IHV_EnumerateDevices -> count=%zu dev0=(%d: %s)\n",
              enum_arg.device_list->count,
              enum_arg.device_list->device_info_data[0].device_id,
              enum_arg.device_list->device_info_data[0].device_name);

  API_IHV_DeviceSupport_t qres{};
  qres.device_id = enum_arg.device_list->device_info_data[0].device_id;
  std::snprintf(qres.device_name, API_IHV_MAX_DEVICE_NAME_LENGTH, "%s",
                enum_arg.device_list->device_info_data[0].device_name);
  qres.supported = 1;
  std::snprintf(qres.details_json, API_IHV_MAX_SUPPORT_DETAILS_LENGTH, "{}");
  API_IHV_DeviceSupportQuery_t qarg{nullptr, test_logger, ihv, 1, &qres};
  if (fn_query(&qarg) != API_IHV_RETURN_SUCCESS || qres.supported != 1) {
    std::fprintf(stderr, "FAIL: API_IHV_QueryDeviceSupport supported=%d reason=%s\n", qres.supported, qres.reason);
    close_lib(h);
    return 1;
  }
  std::printf("[PASS] API_IHV_QueryDeviceSupport -> supported=%d details=%s\n", qres.supported, qres.details_json);

  API_IHV_DeviceID_t dev_id = qres.device_id;
  const API_IHV_Init_t init_arg{
      nullptr,
      test_logger,
      ihv,
      "{\"max_total_tokens\":4096,\"max_new_tokens\":12}",
      &dev_id,
  };
  if (fn_init(&init_arg) != API_IHV_RETURN_SUCCESS) {
    std::fprintf(stderr, "FAIL: API_IHV_Init failed\n");
    const API_IHV_Release_t rel_arg{nullptr, test_logger, ihv};
    fn_release(&rel_arg);
    close_lib(h);
    return 1;
  }
  std::printf("[PASS] API_IHV_Init (vx serve worker ready)\n");

  const API_IHV_Simple_t simple_arg{nullptr, test_logger, ihv};
  if (fn_prepare(&simple_arg) != API_IHV_RETURN_SUCCESS) {
    std::fprintf(stderr, "FAIL: API_IHV_Prepare failed\n");
    return 1;
  }
  std::printf("[PASS] API_IHV_Prepare\n");

  std::vector<uint32_t> prompt = {1, 2, 3, 4, 5};
  TokenCollector collector{};
  collector.t_start = std::chrono::steady_clock::now();

  API_IHV_IO_Data_t io{
      prompt.data(),
      static_cast<unsigned>(prompt.size()),
      nullptr,
      0,
      API_IHV_Callback_t{API_IHV_CB_Token, &collector, reinterpret_cast<void*>(token_cb)},
      nullptr,
      0,
      nullptr,
      0,
  };

  API_IHV_Infer_t infer_arg{nullptr, test_logger, ihv, &io};
  if (fn_infer(&infer_arg) != API_IHV_RETURN_SUCCESS) {
    std::fprintf(stderr, "FAIL: API_IHV_Infer failed\n");
    const API_IHV_Deinit_t de_arg{nullptr, test_logger, ihv};
    fn_deinit(&de_arg);
    const API_IHV_Release_t rel_arg{nullptr, test_logger, ihv};
    fn_release(&rel_arg);
    close_lib(h);
    return 1;
  }
  if (io.output == nullptr || io.output_size == 0 || io.output_size != collector.tokens.size()) {
    std::fprintf(stderr, "FAIL: Infer output mismatch (output_size=%u, cb_tokens=%zu)\n",
                 io.output_size, collector.tokens.size());
    return 1;
  }
  const auto* out_ptr = static_cast<const uint32_t*>(io.output);
  for (size_t i = 0; i < collector.tokens.size(); ++i) {
    if (out_ptr[i] != collector.tokens[i]) {
      std::fprintf(stderr, "FAIL: token[%zu] mismatch: output=%u cb=%u\n", i, out_ptr[i], collector.tokens[i]);
      return 1;
    }
  }
  std::printf("[PASS] API_IHV_Infer -> tokens=%u ttft=%.2fms first_tok=%u last_tok=%u\n",
              io.output_size, collector.ttft_ms, out_ptr[0], out_ptr[io.output_size - 1]);

  if (fn_reset(&simple_arg) != API_IHV_RETURN_SUCCESS) {
    std::fprintf(stderr, "FAIL: API_IHV_Reset failed\n");
    return 1;
  }
  std::printf("[PASS] API_IHV_Reset\n");

  const API_IHV_Deinit_t de_arg{nullptr, test_logger, ihv};
  if (fn_deinit(&de_arg) != API_IHV_RETURN_SUCCESS) {
    std::fprintf(stderr, "FAIL: API_IHV_Deinit failed\n");
    return 1;
  }
  std::printf("[PASS] API_IHV_Deinit\n");

  const API_IHV_Release_t rel_arg{nullptr, test_logger, ihv};
  fn_release(&rel_arg);
  std::printf("[PASS] API_IHV_Release\n");

  close_lib(h);
  std::printf("=== ALL 10 IHV_CUDAXceed C ABI LIFECYCLE CHECKS PASSED ===\n");
  return 0;
}

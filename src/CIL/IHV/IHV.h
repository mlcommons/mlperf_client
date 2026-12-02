#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @file IHV.h
 *
 * @brief IHV API for benchmarking tool
 *
 * @details file defines the API for IHV libraries to be used with the
 * benchmarking tool. The benchmarking tool will load the IHV library at
 * runtime, and call the functions defined in this file to interact with the IHV
 * library. The IHV library should implement these functions to run inference on
 * the model, and return the output. The IHV library should also log messages
 * using the logger function provided in the API. The IHV library should return
 * API_IHV_RETURN_SUCCESS on success, and non-zero on failure. The IHV library
 * should not exit the process on failure, but should return an error code to
 * the benchmarking tool.
 *
 * The API is C-compatible. It defines functions that need to be implemented
 * by the IHV, mostly doing:
 * - Check API version, ensure compatibility,
 * - Parsing configuration provided in Config.json for this specific EP,
 * - Return device type going to be used, and EP name,
 * - Check if the model format can be loaded by the IHV, and if the EP is
 * supported by the IHV library.
 * - Define EPs handled by the IHV library.
 * - Setting up possible other dependencies needed to create an inference
 * session, like loading the model, setting up input/output tensors, etc.
 * - Creates IHV data, to be used on each call to the IHV code, stored by the
 * main app when the library is in memory.
 * - Creating inference session i.e. load the model and setting up input/output
 * tensors,
 * - Running single inference (iterations are handled by the main executable),
 * - Possible cleanup after benchmark,
 * - Releasing any resources, freeing memory, to safely unload the library.
 *
 * Each call to the IHV library is provided with a basic C struct, which gives
 * a pointer to the logger function used for the model (e.g. Llama2). The IHV
 * does not need to implement any custom logging functionality, and should not
 * use console output directly.
 *
 */

/**
 * @def API_IHV_VERSION
 *
 * @brief API version defined using Year, Month, Day format.
 */
#define API_IHV_VERSION 260929

/**
 * @enum API_IHV_LogLevel
 *
 * @brief Enumerates log levels for API's logging function, describing the
 * severity of the log message.
 *
 * @details Logs will be stored in a file inside Logs folder, depending on model
 * name.
 */
enum API_IHV_LogLevel {
  /**
   * @brief Logs informational messages.
   */
  API_IHV_INFO,
  /**
   * @brief Logs warning messages, indicating potential issues, but won't stop
   * the benchmark.
   */
  API_IHV_WARNING,
  /**
   * @brief Logs error messages, stops the benchmark.
   */
  API_IHV_ERROR,
  /**
   * @brief Logs fatal messages, indicating critical issues that stop the
   * benchmark.
   */
  API_IHV_FATAL,
};

/**
 * @typedef API_IHV_Logger_func
 *
 * @brief Function pointer type for logging purposes.
 *
 * @details This function is used throughout the API to report logs. The
 * function takes a context pointer, log level, and message string as input. The
 * context pointer is used internally, and must be the same as the context
 * pointer passed to the API structs by the caller.
 */
typedef void (*const API_IHV_Logger_func)(void *context, API_IHV_LogLevel level,
                                          const char *message);

/**
 * @typedef API_IHV_Token_Callback_func
 *
 * @bried Token callback function
 */
typedef void (*const API_IHV_Token_Callback_func)(void *obj, uint32_t token);

/**
 * @enum API_IHV_ImageStep_Phase
 *
 * @brief Phase of image generation reported via the image-step callback.
 */
enum API_IHV_ImageStep_Phase {
  API_IHV_ImageStep_Start, /**< Generation beginning (step=0, total_steps=N) */
  API_IHV_ImageStep_Step,  /**< Denoising step completed (step=1..N) */
  API_IHV_ImageStep_End,   /**< Generation finished (step=N, total_steps=N) */
  API_IHV_ImageStep_Submodule, /**< Submodule forward pass completed
                                  (submodule, duration_ms) */
};

/**
 * @struct API_IHV_ImageStep_Event_t
 *
 * @brief Event payload for the image-step callback.
 *
 * Carries either per-step lifecycle information (Start/Step/End) or a
 * completed submodule forward-pass duration. Field validity per phase:
 *   - Start:     step=0, total_steps=N
 *   - Step:      step=1..N, total_steps=N
 *   - End:       step=N, total_steps=N
 *   - Submodule: submodule != NULL, duration_ms
 *
 * `submodule` is a NUL-terminated string owned by the IHV for the duration
 * of the call. `duration_ms` is the wall-clock duration of the submodule
 * forward pass measured on the device with appropriate synchronization
 * (e.g. CUDA events, MPS sync), or host-clock as a fallback.
 */
struct API_IHV_ImageStep_Event_t {
  API_IHV_ImageStep_Phase phase;
  unsigned step;
  unsigned total_steps;
  const char *submodule;
  double duration_ms;
};

/**
 * @typedef API_IHV_ImageStep_Callback_func
 *
 * @brief Callback invoked by the IHV during image generation to report
 *        lifecycle phases, per-step progress, and submodule timings.
 */
typedef void (*const API_IHV_ImageStep_Callback_func)(
    void *obj, const struct API_IHV_ImageStep_Event_t *event);

/**
 * @struct API_IHV_Struct_t
 *
 * @brief Structure defining the IHV configuration, references IHV-specific
 * information.
 *
 * @details This is used in all API functions to provide pointer to the
 * IHV's data. IHV's can use this struct to store custom data during setup. The
 * IHV should return a pointer to this struct in the Setup() function.
 */
struct API_IHV_Struct_t {
  /**
   * @brief The Name of the execution provider.
   */
  const char *ep_name;

  /**
   * @brief The Type of device (e.g., CPU, GPU, NPU), that will be used for
   * inference.
   */
  const char *device_type;

  /**
   * @brief Version of the IHV library.
   */
  const char *version;

  /**
   * @brief Pointer to custom data for IHV's use, allowing flexibility for
   * additional context, e.g. pointer to a singleton object.
   */
  void *ihv_data;

  // --- Fields below were added in API version 260423 ---

  /**
   * @brief API protocol version supported by this IHV.
   *
   * IHVs should set this to API_IHV_VERSION they were compiled against.
   * The harness uses this to determine which Setup_t fields the IHV
   * understands (e.g. model_base_name, scenario_name).
   * Old IHVs that do not set this field will have it default-initialized
   * to 0, signaling pre-260423 protocol.
   */
  unsigned api_version;

  // --- Fields below were added in API version 260923 ---

  /**
   * @brief img2txt only: the API_IHV_Image_Format this IHV wants its images
   * in. Left at 0 (RGB8) by IHVs that do not set it. PNG receives a PNG
   * dataset file's bytes untouched. Any other conversion (decode to RGB8,
   * re-encode of a non-PNG file to PNG) runs in the harness inside the timed
   * window, so it is part of TTFT.
   */
  unsigned image_format;
};

/**
 * @struct API_IHV_Setup_t
 *
 * @brief Structure for API setup information to initialize the IHV library and
 * configure initial settings.
 */
struct API_IHV_Setup_t {
  /**
   * @brief API version to ensure compatibility. Read-only.
   */
  const unsigned api_version;

  /**
   * @brief Context for the logger function. Read-only.
   */
  void *context;

  /**
   * @brief Function pointer to the logger function. Read-only.
   */
  API_IHV_Logger_func logger;

  /**
   * @brief Version of the executable that is using this API. Read-only.
   */
  const char *executable_version;

  /**
   * @brief Name of the execution provider expected to be run by the IHV
   * library. Read-only.
   */
  const char *ep_name;

  /**
   * @brief Canonical scenario name (e.g. "txt2txt") or one of its aliases
   * (e.g. "llama3", "phi4mini", "qwen3"). Read-only.
   *
   * This slot was named `model_name` in the pre-260423 ABI: old IHVs at that
   * offset see the value as a "model name" and dispatch against their family
   * alias list, which by design matches the scenario aliases above. New IHVs
   * (those exporting `API_IHV_GetAPIVersion`) consume it as the scenario name.
   */
  const char *scenario_name;

  /**
   * @brief Filesystem path to the model. Read-only.
   */
  const char *model_path;

  /**
   * @brief Filesystem path to the additional dependencies directory. Read-only.
   */
  const char *deps_dir;

  /**
   * @brief Execution provider settings in JSON string format. Read-only.
   */
  const char *ep_settings;

  // --- Fields below were added in API version 260423 ---
  // IHV implementations compiled against older API versions will not see
  // these fields. The harness uses presence of the `API_IHV_GetAPIVersion`
  // export to decide whether the IHV understands them.

  /**
   * @brief Unique, machine-readable model identifier
   * (e.g. "qwen_3_8b"). Read-only.
   *
   * IHVs that need a coarser-grained "model family" string for internal
   * dispatch must derive it from this field themselves; the harness no
   * longer provides one.
   */
  const char *model_base_name;
};

/**
 * @brief Device ID.
 */
typedef int API_IHV_DeviceID_t;

/**
 * @struct API_IHV_Init_t
 *
 * @brief Structure for initializing the IHV library and setting up the
 * session.
 *
 * @details This structure passed to the Init() function to initialize the
 * session or benchmark. Prepares for model loading and resource allocation.
 * This can be used to load the model, allocate necessary memory for
 * inference, setup input/output layers, etc.
 */
struct API_IHV_Init_t {
  /**
   * @brief Context for the logger function. Read-only.
   */
  void *context;

  /**
   * @brief Function pointer to the logger function. Read-only.
   */
  API_IHV_Logger_func logger;

  /**
   * @brief Pointer to IHV configuration set up earlier.
   */
  const struct API_IHV_Struct_t *const ihv_struct;

  /**
   * @brief Model configuration parameters for the llama2.
   */
  const char *model_config;

  /**
   * @brief Optional device ID. NULL for default device.
   */
  const API_IHV_DeviceID_t *device_id;
};

/**
 * @enum API_IHV_Callback_Type
 *
 * @brief Type of callback function provided to IHV library.
 */
enum API_IHV_Callback_Type {
  API_IHV_CB_None,
  API_IHV_CB_Token,      // API_IHV_Token_Callback_func
  API_IHV_CB_ImageStep,  // API_IHV_ImageStep_Callback_func
};

/**
 * @struct API_IHV_Callback_t
 *
 * @bried Callback information structure.
 */
struct API_IHV_Callback_t {
  /**
   * @brief Callback function specification provided as function field.
   */
  API_IHV_Callback_Type type;

  /**
   * @brief Object instance that provided callback function.
   */
  void *object;

  /**
   * @brief Callback function pointer.
   */
  void *function;
};

/**
 * @enum API_IHV_Image_Format
 * @brief How the harness hands images to the IHV. Declared once at setup via
 *        API_IHV_Struct_t::image_format. Added in API version 260923.
 */
enum API_IHV_Image_Format {
  /** Raw RGB8, row-major, no row padding. The default. */
  API_IHV_IMAGE_FORMAT_RGB8 = 0,
  /** PNG-encoded bytes. */
  API_IHV_IMAGE_FORMAT_PNG = 1,
};

/**
 * @struct API_IHV_Image_t
 * @brief One image (or video frame) and the span of placeholder tokens in
 *        API_IHV_IO_Data_t::input that its embeddings replace.
 *        Added in API version 260923. img2txt only.
 */
struct API_IHV_Image_t {
  /**
   * @brief Pixel width.
   */
  uint32_t width;
  /**
   * @brief Pixel height.
   */
  uint32_t height;
  /**
   * @brief Always 3.
   */
  uint32_t channels;
  /**
   * @brief Image bytes in the format the IHV asked for; harness-owned, valid
   * during API_IHV_Infer.
   */
  const uint8_t *data;
  /**
   * @brief Bytes in data: width * height * channels for RGB8, the encoded size
   * for PNG.
   */
  uint32_t data_size;
  /**
   * @brief Index into input[] of the first placeholder token.
   */
  uint32_t token_offset;
  /**
   * @brief Consecutive placeholder tokens; the EP must produce exactly this
   * many embeddings.
   */
  uint32_t token_count;
  /**
   * @brief Ordinal of the clip within the prompt; 0 for still images.
   */
  uint32_t clip_index;
  /**
   * @brief Ordinal within the clip; 0 for still images.
   */
  uint32_t frame_index;
  /**
   * @brief Frame time within the clip; 0 for still images.
   */
  double timestamp_sec;
};

/**
 * @struct API_IHV_IO_Data_t
 *
 * @brief Structure for inferencing IO data.
 *
 * @details This struct is used to pass input data to the IHV library and get
 * the output data.
 */
struct API_IHV_IO_Data_t {
  /**
   * @brief Input data, read-only.
   *         - txt2txt: array of uint32_t tokens
   *         - txt2img: JSON string ({"prompt":"...", ...})
   *         - img2txt: array of uint32_t tokens, image placeholders already
   *                    expanded; see `images`
   */
  const void *const input;

  /**
   * @brief Size of input data.
   *         - txt2txt: number of input (uint32_t) tokens
   *         - txt2img: JSON string length in bytes
   *         - img2txt: number of input (uint32_t) tokens, including the
   *                    expanded image placeholders
   */
  const unsigned input_size;

  /**
   * @brief Output data allocated by the IHV library, could be a pointer to a
   * buffer which is kept alive by the IHV library until Deinit() is called.
   */
  const void *output;

  /**
   * @brief Size of output data
   *         - txt2txt: number of tokens with timestamps
   *         - txt2img: raw RGB pixel buffer size in bytes (width*height*3)
   */
  unsigned output_size;

  /**
   * @brief Callback info.
   */
  struct API_IHV_Callback_t callback;

  // --- Fields below were added in API version 260923 ---

  /**
   * @brief img2txt only: decoded images whose embeddings replace the
   * placeholder spans in `input`. NULL / 0 for every other scenario.
   */
  const struct API_IHV_Image_t *images;
  unsigned image_count;

  // --- Fields below were added in API version 261002 ---

  /**
   * img2txt only: chat-template-rendered prompt before image-token expansion.
   * Harness-owned and valid for the duration of API_IHV_Infer.
   */
  const char *prompt;
  /** Number of bytes in prompt; zero for other scenarios. */
  unsigned prompt_size;
};

/**
 * @struct API_IHV_Infer_t
 * @brief Structure for inferencing function.
 *
 * @details The struct is used to transfer the IO data alongside with
 * resources necessary for interacting with the IHV.
 */
struct API_IHV_Infer_t {
  /**
   * @brief Context for the logger function. Read-only.
   */
  void *const context;

  /**
   * @brief Function pointer to the logger function. Read-only.
   */
  API_IHV_Logger_func logger;

  /**
   * @brief Pointer to hardware information struct created during setup.
   */
  const struct API_IHV_Struct_t *const ihv_struct;

  /**
   * @brief Pointer to the IO data
   */
  struct API_IHV_IO_Data_t *const io_data;
};

/**
 * @struct API_IHV_Deinit_t
 *
 * @brief Structure for deinitializing the session. This is called to clean up
 * resources post-inference.
 *
 * @details After inferencing is done on all iterations, the benchmarking tool
 * will call the Deinit() function with this struct to cleanup inference
 * resources. At this point, the IHV library should release all resources
 * allocated during Init(). The IHV library should not release the resources
 * allocated during Setup(). This is a good place to release output buffers
 * returned from Infer().
 *
 */
struct API_IHV_Deinit_t {
  /**
   * @brief Context for the logger function. Read-only.
   */
  void *context;
  /**
   * @brief  Function pointer to the logger function.
   */
  API_IHV_Logger_func logger;
  /**
   * @brief Pointer to IHV configuration.
   */
  const struct API_IHV_Struct_t *const ihv_struct;
};

/**
 * @struct API_IHV_Release_t
 *
 * @brief Structure used by Release() function, for releasing all resources.
 *
 * @details After the benchmarking is done, the benchmarking tool will call
 * the release function with this struct, to release all resources allocated
 * during setup, and unload the IHV library.
 */
struct API_IHV_Release_t {
  /**
   * @brief Context for the logger function.
   */
  void *context;
  /**
   * @brief Function pointer to the logger function.
   */
  API_IHV_Logger_func logger;

  /**
   * @brief Pointer to IHV configuration to be deleted by the IHV library.
   */
  const struct API_IHV_Struct_t *const ihv_struct;
};

struct API_IHV_Simple_t {
  /**
   * @brief Context for the logger function. Read-only.
   */
  void *context;
  /**
   * @brief  Function pointer to the logger function.
   */
  API_IHV_Logger_func logger;
  /**
   * @brief Pointer to IHV configuration.
   */
  const struct API_IHV_Struct_t *const ihv_struct;
};

#define API_IHV_MAX_DEVICE_NAME_LENGTH 256

struct API_IHV_DeviceInfo_t {
  /**
   * @brief Device ID.
   */
  API_IHV_DeviceID_t device_id;

  /**
   * @brief Full device name.
   */
  char device_name[API_IHV_MAX_DEVICE_NAME_LENGTH];
};

struct API_IHV_DeviceList_t {
  /**
   * @brief Number of available devices.
   */
  size_t count;

  /**
   * @brief Device info data.
   */
  API_IHV_DeviceInfo_t device_info_data[];
};

struct API_IHV_DeviceEnumeration_t {
  /**
   * @brief Context for the logger function. Read-only.
   */
  void *context;
  /**
   * @brief  Function pointer to the logger function.
   */
  API_IHV_Logger_func logger;
  /**
   * @brief Pointer to IHV configuration.
   */
  const struct API_IHV_Struct_t *const ihv_struct;
  /**
   * @brief Pointer to the list with available devices. Read-only.
   *
   * @details buffer will be allocated on the first call to device
   * enumeration function and kept alive until Deinit() is called.
   */
  const struct API_IHV_DeviceList_t *device_list;
};

#define API_IHV_MAX_SUPPORT_REASON_LENGTH 256
#define API_IHV_MAX_SUPPORT_DETAILS_LENGTH 1024

/**
 * @struct API_IHV_DeviceSupport_t
 *
 * @brief One device's answer to API_IHV_QueryDeviceSupport (API 260929).
 *
 * @details The harness fills `device_id` and `device_name` from
 * EnumerateDevices, pre-sets `supported` to 1 and `details_json` to "{}", and
 * zeroes `reason`. The IHV fills the rest.
 *
 * Frozen layout: `results` is an array, so this struct never gains fields
 * (that would change the stride older IHVs index with). Anything new goes into
 * `details_json`.
 */
struct API_IHV_DeviceSupport_t {
  /**
   * @brief Device ID reported by EnumerateDevices. Read-only.
   */
  API_IHV_DeviceID_t device_id;

  /**
   * @brief Device name reported by EnumerateDevices. Read-only.
   */
  char device_name[API_IHV_MAX_DEVICE_NAME_LENGTH];

  /**
   * @brief 1 if this configuration can run on the device, 0 otherwise.
   */
  int supported;

  /**
   * @brief Human-readable reason when unsupported, e.g.
   * "requires X2 Elite, found X1E-80-100". NUL-terminated.
   */
  char reason[API_IHV_MAX_SUPPORT_REASON_LENGTH];

  /**
   * @brief JSON object with IHV-defined details. "preferred" (bool) and
   * "priority" (int, higher wins) are reserved for ranking configurations
   * when several are supported. NUL-terminated.
   */
  char details_json[API_IHV_MAX_SUPPORT_DETAILS_LENGTH];
};

/**
 * @struct API_IHV_DeviceSupportQuery_t
 *
 * @brief Argument of API_IHV_QueryDeviceSupport.
 */
struct API_IHV_DeviceSupportQuery_t {
  /**
   * @brief Context for the logger function. Read-only.
   */
  void *context;
  /**
   * @brief Function pointer to the logger function. Read-only.
   */
  API_IHV_Logger_func logger;
  /**
   * @brief Pointer to IHV configuration set up earlier.
   */
  const struct API_IHV_Struct_t *const ihv_struct;
  /**
   * @brief Number of entries in `results`. Read-only.
   */
  size_t count;
  /**
   * @brief One entry per enumerated device; see API_IHV_DeviceSupport_t.
   */
  struct API_IHV_DeviceSupport_t *results;
};

/**
 * @def API_IHV_RETURN_SUCCESS
 *
 * @brief Macro for successful return status.
 */
#define API_IHV_RETURN_SUCCESS 0

/**
 * @name IHV API Functions
 * @{
 *
 * @brief Function prototypes that must be implemented by the IHV vendor.
 *
 * @details The benchmarking tool will call these functions to interact with the
 * IHV library. The IHV library should implement these functions, and export
 * them in the shared library. The benchmarking tool will load the shared
 * library at runtime, and call these functions to interact with the IHV
 * library.
 *
 * The benchmarking tool will call the functions in the following order:
 * 1. API_IHV_GetAPIVersion()
 * 2. API_IHV_Setup()
 * 3. API_IHV_EnumerateDevices()
 * 4. API_IHV_QueryDeviceSupport()   (optional export, API 260929)
 * 5. API_IHV_Init()
 * 6. loop:
 *   6.1 API_IHV_Prepare()
 *   6.2 API_IHV_Infer()
 *   6.3 API_IHV_Reset()
 * 7. API_IHV_Deinit()
 * 8. API_IHV_Release()
 *
 * Versioning: structs are append-only; fields added in a later version are
 * filled by the harness only for IHVs reporting that version, and read by an
 * IHV only when API_IHV_Setup_t::api_version is at least that version. New
 * functions are optional exports detected by symbol presence; when absent the
 * harness keeps its previous behavior. See docs/IHV_API.md.
 */
/**
 * @typedef API_IHV_GetAPIVersion_func
 *
 * @brief Function pointer type for the GetAPIVersion function.
 *
 * @details GetAPIVersion returns the API protocol version the IHV was compiled
 * against (`API_IHV_VERSION`). The harness uses the presence of this exported
 * symbol to detect a "new" IHV: if the symbol is found, the IHV understands
 * the post-260423 API surface (including the `model_base_name` and
 * `scenario_name` fields of `API_IHV_Setup_t`); if the symbol is missing,
 * the harness falls back to the pre-260423 contract.
 *
 * Expected exported function name is `API_IHV_GetAPIVersion`.
 */
typedef unsigned (*API_IHV_GetAPIVersion_func)(void);

/**
 * @typedef API_IHV_Setup_func
 *
 * @brief Function pointer type for the Setup function.
 *
 * @details  Setup function prototype; must return a pointer to
 * API_IHV_Struct_t, initialized with IHV specific information. Expected
 * exported function name is API_IHV_Setup.
 *
 * The benchmarking tool will call this function to initialize the IHV
 * library, after a successful load of the shared library during runtime. At
 * this point, the IHV should save the model path, execution provider name and
 * settings. The IHV should not load the model or allocate any resources at
 * this point, however it should check if the execution provider name is
 * supported, and settings are valid. The IHV should provide the device type
 * e.g. CPU, and execution provider name for confirmation (even if is supports
 * multiple EPs). The IHV should return a pointer to the API_IHV_Struct_t
 * struct, which will be passed to all other API functions. It's IHV
 * responsibility to delete the struct in the Release() function. The IHV can
 * store custom data in the ihv_data field of the struct, if needed.
 */
typedef const struct API_IHV_Struct_t *(*API_IHV_Setup_func)(
    const struct API_IHV_Setup_t *api);

/**
 * @typedef API_IHV_EnumerateDevices_func
 *
 * @brief Function pointer type for the EnumerateDevices function.
 *
 * @details Enumerates available devices for provided model. Returns a list of
 * DeviceInfo structures containing device ID and additional information.
 */
typedef int (*API_IHV_EnumerateDevices_func)(
    struct API_IHV_DeviceEnumeration_t *api);

/**
 * @typedef API_IHV_QueryDeviceSupport_func
 *
 * @brief Optional. Reports whether the configured model can run on each
 * enumerated device. Expected exported function name is
 * API_IHV_QueryDeviceSupport (API 260929).
 *
 * @details Detected by symbol presence and called in a short session during
 * preparation (Setup, EnumerateDevices, QueryDeviceSupport, Release), before
 * the benchmark's own Setup() and Init(). The IHV compares its own configuration
 * with the real hardware. If the export is missing, or the call does not return
 * API_IHV_RETURN_SUCCESS, every device is treated as supported.
 *
 * Unsupported devices are not run: the CLI skips them and logs `reason`; the
 * GUI greys out or hides the configuration and shows `reason`.
 */
typedef int (*API_IHV_QueryDeviceSupport_func)(
    struct API_IHV_DeviceSupportQuery_t *api);

/**
 * @typedef API_IHV_Init_func
 *
 * @brief Function pointer type for the Init function.
 *
 * @details Initialization function prototype; must return
 * API_IHV_RETURN_SUCCESS on success. Expected exported function name is
 * API_IHV_Init.
 *
 * The IHV should load the model, allocate necessary memory for inference,
 * setup input/output layers, etc. The IHV should return
 * API_IHV_RETURN_SUCCESS on success, and non-zero on failure.
 */
typedef int (*API_IHV_Init_func)(const struct API_IHV_Init_t *api);

/**
 * @typedef API_IHV_Infer_func
 *
 * @brief Function pointer type for the Inference function.
 *
 * @details This function processes the input data and produces output.
 * Expected exported function name is API_IHV_Infer.
 *
 * The IHV should use the input data provided in the API_IHV_Infer_t struct to
 * run inference on the model. The IHV should set the output pointer and it's
 * size. The IHV must keep the output buffer alive until the Deinit function
 * is called. The IHV should return API_IHV_RETURN_SUCCESS on success, and
 * non-zero on failure. Note that the output buffer could be the same for all
 * iterations, the benchmark tool would copy it's content if needed.
 */
typedef int (*API_IHV_Infer_func)(struct API_IHV_Infer_t *api);

/**
 * @typedef API_IHV_Deinit_func
 *
 * @brief Function pointer type for the Deinit function.
 *
 * @details Deinitialization function cleans up resources allocated during the
 * Init() function. Expected exported function name is API_IHV_Deinit.
 *
 * The IHV should release all resources allocated during the Init function.
 * The IHV should not release the resources allocated during the Setup
 * function yet. The IHV should return API_IHV_RETURN_SUCCESS on success, and
 * non-zero on failure. This is a good place to release output buffers
 * returned from Infer(), and unload the model file.
 */
typedef int (*API_IHV_Deinit_func)(const struct API_IHV_Deinit_t *api);

/**
 * @typedef API_IHV_Prepare_func & API_IHV_Reset_func
 *
 * @brief Prepare and reset inference session between runs.
 */
typedef int (*API_IHV_Prepare_func)(const struct API_IHV_Simple_t *api);
typedef int (*API_IHV_Reset_func)(const struct API_IHV_Simple_t *api);

/**
 * @typedef API_IHV_Release_func
 *
 * @brief Function pointer type for the Release function.
 *
 * @details Release function releases all resources allocated during the Setup
 * function and unloads the IHV library. Expected exported function name is
 * API_IHV_Release.
 *
 * The IHV should release all resources allocated during the Setup function,
 * and unload the IHV library. The IHV library will be unloaded after this, so
 * make sure that resources are released properly, to prevent memory-leaks or
 * file still opened.
 */
typedef void (*API_IHV_Release_func)(const struct API_IHV_Release_t *api);
/**@} */

#ifdef __cplusplus
}
#endif

#ifdef _WIN32
#define EXPORT_API __declspec(dllexport)
#else
#define EXPORT_API __attribute__((visibility("default")))
#endif

// Macro to define exports for IHV API functions.

#define EXPORT_API_IHV                                                \
  EXPORT_API unsigned API_IHV_GetAPIVersion(void);                    \
  EXPORT_API const struct API_IHV_Struct_t *API_IHV_Setup(            \
      const struct API_IHV_Setup_t *api);                             \
  EXPORT_API int API_IHV_EnumerateDevices(                            \
      struct API_IHV_DeviceEnumeration_t *api);                       \
  EXPORT_API int API_IHV_Init(const struct API_IHV_Init_t *api);      \
  EXPORT_API int API_IHV_Prepare(const struct API_IHV_Simple_t *api); \
  EXPORT_API int API_IHV_Infer(struct API_IHV_Infer_t *api);          \
  EXPORT_API int API_IHV_Reset(const struct API_IHV_Simple_t *api);   \
  EXPORT_API int API_IHV_Deinit(const struct API_IHV_Deinit_t *api);  \
  EXPORT_API void API_IHV_Release(const struct API_IHV_Release_t *api);

// Optional export; see API_IHV_QueryDeviceSupport_func.
#define EXPORT_API_IHV_QUERY_DEVICE_SUPPORT \
  EXPORT_API int API_IHV_QueryDeviceSupport(  \
      struct API_IHV_DeviceSupportQuery_t *api);

# IHV integration guide and API

An IHV (execution provider) is a shared library that the harness loads at
runtime and drives through the C API in `src/CIL/IHV/IHV.h`. That header is the
contract. This page covers [adding an IHV](#adding-an-ihv) to the client, and
the API's [versions](#versioning), [call sequence](#call-sequence) and
[optional exports](#api_ihv_querydevicesupport-optional-260929).

## Adding an IHV

The steps use a made-up provider, config name `GenAI`, EP enum value
`EP::kIHVGenAI`, CMake option `MLPERF_IHV_GENAI`, library `IHV_GenAI`. Derive
every identifier from the one name. `OrtGenAI-AMDGPU` is a small, complete
example: searching the tree for `AMDGPU` shows each place below.

### 1. Sources

Create `src/CIL/IHV/GenAI/` with a `CMakeLists.txt` and a `src/` directory.
Existing IHVs build in one of two ways:

| Style | When | Example |
|---|---|---|
| `ExternalProject_Add(ihv_genai ...)`, separate CMake project in `src/` | The IHV needs its own toolchain, environment or runtime library setting | `NativeOpenVINO`, `NativeQNN`, `OrtGenAI-RyzenAI`, `WindowsML`, `GGML`, `Diffusers`, `MLX` |
| `add_subdirectory(src)` with a `SHARED` library target | It builds with the client's own settings | `OrtGenAI-AMDGPU` |

Either way the library ends up in
`${CMAKE_BINARY_DIR}/IHV/GenAI/bin/$<CONFIG>/`. Link `src/CIL/common` for the
JSON, logging and LLM config helpers. SDKs that can be downloaded are fetched
with `FetchContent` and a pinned hash. Document vendor setup in
`src/CIL/IHV/GenAI/src/README.md`.

### 2. Implement the API

Declare the handler class and the exports in the library's main header:

```cpp
#include "IHV_handler_class.h"

namespace cil::IHV {

namespace infer {
class GenAIInference;
}

DECLARE_IHV_HANDLER_BASIC_CLASS(GenAI, infer::GenAIInference)

}  // namespace cil::IHV

extern "C" {
EXPORT_API_IHV
}
```

Define the constructor and `Init`, `Prepare`, `Infer`, `Reset` and `Deinit`,
then generate the exported functions at the end of the `.cpp`:

```cpp
DEFINE_IHV_CLASS_ENUMERATE_DEVICES_IMPL(cil::IHV::GenAI)

DEFINE_API_IHV_BASIC_IMPL(cil::IHV::GenAI, "GenAI", "0.0.1")
```

`DEFINE_API_IHV_BASIC_IMPL` also exports `API_IHV_GetAPIVersion`. The macros are
in `src/CIL/common/IHV_handler_class.h`. `Setup` must not load the model; it
checks the settings and must report a non-empty device type.

`API_IHV_Setup_t` carries:

| Field | Content |
|---|---|
| `ep_name` | Name from `EPToString`, e.g. `"IHV GenAI"` |
| `scenario_name` | `txt2txt`, `txt2img`, `img2txt`, or a model alias such as `qwen3` |
| `model_base_name` | Model identifier, e.g. `qwen_3_8b`; empty during device enumeration |
| `model_path` | Model on disk; empty during device enumeration |
| `deps_dir` | Directory for the IHV's own dependencies, where the library itself is |
| `ep_settings` | The EP's `Config` object as JSON, plus the [harness keys](#harness-keys-in-ep_settings) |

Validate the scenario, and the model only if the code depends on it, in the
constructor:

| Macro | Accepts |
|---|---|
| `IHV_VALIDATE_SCENARIO` | All canonical scenarios and all model aliases |
| `IHV_VALIDATE_SCENARIO_WITH_ALIASES` | All canonical scenarios and the listed aliases |
| `IHV_VALIDATE_MODEL_BASE_NAME` | The listed `model_base_name` values; skipped when it is empty |

All three log the error and return from the calling function.

### 3. Build wiring

| File | Change |
|---|---|
| `CMakeLists.txt` | `MLPERF_IHV_GENAI` in every platform block: `option(...)` where the IHV is supported, `set(... OFF)` elsewhere |
| `src/CIL/IHV/CMakeLists.txt` | `add_subdirectory(GenAI)`, `add_dependencies`, and the post-build copy to `${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/IHV/GenAI/` |
| `src/CIL/CMakeLists.txt` | Next to the other IHVs: the source filter, `EP_IHVS_GENAI_LIB`, `ASSETS_LIST`, `add_dependencies(assets ...)` and the `WITH_IHV_GENAI` definition. An `ExternalProject` target also joins the `IHV_TARGET` list that depends on `minizip-ng` |

For `MLPERF_USE_LOCAL_IHV_LIBRARIES` builds, pass `ENABLE_GENAI` to
`src/CIL/prepare_local_vendors_default.cmake` and add its
`add_local_library_path` line there.

### 4. Harness wiring

| File | Change |
|---|---|
| `src/CIL/execution_provider.h` | Enum value, `EPToString`, `NameToEP`, `EPNameToLongName`, `EPNameToDisplayName`, `GetEPDependencySubdirPath`, `GetEPEmbeddedLibraryName` |
| `src/CIL/unpacker.h` | `Unpacker::Asset` value |
| `src/CIL/unpacker.cpp` | `GetAssetFileMapping` (per platform), `GetAssetMemoryMapping` under `WITH_IHV_GENAI`, and both `switch` statements in `UnpackAsset` |
| `src/CIL/benchmark/preparation_stage.cpp` | `case` under `WITH_IHV_GENAI` that calls `unpack_library_if_needed` |
| `src/CIL/benchmark/runner.cpp` | `IsEpSupportedOnThisPlatform`; use `utils::SupportsVendorID` if it is tied to a hardware vendor |

### 5. Config schema

In `data/ConfigSchema.json`, add `GenAI` to the `enum` of the execution
provider's `Name`, and an `if`/`then` entry describing its `Config` keys. Tag
keys that enable an optimization; see
[OPTIMIZATIONS_CONFIG.md](OPTIMIZATIONS_CONFIG.md).

### 6. Runtime dependencies

Libraries that are downloaded instead of embedded are listed per platform in
`data/ep_dependencies_config_<platform>.json.in` (Windows x64/ARM, Linux
x64/ARM, macOS). iOS has a static `data/ep_dependencies_config_iOS.json`.

```json
{
  "Name": "GenAI",
  "Files": [
    { "Name": "genai_runtime.dll", "Path": "@MLPERF_GENAI_PREFIX@/genai_runtime.dll" },
    {
      "Name": "genai_cuda.dll",
      "Path": "@MLPERF_GENAI_PREFIX@/genai_cuda.dll",
      "Condition": { "backend": "CUDA" }
    }
  ],
  "Dependencies": []
}
```

- `Name` matches the config's EP name. Files land next to the IHV library;
  `.zip` files are unpacked there.
- `Path` starts with a `@MLPERF_<EP>_PREFIX@` placeholder. Set its default in the
  platform's block of `src/CIL/CMakeLists.txt`; override it with
  `-DMLPERF_GENAI_PREFIX=<URL>` (`file://` for local files).
- `Dependencies` names other entries whose files are needed too.
- `Condition` limits a file, or a dependency, to matching EP `Config` objects.
  Every key in a clause must match; a key may list several values, and an array
  of clauses matches if any of them does. Values compare case-insensitively.

The format is defined in `data/EPDependenciesConfigSchema.json` and matched in
`src/CIL/ep_dependencies_config.cpp`.

### 7. Configs

Add configs under
`data/configs/vendors_default/<workload>/[extended|experimental/]<model>/`,
named `<Vendor>_<EP>_<Device>.json`:

```json
{
  "Name": "qwen3",
  "Models": [
    {
      "ModelName": "qwen3-8b-genai",
      "FilePath": "https://...",
      "TokenizerPath": "https://..."
    }
  ],
  "ExecutionProviders": [
    {
      "Name": "GenAI",
      "Config": { "device_type": "GPU" }
    }
  ]
}
```

The snippet is one entry of `Scenarios`; copy the rest (prompts, iterations) from
another vendor's config for the same model.

Leave out `LibraryPath` to use the embedded library. Set it to load a library
from disk, which is handy during development. Finally, add the IHV to the
execution provider tables in `README.md`.

## Versioning

`API_IHV_VERSION` is a `YYMMDD` date. An IHV reports the version it was built
against through `API_IHV_GetAPIVersion`; the harness writes its own version into
`API_IHV_Setup_t::api_version`.

| Version | Adds | Who fills / reads it |
|---|---|---|
| 260423 | `API_IHV_Setup_t::scenario_name`, `model_base_name`; `API_IHV_GetAPIVersion` | Harness fills them for every IHV; the export's presence marks a post-260423 IHV |
| 260512 | txt2img: `API_IHV_CB_ImageStep` callback (`API_IHV_ImageStep_Event_t`) and image output in `API_IHV_IO_Data_t` | IHVs that generate images |
| 260923 | img2txt: `API_IHV_Struct_t::image_format`, `API_IHV_Image_t`, `images` / `image_count` in `API_IHV_IO_Data_t` | IHVs that run img2txt; the harness reads `image_format` only from them |
| 260929 | optional `API_IHV_QueryDeviceSupport` | IHVs that export it; the harness asks it during preparation |
| 261002 | img2txt: `prompt` / `prompt_size` in `API_IHV_IO_Data_t` (the rendered prompt before image-token expansion) | Harness fills them for img2txt. `API_IHV_VERSION` was not raised, so check `prompt` for NULL instead of the version |

Rules:

- **Structs are append-only.** Fields are never removed, reordered or retyped;
  new fields go at the end, under a `--- Fields below were added in API version N ---`
  marker.
- **Both sides check the version before touching a new field.** The harness fills
  a field only for IHVs reporting that version or later. An IHV reads a field
  only when `api->api_version` is at least that version, because an older harness
  passes a shorter struct.
- **New functions are optional exports**, detected by symbol presence. A missing
  export means today's behavior, never an error.

An IHV built against 260512 loads and runs unchanged on a 260929 harness.

## Call sequence

```
GetAPIVersion -> Setup -> EnumerateDevices -> QueryDeviceSupport* -> Init
    -> (Prepare -> Infer -> Reset)* -> Deinit -> Release
```

`*` optional. With subprocess isolation (the default), every call runs in an
`--ihv-client` child process and the same sequence is replayed there over IPC;
the IHV sees no difference. The child is tied to the harness: it is killed if
the harness dies (Job object on Windows, parent-death watch on Linux/macOS).

### Harness keys in `ep_settings`

On top of the config's EP `Config` object, the harness adds `IsAgentic` (LLM
scenarios) and `Optimizations` (every scenario: the declared list, `[]` when
none; see [OPTIMIZATIONS_CONFIG.md](OPTIMIZATIONS_CONFIG.md)) to the
`ep_settings` JSON passed to `Setup()`. IHV config parsers must accept them.

### txt2img image settings at `Init()`

`Init()`'s `model_config` carries the prompt file's `image_generation` block
(`width`, `height`, `num_inference_steps`, `guidance_scale`,
`num_images_per_prompt`, `seed`/`seeds`), so an IHV can build static shapes or
engines and warm up at the real size before the first timed image. `Init()` is
called again when a later prompt file has a different `model_config`.

### Image output across the process boundary

For txt2img, the pixels `Infer()` returns are copied once into shared memory in
the child and mapped read-only by the harness. The IHV API doesn't change: the
IHV keeps `io_data->output` valid until the next `Prepare()`/`Reset()`/`Deinit()`
as before.

## `API_IHV_QueryDeviceSupport` (optional, 260929)

Asked of every IHV that exports it, in a short session during preparation
(`Setup` → `EnumerateDevices` → `QueryDeviceSupport` → `Release`), before the
benchmark's own `Setup`/`Init`. The Diffusers and GGML dispatchers forward it to
the vendor library. The harness passes one
`API_IHV_DeviceSupport_t` per enumerated device, with `device_id` and
`device_name` filled in, `supported = 1`, `details_json = "{}"` and `reason`
empty. The IHV compares its configuration with the real hardware and fills:

- `supported`: 0 if this configuration can't run on the device.
- `reason`: shown to the user.
- `details_json`: a JSON object. `"preferred"` (bool) and `"priority"` (int,
  higher wins) are reserved for ranking configurations when several are
  supported; other keys are free for the IHV.

`API_IHV_DeviceSupport_t` is passed as an array, so its layout is frozen; new
per-device information goes into `details_json`.

What the harness does with the answer:

| Case | CLI | GUI |
|---|---|---|
| Device unsupported | skipped, reason logged; `-e` lists it with the reason; an explicit `--device-id` on it fails with the reason | not offered; if no device is left, the configuration is greyed out with "Not supported: reason" and hidden by "show only runnable" |
| All devices unsupported, EP not otherwise enumerated | the EP is skipped with the reason | same as above |
| Export missing, or the call fails | every device supported (unchanged behavior) | same |

The query runs over IPC too; results are identical to in-process.

Stopgap for IHVs on an older API: fail `Setup()` or return zero devices from
`EnumerateDevices()`. That works, but no reason is shown.

### Helper macros

`DEFINE_API_IHV_QUERY_DEVICE_SUPPORT_BASIC_IMPL(Class)` forwards the export to
`Class::QueryDeviceSupport(API_IHV_DeviceSupportQuery_t&)`. Declare the export in
the IHV header with `EXPORT_API_IHV_QUERY_DEVICE_SUPPORT`.

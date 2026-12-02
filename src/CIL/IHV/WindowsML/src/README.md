# WindowsML IHV

Loads ONNX models on the self-contained WindowsML stack, dispatching to a certified backend (AMDGPU, DirectML, NvTensorRtRtx, OpenVINO, RyzenAI, QNN) chosen per scenario via the `device_ep` config field.

## Native FLUX.2-klein

The `flux2klein` / `txt2img` scenario runs FLUX.2-klein natively: three ORT
sessions (Qwen3 text encoder, transformer, VAE decoder) plus C++ glue in
`Image\flux_pipeline.h` for tokenizing, scheduling, the denoise loop and RGB
conversion. Python is only used to export the model.

Text encoder and transformer weights are per-channel INT8 (weight-only) and
all three graphs compute in FP16; inputs and outputs stay FP32 (`--dtype
float32` exports FP32 graphs instead). Batch, resolution and text length are
dynamic axes in the graphs. At load time they are pinned to
`num_images_per_prompt`, `width`/`height` (multiples of 16) and
`max_sequence_length` from the run config, so each EP compiles a static graph
and the whole batch runs in one call. The seed defaults to 42.

The text encoder returns a single `prompt_embeds` tensor of shape
`[1, text_tokens, 7680]`: the hidden states of layers 9, 18 and 27 joined along
the feature axis inside the graph (the same layout DIN-Deploy exports), so the
host never concatenates them. The bundle records this as
`"text_encoder_output": "prompt_embeds"` in `winml_config.json`. Bundles
exported earlier, or with `--split-text-layers`, return the three
`hidden_states_*` tensors instead and the adapter joins them on the CPU; it
detects which one it got from the session outputs and rejects a bundle whose
`winml_config.json` disagrees. With `dx_aux_compute` on TensorRT RTX the encoder
writes `prompt_embeds` straight into a shared D3D12 buffer and the GPU copies it
to every image of the batch.

The dev configs use hosted bundles (`model_index.json` plus `data.zip`). To
export a bundle yourself, run from the repository root:

```powershell
py -3.12 -m venv <venv>
<venv>\Scripts\python.exe -m pip install -r tools\IHV\WindowsML\requirements-flux2-winml-export.txt
<venv>\Scripts\python.exe tools\IHV\WindowsML\export_flux2_winml.py `
  --output <bundles>\flux2-klein-winml --download
```

To run a freshly exported local bundle, point the model URI at
`file://<bundles>\flux2-klein-winml\model_index.json` with
`CacheLocalFiles: false`. `--height`, `--width` and
`--max-sequence-length` only set the defaults used when a run config leaves
them out.

`--precisions fp8` or `--precisions nvfp4` swaps in BFL's prequantized
transformer (`FLUX.2-klein-4b-fp8` / `-nvfp4`, the same weights NVIDIA's
Diffusers path loads) as FP8 or NVFP4 Q/DQ with quantized inputs; the text
encoder stays INT8 and the VAE FP16. NVFP4 activations use TensorRT's
`trt::TRT_FP4DynamicQuantize`, so it only loads on TensorRT RTX (Blackwell),
and FP8 needs Ada or newer. Several precisions can share one bundle: the
first one listed is the default and `"precision"` in `winml_config.json`
switches between them.

The hosted INT8, FP8 and NVFP4 bundles come from one `--precisions int8 fp8
nvfp4` export, split into one bundle per precision. The `model.fp16.*`
intermediates the exporter leaves behind are not shipped; the runtime only
loads the files listed under `"precisions"`.

Pipeline helper tests build without the WinML packages:

```powershell
cmake -S tests\WindowsML -B build.winml-flux-tests -A x64
cmake --build build.winml-flux-tests --config Release
ctest --test-dir build.winml-flux-tests -C Release --output-on-failure
```

`MLPERF_WINDOWSML_BUILD_TESTS=ON` also builds `winml_runtime_tests <EP> <type>`
for device selection.

```powershell
mlperf-windows.exe --config data\configs\vendors_default\image-gen\flux2klein\Intel_WindowsML-OpenVINO_GPU.json --device-id 0 --pause false
mlperf-windows.exe --config data\configs\vendors_default\image-gen\flux2klein\NVIDIA_WindowsML-NvTensorRtRtx_GPU_FP8.json --device-id 0 --pause false
mlperf-windows.exe --config data\configs\vendors_default\image-gen\flux2klein\NVIDIA_WindowsML-NvTensorRtRtx_GPU_NVFP4.json --device-id 0 --pause false
```

### TensorRT RTX options

These options belong to the FLUX.2 image path on the NvTensorRtRtx execution
provider and are ignored (with a warning) on other providers. Set them in the
EP `Config`; `--ep-param WindowsML.dx_aux_compute=false` overrides them for one run.
The NVIDIA FLUX configs under `data/configs/vendors_default/image-gen/flux2klein` enable both.

| `Config` key | Default | Effect |
|---|---|---|
| `device_io` | `false` | Persistent device buffers with I/O binding for the transformer and VAE. `false` falls back to CPU tensors. |
| `dx_aux_compute` | `false` | Runs the stages around the models as DirectX 12 compute shaders on buffers shared with the execution provider through ONNX Runtime's graphics interop API: the Euler update, the latent post-processing (unpack, batch norm, unpatchify), the text-encoder embedding copy and the RGB conversion. The models themselves still run on TensorRT RTX. Needs `device_io`; otherwise the CPU runs these stages. |

The adapter always requests `enable_cuda_graph` from the TensorRT RTX provider
(it is the only provider that gets the request).

`dx_aux_compute` needs a D3D12 device on the same adapter as the ORT device
(matched by the device's `LUID`, else by PCI vendor and device id) and an
execution provider that implements the interop calls. If any step fails, the
adapter logs a warning and keeps running these stages on the CPU. The log line
`Auxiliary compute: ...` states whether DirectX or the CPU runs them. The shaders are compiled
at load time and derive from DIN-Deploy's DirectX backend (Apache-2.0).

## Build & runtime DLL sourcing

The native adapter uses the following pins from
[`CMakeLists.txt`](CMakeLists.txt), independently of profiling:

| Architecture | GenAI NuGet | WinML NuGet / ORT | CUDA sidecar |
|---|---|---|---|
| x64 | `Microsoft.ML.OnnxRuntimeGenAI.WinML` `0.17.0` | `Microsoft.Windows.AI.MachineLearning` `2.6.74-rc` / `1.30.0` | Included under `tensorrtrtx/` |
| ARM64 | Same | Same | Included under `tensorrtrtx/` |

This replaces GenAI `0.14.1` on x64 and `0.15.2` on ARM64, and the shared
WinML `2.4.66-preview` pin. Each architecture uses a single build for all
supported hardware, following the upstream MLCommons output layout.
MIGraphX and
VitisAI are acquisition-only catalog aliases when the corresponding AMDGPU or
RyzenAI entry is unavailable. After acquisition, installed packages are
rescanned and only AMDGPU contract `.3` or RyzenAI contract `.3` may be
selected and registered. Catalog `TryRegister` and registration-order
workarounds are intentionally not used; failures that depend on either belong
in the WindowsML provider/catalog implementation.

### Local packages

By default, CMake requests these exact versions from nuget.org. For prerelease
packages that are not available from the public feed, or for offline builds,
provide local `.nupkg` files. The outer WindowsML project forwards these CMake
cache options to its sub-build; environment variables of the same names supply
their initial values:

| Option | Required local package |
|---|---|
| `MLPERF_OGA_NUGET_PACKAGE` | `Microsoft.ML.OnnxRuntimeGenAI.WinML.0.17.0.nupkg` |
| `MLPERF_WINML_NUGET_PACKAGE` | `Microsoft.Windows.AI.MachineLearning.2.6.74-rc.nupkg` |
| `MLPERF_OGA_CUDA_NUGET_PACKAGE` | Optional generic CUDA override; leave unset to use the matched sidecar included in the WinML package |

The main GenAI and WinML packages are checked for the pinned package ID,
version, expected headers/metadata, and target-architecture native libraries.
Local extraction caches are refreshed when their SHA-256 changes. The optional
CUDA package must match the GenAI version and target architecture; it replaces
only `onnxruntime-genai-cuda.dll`, not the WinML-flavor core libraries. Without
that override, the sidecar comes from the WinML-flavor GenAI package. Missing
required sidecars fail configuration rather than silently using an older DLL.

In a VS 2022 Developer PowerShell at the repository root, reconfigure an
existing WindowsML-enabled x64 build with local packages and matched runtime
delivery:

```powershell
cmake -S . -B build_x64 `
  -DMLPERF_OGA_NUGET_PACKAGE=C:/packages/Microsoft.ML.OnnxRuntimeGenAI.WinML.0.17.0.nupkg `
  -DMLPERF_WINML_NUGET_PACKAGE=C:/packages/Microsoft.Windows.AI.MachineLearning.2.6.74-rc.nupkg `
  -DMLPERF_USE_LOCAL_IHV_LIBRARIES=ON `
  -DMLPERF_WINML_PREFIX=file://IHV/WindowsML
cmake --build build_x64 --config Release --target CLI
```

For CLI runs, select a generated config under
`build_x64/data/configs/vendors_default`, not the source-tree online config.
The generated `LibraryPath` selects the newly built adapter; the dependency
prefix selects its matching runtime DLLs. For custom configs, set the
WindowsML provider's `LibraryPath` to `IHV/WindowsML/IHV_WindowsML.dll`.

Use actual package paths. Windows SDK C++/WinRT tooling (`cppwinrt`) must be
available. For a configured ARM64 build, use its build directory and set
the target architecture to `ARM64` when initially configuring with `-A ARM64`.
The default Release output directories remain `Bin/Windows/x64/Release` and
`Bin/Windows/ARM64/Release`; ARM64 output is not split by hardware vendor.

## Staging and runtime delivery

The IHV sub-build stages its matched package DLLs under
`${BUILD}/IHV/WindowsML/bin/<configuration>/`; the public build copies that
directory beside the executable:

```
${EXE}/IHV/WindowsML/
  DirectML.dll
  IHV_WindowsML.dll
  Microsoft.Windows.AI.MachineLearning.dll
  onnxruntime.dll
  onnxruntime-genai.dll
  tensorrtrtx/
    onnxruntime-genai-cuda.dll
```

The `tensorrtrtx/` GenAI sidecar is included for both x64 and ARM64, matching
upstream packaging. Stale sidecars in the output root are removed. The CUDA
sidecar is not linked into the adapter or left on the default DLL search path;
only NVIDIA scenarios select it at runtime.

The dependency manifests use the versioned MLCommons WinML
`2.6.74-rc-genai-0.17.0`
bundle for both x64 and ARM64. Its files match the CMake package pins above.
For offline development, set
`-DMLPERF_WINML_PREFIX=file://IHV/WindowsML` and distribute the staged
`IHV/WindowsML/` tree.

## Conditional NV files

The WindowsML manifests gate `tensorrtrtx/onnxruntime-genai-cuda.dll` on:

```json
"Condition": { "device_ep": "NvTensorRtRtx" }
```

The dependency manager evaluates the condition against each scenario's
`ExecutionProviders[].Config` at initialization. Non-NVIDIA scenarios do not
request these files.

## Windows ARM64

The shared ARM64 build uses the `win-arm64` core libraries from GenAI `0.17.0`
and WinML `2.6.74-rc` and includes the matching GenAI CUDA sidecar under
`tensorrtrtx/`. The ARM64 manifest retains its conditional NVIDIA dependencies,
so the same artifact supports NVIDIA and non-NVIDIA scenarios without separate
build options or output directories.

## RyzenAI model loading

If normal mode has no RyzenAILight catalog entry for an explicit RyzenAI
request, the adapter may use VitisAI only to prepare AMD's package. It then
rescans installed packages and registers only the selected RyzenAILight DLL.
VitisAI is never an inference candidate. During model creation the selected
path is exposed through a scoped `RYZENAI_EP_PATH` only when the caller has not
provided a nonempty override; the previous state is restored on success or
failure.

## Execution provider selection

Normal mode prepares matching catalog providers, rescans current-user packages,
and registers only the highest-version compatible provider. A newer manual
package therefore wins over an older catalog package, and a newer catalog
package wins over an older manual package. A selected provider load failure is
reported; the adapter does not silently fall back to an older package.

If catalog refresh is unavailable but a compatible installed provider exists,
normal mode logs a warning and uses the highest compatible installed version.
If none is installed, catalog failure remains fatal. This availability fallback
does not apply to provider acquisition failures, missing catalog matches, or
after a provider DLL has been selected: registration or loading failure never
falls back to an older package.

Provider eligibility is based on architecture and the package manifest's
execution-provider contract. Current providers use contract `.2`, AMDGPU and
RyzenAI use contract `.3`, and OpenVINO additionally accepts its unversioned
contract used by its catalog package. The OpenVINO exception does not apply to
other providers.

Setting `"skip_catalog": true` in the WindowsML EP `Config`, or passing
`--ep-param WindowsML.skip_catalog=true`, disables catalog preparation and uses
installed EP packages only. It does not pin an older package while a newer
compatible package remains installed. It is independent of `-b`; combine it
with `-b skip_ep` to also skip the harness EP dependency downloads.

Policy tests do not install packages or run inference:

```powershell
cmake -S tests/WindowsML -B build_ep_selection_tests
cmake --build build_ep_selection_tests --config Release
ctest --test-dir build_ep_selection_tests -C Release --output-on-failure
```

## Cache invalidation

After changes to the generated `ep_dependencies_config_*.json` (template, CMake prefix vars, or schema), wipe `%LOCALAPPDATA%\Temp\MLPerf\<app-version>\` — deps are keyed by URL hash and stale entries shadow the new layout.

---

## ORT JSON profiling

Optional diagnostics for the WindowsML adapter; enabled profiling adds overhead,
so collect it separately from scored runs. Host ETW markers, which cover every
EP, are described in [README_BUILD.md](../../../../../README_BUILD.md#profiling-on-windows).

| Environment variable | Default | Effect |
|---|---|---|
| `MLPERF_WINML_PROFILE` | Unset/off | Enable ORT JSON profiles when WindowsML creates a model |
| `MLPERF_WINML_PROFILE_DIR` | `Logs/profiling` under the process working directory | Destination for JSON profiles; has no effect unless ORT profiling is enabled |

Profiling uses the GenAI `0.17.0` `OgaConfigOverlay` API and the matching WinML
`2.6.74-rc` runtime. Follow the [package and runtime recipe](#local-packages):
both the locally built adapter and its matched runtime DLLs must be selected. CLI local builds
use configs from the build tree's `data/configs/vendors_default`, not the
source-tree online configs that resolve published adapters.

This switch does not require an ETW-enabled build. In the PowerShell session
that will launch the client, set:

```powershell
$env:MLPERF_WINML_PROFILE = '1'
$env:MLPERF_WINML_PROFILE_DIR = 'C:\Temp\mlperf-profile\run-01'
```

Launch the normal native CLI benchmark from that session, or restart the GUI
from it so the process inherits the variables. Set them before model creation.
Accepted enable values are `1`, `true`, `on`, and `yes`, case-insensitively;
unset, empty, `0`, `false`, and all other values disable this path.

An unset or empty directory uses `Logs/profiling` relative to the process
working directory, not necessarily the executable directory. Relative custom
directories also resolve from that working directory. The directory is created
automatically; use a different directory for each diagnostic run.

For each model session described by `filename` or `session_options` in the
GenAI model configuration, the adapter logs an `ORT profiling prefix:` and
sets `session_options.enable_profiling` through an in-memory config overlay.
The prefix is `mlperf_<EP>_<device_type>_<session_index>`; non-alphanumeric
characters in the EP/device tokens become underscores. ORT adds its own
timestamp/suffix and writes JSON profiles under the selected directory.

Profiling settings are not written back into the cached `genai_config.json`;
normal, existing per-EP model setup is unchanged. Invalid configuration, an
unwritable directory, or a model with no eligible sessions fails initialization
instead of silently skipping requested profiling. Profiles flush when the ORT
sessions/model are destroyed. Let the client finish and shut down normally;
forced termination can leave missing or incomplete profiles. JSON traces can
be inspected in a compatible trace viewer, independently of the ETL capture.

Before a scored run, remove both variables and launch a fresh client process.
Existing profile files are not deleted.

# Model Building

This section describes how to build, quantize, and compile models for WindowsML—targeting DirectML, NvTensorRtRtx, Vitis AI, and OpenVINO—with Olive and ONNXRuntime GenAI,
including recipes that reproduce quantized and compiled variants of **Qwen 3 8B**, **Phi 4 Mini Instruct**, and **Llama 3.1 8B Instruct**.

For the v2.5 model recipes, see `../recipes/README.md`. Its reference document
list identifies model-creation instructions, support files and missing inputs.

**How to use this README**

| Goal | Section |
|------|---------|
| Olive (VitisAI / OpenVINO / QNN) | **§1**–**§2** |
| DirectML via ONNX Runtime GenAI | **§3**; MLPerf JSON example **§4** |
| NVIDIA TensorRT RTX EP (NvTensorRtRtx) | **§5** (per model); MLPerf JSON **§6** |

**NvTensorRtRtx (§5)** — **Windows**, **CUDA-capable NVIDIA GPU**. Use a dedicated virtual environment for **§5.1**.

| Track | Sections | Python | `onnxruntime-gpu` | `onnxruntime-genai` |
|-------|----------|--------|-------------------|---------------------|
| Llama 3.1 | §5.1 | 3.11, 3.12, or 3.13 | 1.24.1 | 0.12.2 |

---

## 1. Common Prerequisites

Follow the README provided in the examples folder of the Olive repository to install Olive and its dependencies.
[`Llama 3 8B Instruct`](https://github.com/microsoft/olive-recipes/tree/main/meta-llama-Llama-3.1-8B-Instruct)


## 2. Running an Olive Recipe (VitisAI / OpenVINO / QNN)

The `olive run --config …` paths below use **`../recipes/`** relative to the working directory your Olive layout expects (typically next to a [olive-recipes](https://github.com/microsoft/olive-recipes) clone). Adjust the path so it points at the matching JSON under your **`recipes`** tree.

### VitisAI models (NPU):

Build VitisAI NPU models using the provided recipes:

```bash
olive run --config ../recipes/VitisAI/Recipe_Llama-3.1-8B-Instruct_quark_vitisai_llm.json
```

Packaging for MLPerf configuration:
- For split models, use `embeddings.onnx` as FilePath and package the remaining model artifacts (except tokenizer files) into a single `data.zip` for DataFilePath.
- For non‑split models (e.g., Llama‑3.1‑8B‑Instruct), use `model.onnx` as FilePath and package remaining model artifacts (except tokenizer files) into `model.data.zip` for DataFilePath.

---

### OpenVINO models:

#### NPU models
```bash
olive run --config ../recipes/OpenVINO/Llama-3.1-8B-Instruct_ov-int4-CHw.json
olive run --config ../recipes/OpenVINO/Phi-4-mini-instruct_ov-int4-CHw.json
olive run --config ../recipes/OpenVINO/qwen3-8B_ov_int4-CHw.json
```

#### GPU models
```bash
olive run --config ../recipes/OpenVINO/Llama-3.1-8B-Instruct_ov-int4-GPU.json
olive run --config ../recipes/OpenVINO/Phi-4-mini-instruct_ov-int4-GRw.json
olive run --config ../recipes/OpenVINO/qwen3-8B_ov_int4-GRw.json 
```

### QNN models

#### Preparing the environment

Clone the Olive recipe repository from <https://github.com/microsoft/olive-recipes> and checkout commit id cf46f765cdaf2b782e6184ebe681f9b5c508d32a.
This will provide the recipe and binary versions needed for this benchmark version.

#### Creating the Llama 3.1 model

For recipe select the x_elite_config.json as it will work for all Snapdragon X generations. 
NOTE: For X2 there is another recipe but that is not used in this benchmark.

- LLama3.1: Follow the README.md in olive-recipes\meta-llama-Llama-3.1-8B-Instruct\QNN. 

## 3. Building DirectML‑Optimised Models with ONNXRuntime GenAI

Use ONNXRuntime GenAI’s **Model Builder** (`python -m onnxruntime_genai.models.builder`) on **Windows** with a DirectML-capable GPU/driver. Install a **`onnxruntime-genai-directml`** release and the **`onnxruntime-directml`** build its release notes specify ([GenAI install](https://onnxruntime.ai/docs/genai/howto/install.html)).

### 3.1 Prerequisites

Use a **Python** version supported by the **`onnxruntime-genai-directml`** wheel you install.

```bash
pip install numpy transformers torch onnx onnxruntime-directml
pip install onnxruntime-genai-directml
```

### 3.2 Builder commands

| Model | Command |
|-------|---------|
| **Llama 3.1 8B Instruct** | `python -m onnxruntime_genai.models.builder -m meta-llama/Llama-3.1-8B-Instruct -e dml -p int4 -o ./llama-3.1-8b-instruct-dml/ -c llama3-dml_cache` |

Each command:

1. Downloads the original HF weights.  
2. Converts to ONNX, applies **int4** weight‑only quantisation.
3. Emits a self‑contained folder containing:
   * `model.onnx`, `model.onnx.data`
   * `genai_config.json`
   * Tokeniser files (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`)

---

## 4. Example MLPerf Entry for a DirectML‑Packaged Model

```jsonc
{
  "SystemConfig": {
    "Comment": "WindowsML DML config",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "phi4mini",
      "Models": [
        {
          "ModelName": "phi-4-mini-instruct-dml",
          "FilePath": "https://client.mlcommons-storage.org/deps/2.0/scenario_files/models/phi4/mini-instruct/WindowsML/GPU/DirectML/model.onnx",
          "DataFilePath": "https://client.mlcommons-storage.org/deps/2.0/scenario_files/models/phi4/mini-instruct/WindowsML/GPU/DirectML/model.onnx.data.zip",
          "TokenizerPath": "https://client.mlcommons-storage.org/deps/2.0/scenario_files/models/phi4/mini-instruct/WindowsML/GPU/DirectML/tokenizer.zip"
        }
      ],
      "InputFilePath": {
        "base": [
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/phi4/mini-instruct/content_generation/greedy-prompt_cot.39329.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/phi4/mini-instruct/content_generation/greedy-prompt_t0.677207.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/phi4/mini-instruct/creative_writing/greedy-prompt_niv.123362.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/phi4/mini-instruct/creative_writing/greedy-prompt_niv.77134.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/phi4/mini-instruct/structured_text/data_csv2json.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/phi4/mini-instruct/structured_text/events_ics2xml.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/phi4/mini-instruct/code_analysis/command_parser_cpp_2k.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/phi4/mini-instruct/code_analysis/performance_counter_group_cpp_2k.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/phi4/mini-instruct/intermediate4k/booksum_4k.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/phi4/mini-instruct/intermediate4k/downloader_cpp_4k.json"
        ],
        "extended": []
      },
      "AssetsPath": [],
      "ResultsVerificationFile": "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/generation-greedy-results.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "Delay": 0,
      "ExecutionProviders": [
        {
          "Name": "WindowsML",
          "Config": {
            "device_type": "GPU",
            "device_ep": "DirectML",
            "device_vendor": "AMD"
          }
        }
      ]
    }
  ]
}
```

The example config targets hosted assets. For outputs from **§3**, set **`FilePath`**, **`DataFilePath`**, and **`TokenizerPath`** to your built **`model.onnx`**, **`model.onnx.data`** (or packaged data zip), and **`tokenizer.zip`** paths.

---

## 5. WinML + NvTensorRtRtx

Each subsection is a full recipe: environment, model build, then **`tokenizer.zip`**. The environment split at the top of this document applies.

### 5.1 Llama 3.1 8B Instruct

**1. Python** — **3.13**.

**2. Packages**

| Package | Version |
|---------|---------|
| onnxruntime-gpu | 1.24.1 |
| onnxruntime-genai | 0.12.2 |
| transformers | 5.4.0 |

```powershell
pip install numpy torch onnx onnx_ir
pip install onnxruntime-gpu==1.24.1
pip install onnxruntime-genai==0.12.2 --no-deps
pip install transformers==5.4.0
```

**3. Hugging Face** — Run **`huggingface-cli login`** so **`meta-llama/Llama-3.1-8B-Instruct`** is authorized before step **4**.

**4. Build**

```bash
python -m onnxruntime_genai.models.builder -m meta-llama/Llama-3.1-8B-Instruct -e NvTensorRtRtx -p int4 -o ./llama-3.1-8b-instruct-trt-rtx/ -c ./cache-llama31-trt-rtx --extra_options use_qdq=1
```

**5. MLPerf weights** — **`./llama-3.1-8b-instruct-trt-rtx/model.onnx`**, **`./llama-3.1-8b-instruct-trt-rtx/model.onnx.data`**.

**6. `tokenizer.zip`**

1. Create an empty **staging** folder.
2. Copy **`genai_config.json`** from **`./llama-3.1-8b-instruct-trt-rtx/`** into staging.
3. Copy every **`*.jinja`** file from **`./llama-3.1-8b-instruct-trt-rtx/`** into staging.
4. Open **`./cache-llama31-trt-rtx/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/`**, enter the sole revision subdirectory, and copy **`tokenizer.json`**, **`tokenizer_config.json`**, **`special_tokens_map.json`**, **`tokenizer.model`**, and **`added_tokens.json`** into staging.
5. In staging **`tokenizer_config.json`**: set **`"tokenizer_class"`** to **`"PreTrainedTokenizerFast"`**. Remove the **`backend`** field.
6. In staging **`genai_config.json`**: set **`search.max_length`** to **`384`**.
7. Zip the **contents** of staging at the root of **`tokenizer.zip`**. Place **`tokenizer.zip`** in **`./llama-3.1-8b-instruct-trt-rtx/`** next to **`model.onnx`**.
8. In **`./llama-3.1-8b-instruct-trt-rtx/`**, delete **`genai_config.json`**, tokenizer JSON files, **`*.jinja`**, and any other loose tokenizer files the builder wrote. The folder must end with only **`model.onnx`**, **`model.onnx.data`**, and **`tokenizer.zip`**.

---

## 6. Example MLPerf Entry for a WinML + NvTensorRtRtx Model

```jsonc
{
  "SystemConfig": {
    "Comment": "WindowsML TensorRT RTX, GPU",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "Llama3",
      "Models": [
        {
          "ModelName": "Llama-3.1-8B-Instruct",
          "FilePath": "https://client.mlcommons-storage.org/deps/2.0/scenario_files/models/llama3/8b-instruct/WindowsML/GPU/NvTensorRtRtx/model.onnx",
          "DataFilePath": "https://client.mlcommons-storage.org/deps/2.0/scenario_files/models/llama3/8b-instruct/WindowsML/GPU/NvTensorRtRtx/model.onnx.data.zip",
          "TokenizerPath": "https://client.mlcommons-storage.org/deps/2.0/scenario_files/models/llama3/8b-instruct/WindowsML/GPU/NvTensorRtRtx/tokenizer.zip"
        }
      ],
      "InputFilePath": {
        "base": [
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/llama3/8b-instruct/content_generation/greedy-prompt_cot.39329.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/llama3/8b-instruct/content_generation/greedy-prompt_t0.677207.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/llama3/8b-instruct/creative_writing/greedy-prompt_niv.123362.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/llama3/8b-instruct/creative_writing/greedy-prompt_niv.77134.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/llama3/8b-instruct/structured_text/data_csv2json.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/llama3/8b-instruct/structured_text/events_ics2xml.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/llama3/8b-instruct/code_analysis/command_parser_cpp_2k.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/llama3/8b-instruct/code_analysis/performance_counter_group_cpp_2k.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/llama3/8b-instruct/intermediate4k/booksum_4k.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/llama3/8b-instruct/intermediate4k/downloader_cpp_4k.json"
        ],
        "extended": [
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/llama3/8b-instruct/substantial8k/booksum_8k.json",
          "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/prompts/llama3/8b-instruct/substantial8k/gov_report_train_infrastructure.json"
        ]
      },
      "AssetsPath": [],
      "ResultsVerificationFile": "https://client.mlcommons-storage.org/deps/2.0/scenario_files/llm/generation-greedy-results.json",
      "DataVerificationFile": "",
      "Iterations": 3,
      "Delay": 0,
      "ExecutionProviders": [
        {
          "Name": "WindowsML",
          "Config": {
            "device_type": "GPU",
            "device_ep": "NvTensorRtRtx",
            "device_vendor": "NVIDIA"
          }
        }
      ]
    }
  ]
}
```

This JSON matches **Llama 3.1** NvTensorRtRtx hosted assets. Build weights and **`tokenizer.zip`** per **§5.1**, then point **`FilePath`**, **`DataFilePath`**, and **`TokenizerPath`** at your outputs if you do not use the hosted URLs above.

## 7. Troubleshooting & Tips

- Ensure you have the correct version of Olive installed.
- Check the ONNX / opset requirements for your installed **`onnxruntime`** (release notes supersede a fixed **`ONNX==1.17`** pin unless your pipeline still requires it).
- **NvTensorRtRtx:** If **`import onnxruntime`** fails or loads CPU-only, reinstall: **`onnxruntime-gpu`** first, then **`onnxruntime-genai --no-deps`**, then **`pip check`**.
- **Tokenizer zip:** **§5.1**: **`PreTrainedTokenizerFast`**, no **`backend`**. Do not zip only the tokenizer files from the NvTensorRtRtx build output folder—include Hub tokenizer files per those steps.
- For DirectML, pin **`onnxruntime-genai-directml`** to a version compatible with your **`onnxruntime-directml`** install.
- WindowsML may enumerate multiple devices. Use **`device_ep`** and **`device_vendor`** when the model targets a specific EP (NvTensorRtRtx example in §6; Intel OpenVINO example below).

Example **`ExecutionProviders`** snippet for **OpenVINO** on GPU:

```jsonc
"ExecutionProviders": [
  {
    "Name": "WindowsML",
    "Config": {
      "device_type": "GPU",
      "device_ep": "OpenVINO",
      "device_vendor": "Intel"
    }
  }
]
```

---

### References

* Olive recipe repo – <https://github.com/microsoft/olive-recipes>  
* Olive repo – <https://github.com/microsoft/Olive>  
* ONNX Runtime GenAI docs – <https://onnxruntime.ai/docs/genai/>  
* ONNX Runtime GenAI releases (ORT compatibility) – <https://github.com/microsoft/onnxruntime-genai/releases>  

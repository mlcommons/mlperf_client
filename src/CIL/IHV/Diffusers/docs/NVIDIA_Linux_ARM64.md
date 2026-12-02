# Linux ARM64 NVIDIA Diffusers

The NVIDIA Diffusers execution provider supports FLUX.2-klein NVFP4 on
native Linux ARM64 builds with compatible NVIDIA GPUs (validated on GB10).
It uses the same stable CUDA 13.2 Python stack as Windows x64 wherever the
same release is published for both architectures.

## Build

Configure from the repository root:

```bash
cmake -G "Unix Makefiles" -S . -B build/linux-arm64-nvidia-diffusers \
  -DMLPERF_IHV_GGML_CUDA=ON \
  -DMLPERF_IHV_DIFFUSERS_NVIDIA=ON \
  -DMLPERF_BUILD_GUI=OFF \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build/linux-arm64-nvidia-diffusers --parallel "$(nproc)"
```

The build downloads the ARM64 python-build-standalone runtime, installs the
locked NVIDIA packages, and produces:

```text
Bin/Linux/Release/mlperf-linux
Bin/Linux/Release/IHV/Diffusers/libIHV_Diffusers.so
Bin/Linux/Release/IHV/Diffusers/python/
```

`libpython3.13.so` is installed beside the execution-provider library. The
library uses an `$ORIGIN` runpath and promotes that bundled libpython to the
global symbol scope before importing native Python extensions.

## Python environment

The Linux ARM64 environment uses these stable CUDA releases:

| Package | Version |
|---|---:|
| torch | `2.14.1+cu132` |
| torchvision | `0.29.1+cu132` |
| torch-tensorrt-rtx | `2.14.0+cu132` |
| tensorrt-rtx | `1.6.1.120` |
| bitsandbytes | `0.50.0` |

The remaining direct dependencies are pinned in
`src/CIL/IHV/Diffusers/src/assets/requirements-nvidia-linux-arm64.txt`.
The CUDA core stack is protected from resolver replacement by
`constraints-nvidia-linux-arm64.txt`.

To install from an immutable local wheel mirror, set
`MLPERF_DIFFUSERS_WHEELHOUSE` before building.

## Packaging

The NVIDIA Diffusers EP is enabled by default on Linux ARM64; disable it with
`-DMLPERF_IHV_DIFFUSERS_NVIDIA=OFF`. The Ubuntu ARM64 CI workflow builds it
with `MLPERF_IHV_DIFFUSERS_INSTALL_PYTHON=0`, like Windows x64, and the CLI
artifact includes the NVFP4 config under `image-gen/flux2klein/`. The Python
runtime is not packed by CI; it is published separately at the dependency URL
below.

Create the dependency archive from a completed CMake install:

```bash
python3 src/CIL/IHV/Diffusers/tools/pack_python_env.py \
  --platform linux_arm64 \
  --from-install Bin/Linux/Release/IHV/Diffusers \
  --output python_env.zip
```

The packer freezes bytecode, includes the Python runtime, and mirrors the
libpython shared objects at the ZIP root so they unpack beside the execution
provider. Run it on Linux ARM64 because it executes the embedded interpreter.

The generated Linux ARM dependency config expects the archive at:

```text
<MLPERF_DIFFUSERS_PREFIX>/nvidia/python_env.zip
```

The default prefix is
`https://client.mlcommons-storage.org/deps/2.5/binaries/Diffusers/Linux/ARM`.
Set `MLPERF_DIFFUSERS_PREFIX` during CMake configuration to test an alternate
published location.

## Run

Use the NVIDIA FLUX.2-klein NVFP4 configuration:

```bash
Bin/Linux/Release/mlperf-linux \
  -c data/configs/vendors_default/image-gen/flux2klein/NVIDIA_Diffusers-CUDA_GPU_NVFP4.json
```

For a local development run before the dependency archive is published, point
the scenario's `LibraryPath` at the built `libIHV_Diffusers.so` and use an EP
dependency file whose Diffusers `Files` array is empty. The embedded Python
tree already installed beside the library will then be used directly.

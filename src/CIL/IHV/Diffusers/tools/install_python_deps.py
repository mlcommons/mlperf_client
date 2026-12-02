"""Install Python dependencies for the Diffusers EP.

Installs torch then the vendor-specific requirements file. Run with the
Python environment you intend to use for inference (embedded PBS python,
venv, or system python).

The vendor -- not the host platform -- selects the requirements file and
the install strategy, matching the rest of the EP (dispatcher, per-vendor
EP libraries, <vendor>/python layout). --vendor defaults to the host platform
when omitted (darwin -> apple, otherwise -> nvidia).

Usage:
    python install_python_deps.py [--vendor {nvidia,apple,amd}]
    <embedded-python>/python.exe -I install_python_deps.py --vendor nvidia

The install order is carefully sequenced to keep a consistent CUDA build:
  1. torch + torchvision + torch-tensorrt-rtx + tensorrt-rtx (NVIDIA ARM64:
     an exact public OOT Torch 2.14 and ABI-matched public Torch-TensorRT 2.14
     wheel; NVIDIA x64: stable CUDA 13.2 wheels; Apple: stable wheels)
  2. bitsandbytes (nvidia only)
  3. General requirements (--upgrade-strategy only-if-needed)
  4. Verify torch survived the full chain and the NVIDIA cuTile compiler is bundled

Bytecode-freezing the installed env is a separate step -- see
compile_env.py, invoked by the build/packaging pipeline.
"""

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent.parent / "src" / "assets"

# Apple and AMD stay on stable torch/torchvision (default macOS MPS wheel /
# CPU wheel). Apple is pinned to the torch line the NVIDIA ARM64 env uses.
TORCH_VERSION_SPEC = "torch>=2.12,<2.13"
TORCHVISION_VERSION_SPEC = "torchvision>=0.27,<0.28"
APPLE_TORCH_VERSION_SPEC = "torch==2.14.0"
APPLE_TORCHVISION_VERSION_SPEC = "torchvision==0.29.0"

# Windows x64 uses the stable CUDA 13.2 stack. Direct URLs retain the
# published wheel hashes; a local wheelhouse uses the same exact versions.
WINDOWS_X64_TORCH_INDEX = "https://download.pytorch.org/whl/cu132"
WINDOWS_X64_TORCH_SPEC = "torch==2.14.1+cu132"
WINDOWS_X64_TORCHVISION_SPEC = "torchvision==0.29.1+cu132"
WINDOWS_X64_TORCH_TENSORRT_RTX_SPEC = "torch-tensorrt-rtx==2.14.0+cu132"
WINDOWS_X64_TORCH_URL = (
    "https://download-r2.pytorch.org/whl/cu132/torch-2.14.1%2Bcu132-cp313-cp313-win_amd64.whl"
    "#sha256=4d682f3fc2911a6d6538a340a23e2372ae539acae1b6b50f3299214021386860"
)
WINDOWS_X64_TORCHVISION_URL = (
    "https://download-r2.pytorch.org/whl/cu132/torchvision-0.29.1%2Bcu132-cp313-cp313-win_amd64.whl"
    "#sha256=a55b10a7a0af8bebc8d3dc9a8c3b87b24486bec87ad3f41698e5de0a774fa8a8"
)
WINDOWS_X64_TORCH_TENSORRT_RTX_URL = (
    "https://download.pytorch.org/whl/cu132/torch_tensorrt_rtx-2.14.0%2Bcu132-cp313-cp313-win_amd64.whl"
    "#sha256=910efb0327791f91d2e08ee312e1e265e2c1a043c5b94abadc6135f550f9f35d"
)
WINDOWS_X64_TENSORRT_RTX_SPEC = "tensorrt-rtx==1.6.1.120"
WINDOWS_X64_BITSANDBYTES_SPEC = "bitsandbytes==0.50.0"

# Linux ARM64 uses the same stable CUDA 13.2 stack as Windows x64. PyTorch and
# Torch-TensorRT publish CPython 3.13 manylinux_2_28 AArch64 wheels for it.
LINUX_ARM64_TORCH_INDEX = "https://download.pytorch.org/whl/cu132"
LINUX_ARM64_TORCH_SPEC = "torch==2.14.1+cu132"
LINUX_ARM64_TORCHVISION_SPEC = "torchvision==0.29.1+cu132"
LINUX_ARM64_TORCH_TENSORRT_RTX_SPEC = "torch-tensorrt-rtx==2.14.0+cu132"
LINUX_ARM64_TENSORRT_RTX_SPEC = "tensorrt-rtx==1.6.1.120"
LINUX_ARM64_BITSANDBYTES_SPEC = "bitsandbytes==0.50.0"

# Validated Windows ARM64 CUDA 13.4 stack. Keep separate from the established
# Windows x64 CUDA 13.2 environment above.
ARM64_TORCH_NIGHTLY_INDEX = "https://pypi.nvidia.com/nvtorch_oot/torch/"
ARM64_TORCH_NIGHTLY_SPEC = "torch==2.14.0+cu134"
ARM64_TORCH_TENSORRT_RTX_SPEC = "torch-tensorrt-rtx==2.14.0+cu134"
ARM64_TENSORRT_RTX_SPEC = "tensorrt-rtx==1.6.1.120"
ARM64_BITSANDBYTES_SPEC = "bitsandbytes==0.50.2"
ARM64_TORCH_URL = (
    "https://pypi.nvidia.com/nvtorch_oot/torch/"
    "torch-2.14.0%2Bcu134-cp313-cp313-win_arm64.whl"
    "#sha256=4f781babc0e0e0722cc48d0b15107a28e6003fc2b6544f1578b6eb6f5177dcb5"
)
ARM64_TORCH_TENSORRT_RTX_URL = (
    "https://pypi.nvidia.com/nvtorch_oot/torch-tensorrt-rtx/"
    "torch_tensorrt_rtx-2.14.0%2Bcu134-cp313-cp313-win_arm64.whl"
    "#sha256=d93ec8467507a5948d3e2e00d35b41a0262e8203cca9f956762704a24d3d33e4"
)
PYPI_INDEX = "https://pypi.org/simple"
NVIDIA_INDEX = "https://pypi.nvidia.com"


def _run(args, fatal=True):
    print(f"  $ {' '.join(args)}")
    rc = subprocess.call(args)
    if rc != 0:
        if fatal:
            print(f"FAILED (rc={rc})", file=sys.stderr)
            sys.exit(rc)
        else:
            print(f"WARNING: command failed (rc={rc}), continuing...",
                  file=sys.stderr)
    return rc


def _default_vendor():
    """Vendor implied by the host platform when --vendor is omitted."""
    return "apple" if sys.platform == "darwin" else "nvidia"


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Install Python dependencies for the Diffusers EP.")
    p.add_argument("--vendor", choices=("nvidia", "apple", "amd"),
                   default=_default_vendor(),
                   help="Vendor whose requirements file and install "
                        "strategy to use. Defaults to the host platform "
                        "(darwin -> apple, otherwise -> nvidia).")
    args = p.parse_args(argv)

    vendor = args.vendor
    is_nvidia = vendor == "nvidia"
    is_apple = vendor == "apple"
    is_amd = vendor == "amd"

    machine = platform.machine().lower()
    is_windows_arm64 = (sys.platform == "win32" and
                        machine in ("arm64", "aarch64"))
    is_windows_x64 = (sys.platform == "win32" and
                      machine in ("amd64", "x86_64"))
    is_linux_arm64 = (sys.platform.startswith("linux") and
                      machine in ("arm64", "aarch64"))
    if is_nvidia:
        # Each supported NVIDIA host has its own validated environment.
        if is_windows_arm64:
            arch = "win-arm64"
        elif is_windows_x64:
            arch = "win-x64"
        elif is_linux_arm64:
            arch = "linux-arm64"
        else:
            print("NVIDIA Diffusers dependencies are only defined for "
                  "Windows x64/ARM64 and Linux ARM64 (got "
                  f"{sys.platform}/{machine}).", file=sys.stderr)
            sys.exit(1)
        req_file = ASSETS_DIR / f"requirements-nvidia-{arch}.txt"
        constraints_path = ASSETS_DIR / f"constraints-nvidia-{arch}.txt"
        constraints = constraints_path if constraints_path.exists() else None
    else:
        req_file = ASSETS_DIR / f"requirements-{vendor}.txt"
        constraints = None
    if not req_file.exists():
        print(f"Requirements file not found: {req_file}", file=sys.stderr)
        sys.exit(1)

    py = sys.executable
    wheelhouse = os.environ.get("MLPERF_DIFFUSERS_WHEELHOUSE")
    # -I: ignore user/system site-packages so Conda/system torch can't shadow
    # the embedded Python's packages (both for pip installs and verification).
    pip = [py, "-I", "-m", "pip", "install", "--no-user", "--quiet", "--no-cache-dir"]
    if constraints is not None:
        pip += ["--constraint", str(constraints)]
        if wheelhouse:
            pip += ["--find-links", wheelhouse]

    print(f"\n[1/4] Installing torch stack ({vendor})...")
    if is_nvidia:
        # Install the exact mutually compatible stack in one resolve.
        # --index-url replaces PyPI, so add pypi.org/simple back for
        # tensorrt-rtx and its cu13 runtime libs. Direct, hash-qualified URLs
        # keep both Windows architectures reproducible; an optional wheelhouse
        # supports offline use.
        if is_linux_arm64:
            torch_specs = [
                LINUX_ARM64_TORCH_SPEC,
                LINUX_ARM64_TORCHVISION_SPEC,
                LINUX_ARM64_TORCH_TENSORRT_RTX_SPEC,
                LINUX_ARM64_TENSORRT_RTX_SPEC,
            ]
            torch_index = LINUX_ARM64_TORCH_INDEX
        elif is_windows_arm64:
            if wheelhouse:
                torch_specs = [
                    ARM64_TORCH_NIGHTLY_SPEC,
                    ARM64_TORCH_TENSORRT_RTX_SPEC,
                    ARM64_TENSORRT_RTX_SPEC,
                ]
            else:
                torch_specs = [
                    ARM64_TORCH_URL,
                    ARM64_TORCH_TENSORRT_RTX_URL,
                    ARM64_TENSORRT_RTX_SPEC,
                ]
            torch_index = ARM64_TORCH_NIGHTLY_INDEX
        else:
            if wheelhouse:
                torch_specs = [
                    WINDOWS_X64_TORCH_SPEC,
                    WINDOWS_X64_TORCHVISION_SPEC,
                    WINDOWS_X64_TORCH_TENSORRT_RTX_SPEC,
                    WINDOWS_X64_TENSORRT_RTX_SPEC,
                ]
            else:
                torch_specs = [
                    WINDOWS_X64_TORCH_URL,
                    WINDOWS_X64_TORCHVISION_URL,
                    WINDOWS_X64_TORCH_TENSORRT_RTX_URL,
                    WINDOWS_X64_TENSORRT_RTX_SPEC,
                ]
            torch_index = WINDOWS_X64_TORCH_INDEX
        torch_args = pip + [
            *torch_specs,
            "--index-url", torch_index,
            "--extra-index-url", PYPI_INDEX,
            "--extra-index-url", NVIDIA_INDEX,
        ]
    elif is_apple:
        torch_args = pip + [APPLE_TORCH_VERSION_SPEC, APPLE_TORCHVISION_VERSION_SPEC]
    else:
        torch_args = pip + [TORCH_VERSION_SPEC, TORCHVISION_VERSION_SPEC]
    _run(torch_args)

    if is_nvidia:
        print("\n[2/4] Installing bitsandbytes...")
        if is_linux_arm64:
            bitsandbytes_spec = LINUX_ARM64_BITSANDBYTES_SPEC
        elif is_windows_arm64:
            bitsandbytes_spec = ARM64_BITSANDBYTES_SPEC
        else:
            bitsandbytes_spec = WINDOWS_X64_BITSANDBYTES_SPEC
        _run(pip + [bitsandbytes_spec])
    else:
        print("\n[2/4] bitsandbytes skipped (nvidia-only)")

    print(f"\n[3/4] Installing {req_file.name}...")
    req_args = pip + ["-r", str(req_file), "--upgrade-strategy", "only-if-needed"]
    if is_nvidia:
        req_args += ["--extra-index-url", torch_index]
    _run(req_args)

    print("\n[4/4] Verifying runtime dependencies...")
    if is_nvidia:
        _run([py, "-I", "-c",
              "import torch; assert torch.version.cuda is not None, "
              "'torch is CPU-only -- CUDA wheel did not survive install'; "
              "print(f'torch {torch.__version__} "
              "CUDA {torch.version.cuda} OK')"])
        # Compiler discovery does not initialize CUDA or require a GPU. Fail
        # installation here instead of silently dequantizing the FP8 encoder
        # when cuda.tile or its pip-provided compiler is absent at runtime.
        _run([py, "-I", "-c",
              "from importlib.metadata import version; "
              "from pathlib import Path; "
              "import cuda.tile; "
              "from cuda.tile._compile import _find_pip_tileiras; "
              "compiler = _find_pip_tileiras(); "
              "assert compiler and Path(compiler).is_file(), "
              "'cuTile pip compiler not found -- install cuda-tile[tileiras]'; "
              "print('cuda-tile', version('cuda-tile'), "
              "'tileiras', compiler, 'OK')"])
        # torch-tensorrt-rtx imports as torch_tensorrt; verify so a mismatched
        # build surfaces here, not silently at inference time.
        _run([py, "-I", "-c",
              "import torch_tensorrt; "
              "print(f'torch_tensorrt {torch_tensorrt.__version__} OK')"],
             fatal=(is_windows_arm64 or is_linux_arm64))
        # modelopt powers the nvfp4_mto load path.
        _run([py, "-I", "-c",
              "import modelopt; "
              "print(f'modelopt {modelopt.__version__} OK')"],
             fatal=(is_windows_arm64 or is_linux_arm64))
    elif is_apple:
        _run([py, "-I", "-c",
              "import torch; assert torch.backends.mps.is_built(), "
              "'torch lacks MPS support -- wrong wheel installed'; "
              "print(f'torch {torch.__version__} "
              "MPS OK')"])
    elif is_amd:
        _run([py, "-I", "-c",
              "import torch; assert torch.version.cuda is None, "
              "'torch must be CPU-only for AMD RyzenAI path'; "
              "print(f'torch {torch.__version__} CPU OK')"])

    print("\nDone.")


if __name__ == "__main__":
    main()

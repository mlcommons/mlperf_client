"""Loader copied beside Triton's NVIDIA driver by prebuild_triton.py.

No compiler or user cache is used. A package mismatch is an error, never a
reason to compile on the target machine.
"""

import functools
import hashlib
import importlib.util
import json
import platform
import sysconfig
from pathlib import Path


@functools.lru_cache(maxsize=1)
def _load():
    import triton

    root = Path(__file__).resolve().parent
    metadata = json.loads((root / "_mlperf_cuda_utils.json").read_text())
    expected = {
        "triton": triton.__version__,
        "python_abi": sysconfig.get_config_var("EXT_SUFFIX"),
        "machine": platform.machine(),
        "driver_sha256": hashlib.sha256((root / "driver.c").read_bytes()).hexdigest(),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"Bundled Triton CUDA helper mismatch: {key}; rebuild python_env.zip")
    path = root / ("cuda_utils" + expected["python_abi"])
    if not path.is_file():
        raise RuntimeError(f"Bundled Triton CUDA helper missing: {path}; rebuild python_env.zip")
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["binary_sha256"]:
        raise RuntimeError("Bundled Triton CUDA helper checksum mismatch; rebuild python_env.zip")
    spec = importlib.util.spec_from_file_location("cuda_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compile_module_from_file(src_path, name, **kwargs):
    """Signature-compatible replacement for this driver's single build call."""
    root = Path(__file__).resolve().parent
    if name != "cuda_utils" or Path(src_path).resolve() != root / "driver.c":
        raise RuntimeError("Unexpected Triton helper requested; rebuild python_env.zip")
    return _load()

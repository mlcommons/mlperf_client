"""Build Triton's NVIDIA host helper using the environment's own Python.

Run on the Linux ARM64 packaging host, before stripping headers/freezing
bytecode. The NVIDIA driver library must be available for linking; a GPU
context is not created. Only the inspected generic-launcher driver is
supported. Fail on upstream changes instead of shipping a runtime compiler
dependency unnoticed.
"""

import ast
import hashlib
import json
import platform
import shutil
import sys
import sysconfig
import tempfile
from pathlib import Path


def main():
    if sys.platform != "linux" or platform.machine() not in ("aarch64", "arm64"):
        raise RuntimeError("Prebuild Triton natively on Linux ARM64")
    import triton
    from triton.backends.nvidia import driver
    from triton.runtime.build import _build

    root = Path(driver.__file__).resolve().parent
    driver_path = root / "driver.py"
    source = driver_path.read_text()
    original = "from triton.runtime.build import compile_module_from_file"
    replacement = "from ._mlperf_cuda_utils import compile_module_from_file"
    if source.count(original) + source.count(replacement) != 1:
        raise RuntimeError("Unsupported Triton driver imports; review host compilation calls")
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name)
             and (n.func.id.startswith("compile_") or n.func.id == "_build")]
    if len(calls) != 1 or calls[0].func.id != "compile_module_from_file":
        raise RuntimeError("Unsupported Triton driver; expected one generic helper build")
    if "triton.runtime.driver.active.utils.launch" not in source:
        raise RuntimeError("Triton driver does not use the supported generic launcher")

    # Compile afresh: do not trust a developer's existing Triton cache.
    with tempfile.TemporaryDirectory(prefix="mlperf-triton-build-") as tmp:
        binary = _build("cuda_utils", str(root / "driver.c"), tmp,
                        driver.library_dirs(), driver.include_dirs,
                        driver.libraries, [], language="c")
        destination = root / Path(binary).name
        shutil.copy2(binary, destination)
    metadata = {
        "triton": triton.__version__,
        "python_abi": sysconfig.get_config_var("EXT_SUFFIX"),
        "machine": platform.machine(),
        "driver_sha256": hashlib.sha256((root / "driver.c").read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    }
    (root / "_mlperf_cuda_utils.json").write_text(json.dumps(metadata, indent=2) + "\n")
    shutil.copy2(Path(__file__).with_name("triton_prebuilt_runtime.py"),
                 root / "_mlperf_cuda_utils.py")
    driver_path.write_text(source.replace(original, replacement))
    # A previously frozen UNCHECKED_HASH pyc would otherwise bypass the patch.
    for module in (driver_path, root / "_mlperf_cuda_utils.py"):
        for pyc in (root / "__pycache__").glob(module.stem + ".*.pyc"):
            pyc.unlink()
    print(f"Prebuilt Triton {triton.__version__} helper: {destination}", flush=True)


if __name__ == "__main__":
    main()

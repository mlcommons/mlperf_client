"""Check the shipped helper with an empty cache and host compilation disabled."""

import os
import tempfile


def main():
    with tempfile.TemporaryDirectory(prefix="mlperf-triton-check-") as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        os.environ["CC"] = "/nonexistent/mlperf-no-compiler"
        os.environ["CXX"] = "/nonexistent/mlperf-no-compiler"
        import triton
        from triton.runtime import build

        def forbidden(*args, **kwargs):
            raise AssertionError("Triton attempted host compilation")

        build._build = forbidden
        build.compile_module_from_file = forbidden
        build.compile_module_from_src = forbidden
        from triton.backends.nvidia.driver import CudaUtils
        from triton.backends.nvidia import _mlperf_cuda_utils

        utils = CudaUtils()
        assert callable(utils.load_binary)
        print(f"PASS: Triton {triton.__version__} loaded bundled helper without host compilation")
        print(_mlperf_cuda_utils._load().__file__)


if __name__ == "__main__":
    main()

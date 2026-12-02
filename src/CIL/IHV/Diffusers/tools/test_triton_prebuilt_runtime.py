"""Validate package-integrity failures without CUDA or Triton installed."""
import hashlib
import importlib.util
import json
import platform
import shutil
import sys
import sysconfig
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        loader = self.root / "loader.py"
        shutil.copyfile(Path(__file__).with_name("triton_prebuilt_runtime.py"), loader)
        spec = importlib.util.spec_from_file_location("test_loader", loader)
        self.loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.loader)
        (self.root / "driver.c").write_bytes(b"source")
        self.binary = self.root / ("cuda_utils" + sysconfig.get_config_var("EXT_SUFFIX"))
        self.binary.write_bytes(b"binary")
        metadata = dict(triton="test", python_abi=sysconfig.get_config_var("EXT_SUFFIX"),
                        machine=platform.machine(),
                        driver_sha256=hashlib.sha256(b"source").hexdigest(),
                        binary_sha256=hashlib.sha256(b"binary").hexdigest())
        (self.root / "_mlperf_cuda_utils.json").write_text(json.dumps(metadata))
        mock = patch.dict(sys.modules, triton=types.SimpleNamespace(__version__="test"))
        mock.start()
        self.addCleanup(mock.stop)

    def test_missing_binary(self):
        self.binary.unlink()
        with self.assertRaisesRegex(RuntimeError, "helper missing"):
            self.loader._load()

    def test_corrupt_binary(self):
        self.binary.write_bytes(b"corrupt")
        with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
            self.loader._load()

    def test_changed_source(self):
        (self.root / "driver.c").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "driver_sha256"):
            self.loader._load()

    def test_changed_triton(self):
        sys.modules["triton"].__version__ = "different"
        with self.assertRaisesRegex(RuntimeError, "mismatch: triton"):
            self.loader._load()

    def test_unexpected_helper(self):
        with self.assertRaisesRegex(RuntimeError, "Unexpected Triton helper"):
            self.loader.compile_module_from_file(self.root / "other.c", "other")


if __name__ == "__main__":
    unittest.main()

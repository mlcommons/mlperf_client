"""Embedded-import bootstrap. C++ calls _install({name: source})."""

import importlib.abc
import importlib.util
import linecache
import sys


class _MemoryLoader(importlib.abc.Loader):
    def __init__(self, name, source):
        self.name = name
        self.source = source
        self._code = None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = f"<embedded:{self.name}>"
        module.__loader__ = self
        # Embedded modules have no file on disk, so inspect.getsource() /
        # findsource() raise "could not get source code" for them. JIT
        # compilers that parse the Python source of a kernel need it (cuTile
        # does, for the FP8 text encoder matmul in opts/nvidia_quantize.py).
        # Register the source in linecache under the module's <embedded:...>
        # name; mtime None marks it as file-less so checkcache() keeps it.
        # The C++ bridge passes sources as bytes, hence the decode.
        text = self.source
        if isinstance(text, bytes):
            text = importlib.util.decode_source(text)
        linecache.cache[module.__file__] = (
            len(text), None, text.splitlines(True), module.__file__)
        if self._code is None:
            self._code = compile(self.source, module.__file__, "exec")
        exec(self._code, module.__dict__)


class _MemoryFinder(importlib.abc.MetaPathFinder):
    def __init__(self, sources):
        self.sources = sources

    def find_spec(self, fullname, path=None, target=None):
        src = self.sources.get(fullname)
        if src is not None:
            return importlib.util.spec_from_loader(
                fullname, _MemoryLoader(fullname, src), is_package=False)
        init_src = self.sources.get(fullname + ".__init__")
        if init_src is not None:
            return importlib.util.spec_from_loader(
                fullname, _MemoryLoader(fullname, init_src), is_package=True)
        return None


def _install(sources):
    sys.meta_path.insert(0, _MemoryFinder(sources))

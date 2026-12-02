"""Read the tensor directory of a local little-endian GGUF v3 file."""

import struct
from pathlib import Path


def tensor_directory(path: Path) -> tuple:
    scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
               7: "?", 10: "Q", 11: "q", 12: "d"}
    size = path.stat().st_size
    with path.open("rb") as stream:
        def take(length):
            if length < 0 or stream.tell() + length > min(size, 64 * 1024 * 1024):
                raise ValueError("Invalid or truncated GGUF header.")
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("Truncated GGUF header.")
            return data

        def number(fmt):
            return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))[0]

        def string():
            return take(number("Q")).decode("utf-8")

        def value(kind, depth=0):
            if depth > 8:
                raise ValueError("GGUF metadata nesting is too deep.")
            if kind in scalars:
                return number(scalars[kind])
            if kind == 8:
                return string()
            if kind != 9:
                raise ValueError(f"Unsupported GGUF metadata type: {kind}")
            subtype, count = number("I"), number("Q")
            if count > 2_000_000:
                raise ValueError("GGUF metadata array is too large.")
            for _ in range(count):
                value(subtype, depth + 1)
            return None

        if take(4) != b"GGUF" or number("I") != 3:
            raise ValueError("Expected a little-endian GGUF v3 file.")
        count, metadata_count = number("Q"), number("Q")
        if count > 100_000 or metadata_count > 100_000:
            raise ValueError("GGUF record count is too large.")
        alignment = 32
        for _ in range(metadata_count):
            name, kind = string(), number("I")
            item = value(kind)
            if name == "general.alignment":
                alignment = item
        if not isinstance(alignment, int) or alignment <= 0 or alignment > 1024 * 1024:
            raise ValueError("Invalid GGUF data alignment.")
        tensors = {}
        for _ in range(count):
            name, rank = string(), number("I")
            if rank > 8 or name in tensors:
                raise ValueError("Invalid or duplicate GGUF tensor declaration.")
            shape = [number("Q") for _ in range(rank)]
            tensors[name] = {"shape": shape, "type": number("I"), "offset": number("Q")}
        offset = (stream.tell() + alignment - 1) // alignment * alignment
        if offset > size:
            raise ValueError("GGUF tensor storage is missing.")
        return offset, tensors

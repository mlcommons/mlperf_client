"""Shared source loading, tensor storage and runtime packaging."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import onnx
from huggingface_hub import snapshot_download


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(spec: dict, directory: Path | None, cache: Path | None) -> Path:
    if directory is None:
        directory = Path(snapshot_download(
            repo_id=spec["repo"], revision=spec["revision"],
            repo_type=spec.get("repo_type", "model"),
            allow_patterns=list(spec["files"]), cache_dir=cache,
        ))
    for name, expected in spec["files"].items():
        path = directory / name
        if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            raise ValueError(f"Source file does not match the pinned input: {path}")
    return directory


class Checkpoint:
    def __init__(self, directory: Path):
        self.directory = directory
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            self.index = read(index)["weight_map"]
        else:
            self.index = {name: "model.safetensors" for name in self.header("model.safetensors")[1]
                          if name != "__metadata__"}
        self.headers = {}

    def header(self, filename: str) -> tuple:
        import struct

        with (self.directory / filename).open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError("Truncated safetensors header.")
            length = struct.unpack("<Q", prefix)[0]
            if not 2 <= length <= 32 * 1024 * 1024:
                raise ValueError("Invalid safetensors header length.")
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("Truncated safetensors tensor index.")
            return length, json.loads(data)

    def spec(self, name: str) -> tuple:
        filename = self.index[name]
        if filename not in self.headers:
            self.headers[filename] = self.header(filename)
        length, header = self.headers[filename]
        return self.directory / filename, length + 8, header[name]

    def mapped(self, name: str) -> tuple:
        path, header, spec = self.spec(name)
        dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[spec["dtype"]]
        start, end = spec["data_offsets"]
        shape = tuple(spec["shape"])
        size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        if start < 0 or end - start != size or header + end > path.stat().st_size:
            raise ValueError(f"Invalid safetensors storage region: {name}")
        return np.memmap(path, mode="r", dtype=dtype, offset=header + start, shape=shape), spec["dtype"]

    @staticmethod
    def convert(value, kind: str, dtype):
        if kind == "BF16":
            return (value.astype(np.uint32) << 16).view(np.float32).astype(dtype)
        return np.asarray(value).astype(dtype)

    def small(self, name: str, dtype=np.float16):
        value, kind = self.mapped(name)
        if value.nbytes > 256 * 1024 * 1024:
            raise ValueError(f"Tensor requires streamed loading: {name}")
        return self.convert(value, kind, dtype)

    def chunks(self, name: str, dtype):
        value, kind = self.mapped(name)
        flat = value.reshape(-1)
        for start in range(0, flat.size, 1024 * 1024):
            yield self.convert(flat[start:start + 1024 * 1024], kind, dtype)


def external(tensor) -> dict:
    return {entry.key: entry.value for entry in tensor.external_data}


def write_tensor(path: Path, region: dict, chunks) -> None:
    length, offset = int(region["length"]), int(region.get("offset", 0))
    if offset < 0 or length < 0 or offset + length > path.stat().st_size:
        raise ValueError("Tensor storage is outside its external-data file.")
    written = 0
    with path.open("r+b") as stream:
        stream.seek(offset)
        for chunk in chunks:
            data = chunk.tobytes()
            written += len(data)
            if written > length:
                raise ValueError("Tensor generator exceeded its storage region.")
            stream.write(data)
    if written != length:
        raise ValueError("Tensor generator did not fill its storage region.")


def clean_graph(graph) -> None:
    def strip(message):
        for name in ("doc_string", "metadata_props"):
            if name in message.DESCRIPTOR.fields_by_name:
                message.ClearField(name)
        for field, value in message.ListFields():
            if field.type == field.TYPE_MESSAGE:
                if field.is_repeated:
                    for item in value:
                        strip(item)
                else:
                    strip(value)
    strip(graph)
    graph.producer_name = "NvTensorRtRtx recipe"
    graph.ClearField("producer_version")


def decoder_profiles(graph, context, head_size=None):
    result = {"enable_cuda_graph": "0"}
    for label, sequence, past in (("max", context, context), ("min", 1, 0), ("opt", 1, 1024)):
        fields = []
        for value in graph.graph.input:
            name = value.name
            dims = [dim.dim_value if dim.HasField("dim_value") else 1
                    for dim in value.type.tensor_type.shape.dim]
            if name == "attention_mask":
                dims[-1] = past + sequence
            elif name == "position_ids":
                dims[-1] = sequence
            elif name == "inputs_embeds":
                dims[1] = sequence
            elif name.endswith((".key", ".value")):
                dims[2] = past
                if not value.type.tensor_type.shape.dim[-1].HasField("dim_value"):
                    if type(head_size) is not int or head_size <= 0:
                        raise ValueError("Symbolic cache dimensions require the configured head size.")
                    dims[-1] = head_size
            fields.append(name + ":" + "x".join(map(str, dims)))
        result[f"nv_profile_{label}_shapes"] = ",".join(fields)
    return result


def image_embedding(weight, token_id, name, ir_version, opset, gather_name, gathered_value):
    if weight.data_type != onnx.TensorProto.FLOAT16 or len(weight.dims) != 2:
        raise ValueError("The token embedding must be a two-dimensional FP16 table.")
    hidden = weight.dims[1]
    prefix = "restored_vision"
    nodes = []

    def node(operation, inputs, output, node_name=None, **attributes):
        nodes.append(onnx.helper.make_node(
            operation, inputs, [output], name=node_name or output, **attributes))

    node("Equal", ["input_ids", prefix + "_token_0"], prefix + "_mask_0")
    node("Where", [prefix + "_mask_0", prefix + "_zero", "input_ids"], prefix + "_safe_ids")
    node("Cast", [prefix + "_mask_0"], prefix + "_int_mask", to=onnx.TensorProto.INT64)
    node("CumSum", [prefix + "_int_mask", prefix + "_sequence_axis"], prefix + "_feature_indices")
    node("Concat", [prefix + "_dummy_feature", "image_features"], prefix + "_features", axis=0)
    node("Unsqueeze", [prefix + "_mask_0", prefix + "_feature_axis"], prefix + "_expanded_mask")
    node("Gather", [weight.name, prefix + "_safe_ids"], gathered_value, node_name=gather_name)
    node("Gather", [prefix + "_features", prefix + "_feature_indices"], prefix + "_aligned_features", axis=0)
    node("Where", [prefix + "_expanded_mask", prefix + "_aligned_features", gathered_value],
         "inputs_embeds", node_name=prefix + "_inject_pixels")
    graph = onnx.helper.make_graph(
        nodes, name,
        [onnx.helper.make_tensor_value_info("input_ids", onnx.TensorProto.INT64, ["batch", "sequence"]),
         onnx.helper.make_tensor_value_info("image_features", onnx.TensorProto.FLOAT16, ["image_tokens", hidden])],
        [onnx.helper.make_tensor_value_info("inputs_embeds", onnx.TensorProto.FLOAT16, ["batch", "sequence", hidden])])
    graph.initializer.extend([
        weight,
        onnx.helper.make_tensor(prefix + "_zero", onnx.TensorProto.INT64, [], [0]),
        onnx.helper.make_tensor(prefix + "_sequence_axis", onnx.TensorProto.INT64, [], [1]),
        onnx.helper.make_tensor(prefix + "_feature_axis", onnx.TensorProto.INT64, [1], [-1]),
        onnx.helper.make_tensor(prefix + "_dummy_feature", onnx.TensorProto.FLOAT16, [1, hidden], [0] * hidden),
        onnx.helper.make_tensor(prefix + "_token_0", onnx.TensorProto.INT64, [], [token_id]),
    ])
    return onnx.helper.make_model(
        graph, ir_version=ir_version, opset_imports=[
            onnx.helper.make_opsetid("", opset), onnx.helper.make_opsetid("com.microsoft", 1)])


def reference_q4_0(rows) -> tuple:
    if rows.ndim != 2 or rows.shape[1] % 32 or not np.all(np.isfinite(rows)):
        raise ValueError("Q4_0 requires finite 32-element groups.")
    groups = rows.astype(np.float32).reshape(rows.shape[0], -1, 32)
    indices = np.argmax(np.abs(groups), axis=2)
    maximum = np.take_along_axis(groups, indices[:, :, None], axis=2)[:, :, 0]
    maximum = np.where(np.max(np.abs(groups), axis=2) == 0, np.float32(0), maximum)
    scales = maximum / np.float32(-8)
    inverse = np.divide(np.float32(1), scales, out=np.zeros_like(scales), where=scales != 0)
    codes = np.minimum(np.float32(15), groups * inverse[:, :, None] + np.float32(8.5)).astype(np.int16) - 8
    return codes.astype(np.int8).reshape(rows.shape), scales.astype(np.float16)


def reference_rows(checkpoint: Checkpoint, name: str, k: int, n: int):
    value, kind = checkpoint.mapped(name)
    if list(value.shape) != [n, k]:
        raise ValueError(f"Projection shape does not match the checkpoint: {name}")
    for start in range(0, n, 256):
        rows = checkpoint.convert(value[start:min(start + 256, n)], kind, np.float32)
        codes, scales = reference_q4_0(rows)
        yield start, codes, scales


def write_projection(weight, scale, paths: dict, rows) -> None:
    k, n = weight.dims
    if k % 32 or n % 2 or list(scale.dims) != [k // 32, n]:
        raise ValueError("Unsupported block-32 QDQ projection layout.")
    qi, si = external(weight), external(scale)
    packed = np.memmap(paths[qi["location"]], mode="r+", dtype="u1", offset=int(qi["offset"]), shape=(k, n // 2))
    stored_scales = np.memmap(paths[si["location"]], mode="r+", dtype="<f2", offset=int(si["offset"]), shape=(k // 32, n))
    completed = 0
    for start, codes, scales in rows:
        end = start + len(codes)
        if start != completed or end > n or start % 2 or end % 2 or scales.shape != (len(codes), k // 32):
            raise ValueError("Projection rows are incomplete or incorrectly shaped.")
        if np.any(codes < -8) or np.any(codes > 7):
            raise ValueError("Projection contains invalid signed INT4 codes.")
        nibbles = codes.astype(np.uint8) & 15
        packed[:, start // 2:end // 2] = nibbles[0::2].T | (nibbles[1::2].T << 4)
        stored_scales[:, start:end] = scales.T
        completed = end
    if completed != n:
        raise ValueError("Projection generation did not cover every row.")
    packed.flush()
    stored_scales.flush()


def archive_files(destination: Path, files: dict, compression=zipfile.ZIP_DEFLATED) -> None:
    with zipfile.ZipFile(destination, "x", compression=compression, allowZip64=True) as archive:
        for name, path in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = compression
            with path.open("rb") as source_stream, archive.open(info, "w", force_zip64=True) as target:
                import shutil
                shutil.copyfileobj(source_stream, target, length=16 * 1024 * 1024)


def arguments(description: str, quantized: bool = False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", required=True, type=Path, help="New build directory.")
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face cache directory.")
    parser.add_argument("--source-dir", type=Path, help="Existing pinned raw checkpoint; otherwise downloaded.")
    parser.add_argument("--tokenizer-dir", type=Path, help="Existing pinned public tokenizer directory.")
    if quantized:
        parser.add_argument("--quantized-dir", type=Path, help="Existing pinned GGUF directory; otherwise downloaded.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output directory already exists; use a new directory.")
    return args

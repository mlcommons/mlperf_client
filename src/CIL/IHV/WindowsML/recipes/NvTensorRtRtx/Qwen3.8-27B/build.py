"""Generate the Qwen3.8 decoder, embedding and vision model."""

from pathlib import Path
import re
import subprocess
import sys
import zipfile

import numpy as np
import onnx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import (Checkpoint, archive_files, arguments, clean_graph, external,
                    read, reference_rows, source, write_projection, write_tensor)
from gguf import tensor_directory
import runtime
import vision


PROJECTIONS = {
    "linear_attn.in_proj_qkv": "attn_qkv", "linear_attn.in_proj_z": "attn_gate",
    "linear_attn.out_proj": "ssm_out", "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
}


def parameter(name):
    if name.startswith("decoder.model."):
        name = name.replace("decoder.model.", "model.language_model.", 1)
    elif name.startswith("decoder.lm_head."):
        name = name[len("decoder."):]
    elif name.startswith("vm."):
        name = "model.visual." + name[len("vm."):]
    elif name == "emb/embedding.embed_tokens.weight":
        name = "model.language_model.embed_tokens.weight"
    elif name == "patch_w":
        return "model.visual.patch_embed.proj.weight", "patch"
    elif name == "patch_b":
        return "model.visual.patch_embed.proj.bias", "identity"
    if name.endswith("_t"):
        return name[:-2], "transpose"
    return name, "identity"


def small(checkpoint, name, transform, dtype):
    data = checkpoint.small(name, dtype)
    if transform == "transpose":
        return data.T
    if transform == "patch":
        return data.reshape(data.shape[0], -1).T
    if transform != "identity":
        raise ValueError(f"Unknown tensor transform: {transform}")
    return data


def rope(name, shape, config):
    text = config.get("text_config", config)
    parameters = text["rope_parameters"]
    dimension = int(text["head_dim"] * parameters["partial_rotary_factor"])
    maximum, width = shape
    if maximum != text["max_position_embeddings"] or width != dimension // 2:
        raise ValueError("Text RoPE dimensions differ from the pinned configuration.")
    frequencies = np.float32(1) / (np.float32(parameters["rope_theta"]) ** (
        np.arange(0, dimension, 2, dtype=np.float32) / np.float32(dimension)))
    operation = np.cos if name.endswith("cos_cache") else np.sin
    for start in range(0, maximum, 8192):
        positions = np.arange(start, min(start + 8192, maximum), dtype=np.float32)
        yield operation(positions[:, None] * frequencies[None, :]).astype(np.float16)


def head_rows(name, start, end, config):
    indices = np.arange(start, end)
    if ".linear_attn.in_proj_qkv." not in name and ".linear_attn.in_proj_z." not in name:
        return indices
    keys, values = config["linear_num_key_heads"], config["linear_num_value_heads"]
    key_dim, value_dim = config["linear_key_head_dim"], config["linear_value_head_dim"]
    if keys <= 0 or values % keys:
        raise ValueError("GatedDeltaNet head counts are not divisible.")
    offset = 2 * keys * key_dim if ".in_proj_qkv." in name else 0
    selected = indices >= offset
    rows = indices[selected] - offset
    if np.any(rows >= values * value_dim):
        raise ValueError("GatedDeltaNet head mapping exceeds its source rows.")
    heads, channels = rows // value_dim, rows % value_dim
    repeats = values // keys
    indices[selected] = offset + ((heads % repeats) * keys + heads // repeats) * value_dim + channels
    return indices


def gguf_rows(path, offset, spec, name, dims, config):
    k, n = dims
    if spec["type"] != 2 or spec["shape"] != [k, n] or k % 32:
        raise ValueError("GGUF projection is not the expected Q4_0 matrix.")
    dtype = np.dtype([("scale", "<f2"), ("quants", "u1", (16,))])
    start = offset + spec["offset"]
    if start < offset or start + n * (k // 32) * dtype.itemsize > path.stat().st_size:
        raise ValueError("GGUF projection storage is truncated.")
    blocks = np.memmap(path, mode="r", dtype=dtype, offset=start, shape=(n, k // 32))
    for first in range(0, n, 256):
        selected = blocks[head_rows(name, first, min(first + 256, n), config)]
        unsigned = np.concatenate((selected["quants"] & 15, selected["quants"] >> 4), axis=2)
        codes = (unsigned.astype(np.int16) - 8).astype(np.int8).reshape(len(selected), k)
        yield first, codes, np.array(selected["scale"], copy=True)


def exporter(spec, output):
    directory = output / "sources" / "mobius"
    directory.parent.mkdir(parents=True)
    subprocess.run([
        "git", "clone", "--filter=blob:none", "--no-checkout",
        "https://github.com/" + spec["repo"] + ".git", str(directory),
    ], check=True)
    subprocess.run([
        "git", "-C", str(directory), "checkout", "--detach", spec["revision"],
    ], check=True)
    revision = subprocess.run([
        "git", "-C", str(directory), "rev-parse", "HEAD",
    ], check=True, capture_output=True, text=True).stdout.strip()
    if revision != spec["revision"]:
        raise ValueError("The public exporter checkout differs from its pinned revision.")
    sys.path.insert(0, str(directory / "src"))


def build(args):
    inputs = read(HERE / "sources.json")
    snapshot = source(inputs["raw"], args.source_dir, args.cache_dir)
    gguf = source(inputs["quantized"], args.quantized_dir, args.cache_dir) / "Qwen3.8-27B-Q4_0.gguf"
    tokenizer = source(inputs["tokenizer"], args.tokenizer_dir, args.cache_dir)
    exporter(inputs["exporter"], args.output)
    import export_graphs

    checkpoint = Checkpoint(snapshot)
    config = read(snapshot / "config.json")
    directory = args.output / "model"
    directory.mkdir()
    decoder, length = export_graphs.decoder(snapshot, parameter)
    graphs = {"decoder.onnx": decoder, "embedding.onnx": export_graphs.embedding(config)}
    plan = read(HERE / "model.json")
    if length != plan["weights"]["text.onnx.data"]["bytes"]:
        raise ValueError("The decoder parameter layout has an unexpected size.")
    paths = {"text.onnx.data": directory / "text.onnx.data"}
    with paths["text.onnx.data"].open("xb") as stream:
        stream.truncate(length)
    tensors, inline_count = {}, 0
    for graph in graphs.values():
        for tensor in graph.graph.initializer:
            if external(tensor):
                tensors[tensor.name] = tensor
                continue
            name, transform = parameter(tensor.name)
            if name in checkpoint.index:
                dtype = np.float16 if tensor.data_type == onnx.TensorProto.FLOAT16 else np.float32
                data = small(checkpoint, name, transform, dtype)
                if list(data.shape) != list(tensor.dims):
                    raise ValueError(f"Inline parameter shape differs: {name}")
                tensor.CopyFrom(onnx.numpy_helper.from_array(data, name=tensor.name))
                inline_count += 1
    quantized = {name: tensor for name, tensor in tensors.items()
                 if tensor.data_type == onnx.TensorProto.INT4}
    if len(quantized) != 401 or inline_count != 144:
        raise ValueError("Model architecture does not contain all required parameters.")
    scales = {name[:-2] + "_scale" for name in quantized}
    for name, tensor in tensors.items():
        if name in quantized or name in scales:
            continue
        original, transform = parameter(name)
        dtype = np.float16 if tensor.data_type == onnx.TensorProto.FLOAT16 else np.float32
        if original in checkpoint.index:
            if transform == "identity":
                if checkpoint.spec(original)[2]["shape"] != list(tensor.dims):
                    raise ValueError(f"Parameter shape differs: {original}")
                chunks = checkpoint.chunks(original, dtype)
            else:
                data = small(checkpoint, original, transform, dtype)
                if list(data.shape) != list(tensor.dims):
                    raise ValueError(f"Transformed parameter shape differs: {original}")
                chunks = iter((data,))
        elif name in ("decoder.model.rotary_emb.cos_cache", "decoder.model.rotary_emb.sin_cache"):
            chunks = rope(name, tensor.dims, config)
        elif re.fullmatch(r"v_decoder\.model\.layers\.\d+\.linear_attn\.conv1d\.Expand_\d+", name):
            chunks = iter((np.zeros(tensor.dims, dtype=np.float16),))
        else:
            raise ValueError(f"Unmapped external parameter: {name}")
        region = external(tensor)
        write_tensor(paths[region["location"]], region, chunks)
    offset, gguf_tensors = tensor_directory(gguf)
    preserved = 0
    for index, (name, tensor) in enumerate(quantized.items(), 1):
        if name == "decoder.lm_head.weight_t_Q":
            rows = reference_rows(checkpoint, "lm_head.weight", *tensor.dims)
        else:
            match = re.fullmatch(r"decoder\.model\.layers\.(\d+)\.(.+)\.weight_t_Q", name)
            if match is None or match[2] not in PROJECTIONS:
                raise ValueError(f"Unmapped GGUF projection: {name}")
            spec = gguf_tensors[f"blk.{match[1]}.{PROJECTIONS[match[2]]}.weight"]
            if spec["type"] == 2:
                rows = gguf_rows(gguf, offset, spec, name, tensor.dims, config["text_config"])
                preserved += 1
            else:
                original, transform = parameter(name[:-2])
                if transform != "transpose":
                    raise ValueError("Raw projection requires an unexpected layout.")
                rows = reference_rows(checkpoint, original, *tensor.dims)
        write_projection(tensor, tensors[name[:-2] + "_scale"], paths, rows)
        if index % 32 == 0:
            print(f"Generated projections: {index}/401", flush=True)
    if preserved != 344:
        raise ValueError("The GGUF does not contain all required Q4_0 projections.")
    exported_vision = vision.export(snapshot, args.output / "vision-export")
    graphs["vision.onnx"], length = vision.configure(exported_vision, directory)
    if length != plan["weights"]["vision.onnx.data"]["bytes"]:
        raise ValueError("The vision parameter layout has an unexpected size.")
    paths["vision.onnx.data"] = directory / "vision.onnx.data"
    for name, graph in graphs.items():
        clean_graph(graph)
        onnx.save(graph, directory / name)
    chunk = read(HERE / "source_info.json")["genai_chunk_size"]
    metadata = runtime.write(directory, config, tokenizer, decoder, chunk)
    for name, path in paths.items():
        archive_files(directory / (name + ".zip"), {name: path}, zipfile.ZIP_STORED)
    archive_files(directory / "tokenizer.zip", {name: directory / name for name in metadata})
    print(f"Created {directory}", flush=True)


if __name__ == "__main__":
    build(arguments(__doc__, quantized=True))

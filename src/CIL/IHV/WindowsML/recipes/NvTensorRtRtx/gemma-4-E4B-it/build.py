"""Generate the Gemma4 decoder, embedding and vision model."""

from pathlib import Path
import re
import sys

import numpy as np
import onnx
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import (Checkpoint, arguments, external, read,
                    reference_rows, source, write_projection, write_tensor)
from architecture import create_model
from runtime import finish


def parameter(name, checkpoint, tied):
    if name.startswith("tower."):
        return "model.vision_tower." + name[len("tower."):], False, None
    if name == "embedder.embedding_projection.weight":
        return "model.embed_vision.embedding_projection.weight", False, None
    if name == "lm_weight":
        if "lm_head.weight" in checkpoint.index:
            return "lm_head.weight", False, None
        if tied is not True:
            raise ValueError("The language-model head is not tied to the token embedding.")
        return "model.language_model.embed_tokens.weight", False, None
    if name.startswith("emb/embedding."):
        name = name[len("emb/embedding."):]
    match = re.fullmatch(r"(.+)__sharded_weight_(\d+)", name)
    shard = None
    if match:
        name, shard = match[1], int(match[2])
        if shard not in (0, 1, 2, 3):
            raise ValueError("Per-layer embeddings require exactly four shards.")
    transpose = name.endswith("_t")
    if transpose:
        name = name[:-2]
    return "model.language_model." + name, transpose, shard


def generated(name, shape, config):
    text = config["text_config"]
    if name in ("rotary.full_attention_inv_freq", "rotary.sliding_attention_inv_freq"):
        kind = "full_attention" if ".full_" in name else "sliding_attention"
        dimension = text["global_head_dim"] if kind == "full_attention" else text["head_dim"]
        parameters = text["rope_parameters"][kind]
        value = 1 / (parameters["rope_theta"] ** (torch.arange(0, dimension, 2, dtype=torch.float32) / dimension))
        if parameters["rope_type"] == "proportional":
            value[int(len(value) * parameters["partial_rotary_factor"]):] = 0
        elif parameters["rope_type"] != "default":
            raise ValueError("Unsupported text RoPE scheme.")
        data = value.numpy()
    elif name == "tower.encoder.rotary_emb.inv_freq":
        theta = config["vision_config"]["rope_parameters"]["rope_theta"]
        dimension = config["vision_config"]["head_dim"] // 2
        data = (np.float32(1) / (np.float32(theta) ** (
            np.arange(0, dimension, 2, dtype=np.float32) / np.float32(dimension)))).astype(np.float16)
    elif name == "pool.bins":
        data = np.arange(shape[0], dtype=np.int64)
    else:
        raise ValueError(f"Unmapped generated parameter: {name}")
    if list(data.shape) != list(shape):
        raise ValueError(f"Generated parameter dimensions differ: {name}")
    return data


def floating_rows(checkpoint, name, transpose, shard, dims, dtype):
    if shard is not None:
        value, kind = checkpoint.mapped(name)
        if transpose or value.shape[0] != 4 * dims[0] or list(value.shape[1:]) != list(dims[1:]):
            raise ValueError("Per-layer embedding cannot be split into the declared shards.")
        flat = value[shard * dims[0]:(shard + 1) * dims[0]].reshape(-1)
        for start in range(0, flat.size, 1024 * 1024):
            yield checkpoint.convert(flat[start:start + 1024 * 1024], kind, dtype)
    elif transpose:
        data = checkpoint.small(name, dtype).T
        if list(data.shape) != list(dims):
            raise ValueError(f"Transposed parameter dimensions differ: {name}")
        yield data
    else:
        if checkpoint.spec(name)[2]["shape"] != list(dims):
            raise ValueError(f"Floating parameter dimensions differ: {name}")
        yield from checkpoint.chunks(name, dtype)


def build(args):
    inputs = read(HERE / "sources.json")
    snapshot = source(inputs["raw"], args.source_dir, args.cache_dir)
    checkpoint, config = Checkpoint(snapshot), read(snapshot / "config.json")
    tied = config["text_config"].get("tie_word_embeddings", config.get("tie_word_embeddings"))
    def initialize_inline(tensor):
        dtype = {onnx.TensorProto.FLOAT16: np.float16, onnx.TensorProto.FLOAT: np.float32,
                 onnx.TensorProto.INT64: np.int64}[tensor.data_type]
        original, transpose, shard = parameter(tensor.name, checkpoint, tied)
        if original in checkpoint.index:
            if transpose or shard is not None:
                raise ValueError("Unexpected inline parameter transformation.")
            data = checkpoint.small(original, dtype)
        elif tensor.name in ("lifted_tensor_0", "lifted_tensor_1"):
            data = np.array(np.finfo(np.float32).min if tensor.name.endswith("_0") else 0, dtype=np.float32)
        else:
            data = generated(tensor.name, tensor.dims, config)
        if list(data.shape) != list(tensor.dims):
            raise ValueError("Inline parameter dimensions differ: " + tensor.name)
        tensor.CopyFrom(onnx.numpy_helper.from_array(data, name=tensor.name))

    graphs, tensors, paths = create_model(HERE, args.output, config, initialize_inline)
    quantized, scales = {}, {}
    for graph in graphs.values():
        values = {tensor.name: tensor for tensor in graph.graph.initializer}
        for node in graph.graph.node:
            if node.op_type == "DequantizeLinear" and node.input[0] in values:
                tensor = values[node.input[0]]
                if tensor.data_type == onnx.TensorProto.INT4:
                    if not external(tensor) or not external(values[node.input[1]]):
                        raise ValueError("Quantized parameters must use external storage.")
                    quantized[tensor.name], scales[tensor.name] = tensor, values[node.input[1]]
    if len(quantized) != 259:
        raise ValueError("Model architecture does not contain all required projections.")
    scale_names = {tensor.name for tensor in scales.values()}
    for name, tensor in tensors.items():
        if name in quantized or name in scale_names:
            continue
        dtype = {onnx.TensorProto.FLOAT16: np.float16, onnx.TensorProto.FLOAT: np.float32,
                 onnx.TensorProto.INT64: np.int64}.get(tensor.data_type)
        original, transpose, shard = parameter(name, checkpoint, tied)
        region = external(tensor)
        if original in checkpoint.index:
            if dtype not in (np.float16, np.float32):
                raise ValueError(f"Unexpected learned parameter type: {name}")
            if region:
                write_tensor(paths[region["location"]], region,
                             floating_rows(checkpoint, original, transpose, shard, tensor.dims, dtype))
            else:
                data = checkpoint.small(original, dtype)
                if transpose:
                    data = data.T
                if shard is not None or list(data.shape) != list(tensor.dims):
                    raise ValueError(f"Inline parameter dimensions differ: {name}")
                tensor.CopyFrom(onnx.numpy_helper.from_array(data, name=name))
        elif region or name == "tower.encoder.rotary_emb.inv_freq":
            data = generated(name, tensor.dims, config)
            if region:
                write_tensor(paths[region["location"]], region, iter((data,)))
            else:
                tensor.CopyFrom(onnx.numpy_helper.from_array(data, name=name))
    for index, (name, tensor) in enumerate(quantized.items(), 1):
        if not name.endswith("_Q"):
            raise ValueError(f"Unexpected quantized parameter name: {name}")
        original, transpose, shard = parameter(name[:-2], checkpoint, tied)
        if transpose or shard is not None or original not in checkpoint.index:
            raise ValueError(f"Unmapped quantized parameter: {name}")
        write_projection(tensor, scales[name], paths, reference_rows(checkpoint, original, *tensor.dims))
        if index % 16 == 0:
            print(f"Generated projections: {index}/259", flush=True)
    finish(HERE, args.output, graphs, paths, args.tokenizer_dir, args.cache_dir, config)


if __name__ == "__main__":
    build(arguments(__doc__))

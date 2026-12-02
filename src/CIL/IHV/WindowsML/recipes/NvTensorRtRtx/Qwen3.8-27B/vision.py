"""Export the public Qwen vision tower with dynamic patch geometry."""

import math
import shutil
from pathlib import Path

import numpy as np
import onnx
import torch
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from common import Checkpoint


class Wrapper(torch.nn.Module):
    def __init__(self, vision, config):
        super().__init__()
        self.vm = vision
        self.dtype = torch.float16
        self.side = math.isqrt(config.num_position_embeddings)
        self.nh = config.num_heads
        self.hd = config.hidden_size // config.num_heads
        self.merge = config.spatial_merge_size
        weight = vision.patch_embed.proj.weight.detach().reshape(config.hidden_size, -1).T.contiguous()
        self.patch_w = torch.nn.Parameter(weight)
        self.patch_b = torch.nn.Parameter(vision.patch_embed.proj.bias.detach().clone())
        dimension = self.hd // 2
        frequency = 1.0 / (10000 ** (torch.arange(0, dimension, 2).float() / dimension))
        self.register_buffer("inv_freq", frequency)

    def axis(self, position, size):
        coordinate = position.float() * (self.side - 1) / (size - 1).clamp(min=1).float()
        floor = coordinate.floor()
        lower = floor.long().clamp(0, self.side - 1)
        upper = (floor.long() + 1).clamp(0, self.side - 1)
        distance_lower = (coordinate - floor).abs()
        distance_upper = (coordinate - floor - 1).abs()
        lower_weight = (1 - distance_lower).clamp(min=0)
        upper_weight = (1 - distance_upper).clamp(min=0)
        return lower, upper, lower_weight, upper_weight

    def forward(self, pixel_values, image_grid_thw):
        patches = pixel_values.shape[0]
        height = image_grid_thw[0, 1]
        width = image_grid_thw[0, 2]
        merge = self.merge
        within = torch.arange(patches, device=pixel_values.device) % (height * width)
        block_width = width // merge
        column = ((within // (merge * merge)) % block_width) * merge + within % merge
        row = (within // (merge * merge * block_width)) * merge + (within // merge) % merge
        h0, h1, hw0, hw1 = self.axis(row, height)
        w0, w1, ww0, ww1 = self.axis(column, width)
        table = self.vm.pos_embed.weight
        position = (
            table[h0 * self.side + w0].float() * (hw0 * ww0).unsqueeze(1)
            + table[h0 * self.side + w1].float() * (hw0 * ww1).unsqueeze(1)
            + table[h1 * self.side + w0].float() * (hw1 * ww0).unsqueeze(1)
            + table[h1 * self.side + w1].float() * (hw1 * ww1).unsqueeze(1)
        )
        x = pixel_values.to(self.dtype) @ self.patch_w + self.patch_b
        x = x + position.to(self.dtype)
        fr = row.float().unsqueeze(1) * self.inv_freq
        fc = column.float().unsqueeze(1) * self.inv_freq
        phase = torch.cat([fr, fc], -1)
        phase = torch.cat([phase, phase], -1)
        cosine, sine = phase.cos().unsqueeze(1), phase.sin().unsqueeze(1)

        def rope(value):
            value = value.float()
            rotated = torch.cat([-value[..., self.hd // 2:], value[..., :self.hd // 2]], dim=-1)
            return value * cosine + rotated * sine

        for block in self.vm.blocks:
            attention = block.attn
            y = block.norm1(x)
            qkv = attention.qkv(y).reshape(patches, 3, self.nh, self.hd)
            query, key, value = qkv.select(1, 0), qkv.select(1, 1), qkv.select(1, 2)
            query = rope(query).to(self.dtype).transpose(0, 1)
            key = rope(key).to(self.dtype).transpose(0, 1)
            value = value.transpose(0, 1)
            scores = torch.matmul(query, key.transpose(1, 2)) * attention.scaling
            probabilities = torch.softmax(scores.float(), dim=-1).to(self.dtype)
            output = torch.matmul(probabilities, value).transpose(0, 1).reshape(patches, -1)
            x = x + attention.proj(output)
            x = x + block.mlp(block.norm2(x))
        return self.vm.merger(x)


def export(snapshot: Path, directory: Path) -> Path:
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True).vision_config
    with torch.device("meta"):
        vision = Qwen3_5VisionModel(config)
    checkpoint = Checkpoint(snapshot)
    state = {}
    for name in vision.state_dict():
        original = "model.visual." + name
        if original not in checkpoint.index:
            if name == "rotary_pos_emb.inv_freq":
                continue
            raise ValueError(f"Missing public vision checkpoint parameter: {original}")
        values = checkpoint.small(original, np.float16)
        state[name] = torch.from_numpy(values)
    result = vision.load_state_dict(state, strict=False, assign=True)
    if set(result.missing_keys) - {"rotary_pos_emb.inv_freq"} or result.unexpected_keys:
        raise ValueError(f"Vision checkpoint layout differs: {result}")
    wrapper = Wrapper(vision, config).eval()
    directory.mkdir(parents=True, exist_ok=False)
    target = directory / "vision.onnx"
    pixels = torch.zeros((4128, 1536), dtype=torch.float32)
    grid = torch.tensor([[1, 48, 86]], dtype=torch.int64)
    patch_groups = torch.export.Dim("k", min=1)
    torch.onnx.export(
        wrapper, (pixels, grid), target,
        input_names=["pixel_values", "image_grid_thw"], output_names=["image_features"],
        dynamic_shapes={"pixel_values": {0: 4 * patch_groups}, "image_grid_thw": {}},
        opset_version=20, dynamo=True, optimize=False, external_data=True, verbose=False,
    )
    return target


def image_attention(model, frames, patches):
    producers = {output: node for node in model.graph.node for output in node.output}
    consumers = {}
    for node in model.graph.node:
        for value in node.input:
            consumers.setdefault(value, []).append(node)

    def only(value, operation):
        found = consumers[value]
        if len(found) != 1 or found[0].op_type != operation:
            raise ValueError(f"Expected a single {operation} consumer of {value}")
        return found[0]

    info = {value.name: value for value in model.graph.value_info}
    replacements, removed = {}, set()
    count = 0
    for softmax in [node for node in model.graph.node if node.op_type == "Softmax"]:
        cast = producers[softmax.input[0]]
        scale = producers[cast.input[0]]
        scores = producers[scale.input[0]]
        if (cast.op_type, scale.op_type, scores.op_type) != ("Cast", "Mul", "MatMul"):
            raise ValueError("Vision attention has an unsupported score calculation.")
        query, key_t = (producers[value] for value in scores.input)
        key = producers[key_t.input[0]]
        probability = only(softmax.output[0], "Cast")
        context = only(probability.output[0], "MatMul")
        value = producers[context.input[1]]
        restored = only(context.output[0], "Transpose")
        clone = only(restored.output[0], "Identity")
        flattened = only(clone.output[0], "Reshape")
        dimensions = info[query.input[0]].type.tensor_type.shape.dim
        heads, head_size = dimensions[-2].dim_value, dimensions[-1].dim_value
        if heads <= 0 or head_size <= 0:
            raise ValueError("Vision attention geometry must be explicit.")
        prefix = f"camera_fused_attention_{count}"
        shape, flat, sizes = prefix + "_batch_shape", prefix + "_output_shape", prefix + "_split_sizes"
        model.graph.initializer.extend([
            onnx.helper.make_tensor(shape, onnx.TensorProto.INT64, [3], [frames, patches, heads * head_size]),
            onnx.helper.make_tensor(flat, onnx.TensorProto.INT64, [2], [frames * patches, heads * head_size]),
            onnx.helper.make_tensor(sizes, onnx.TensorProto.INT64, [frames], [1] * frames),
        ])
        nodes, pieces, batches = [], [], []
        for label, source in (("query", query), ("key", key), ("value", value)):
            batched = prefix + "_" + label
            nodes.append(onnx.helper.make_node("Reshape", [source.input[0], shape], [batched], name=batched))
            chunks = [f"{prefix}_{label}_frame_{index}" for index in range(frames)]
            pieces.append(chunks)
            batches.append(batched)
        for batched, chunks in zip(batches, pieces):
            nodes.append(onnx.helper.make_node("Split", [batched, sizes], chunks, axis=0, name=batched + "_split"))
        outputs = []
        for index in range(frames):
            name = prefix + f"_frame_{index}"
            outputs.append(name + "_output")
            nodes.append(onnx.helper.make_node(
                "MultiHeadAttention", [piece[index] for piece in pieces], [outputs[-1]],
                name=name, domain="com.microsoft", num_heads=heads, scale=float(head_size ** -0.5)))
        joined = prefix + "_output"
        nodes.append(onnx.helper.make_node("Concat", outputs, [joined], axis=0, name=prefix + "_join_frames"))
        nodes.append(onnx.helper.make_node("Reshape", [joined, flat], list(flattened.output),
                                         name=prefix + "_flatten"))
        replacements[flattened.name] = nodes
        removed.update(node.name for node in (
            query, key, key_t, value, scores, scale, cast, softmax, probability,
            context, restored, clone, flattened))
        count += 1
    if count != 27:
        raise ValueError(f"The vision tower must have 27 attention blocks, found {count}.")
    nodes = []
    for node in model.graph.node:
        nodes.extend(replacements.get(node.name, []))
        if node.name not in removed:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    produced = {value for node in nodes for value in node.output}
    values = [value for value in model.graph.value_info if value.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(values)
    if not any(item.domain == "com.microsoft" for item in model.opset_import):
        model.opset_import.append(onnx.helper.make_opsetid("com.microsoft", 1))


def configure(source: Path, output: Path, frames=8, width=1376, height=768):
    model = onnx.load(source, load_external_data=False)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    values = {value.name: value for value in model.graph.value_info}
    outputs = {value.name for value in model.graph.output}
    ordered = [values[name] for node in model.graph.node for name in node.output
               if name in values and name not in outputs]
    del model.graph.value_info[:]
    model.graph.value_info.extend(ordered)
    patches = (width // 16) * (height // 16)
    grid = next(value for value in model.graph.input if value.name == "image_grid_thw")
    model.graph.input.remove(grid)
    model.graph.initializer.append(onnx.numpy_helper.from_array(
        np.tile(np.array([[1, height // 16, width // 16]], dtype=np.int64), (frames, 1)),
        name="image_grid_thw"))
    model.graph.input[0].type.tensor_type.shape.dim[0].ClearField("dim_param")
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = frames * patches
    model.graph.output[0].type.tensor_type.shape.dim[0].ClearField("dim_param")
    model.graph.output[0].type.tensor_type.shape.dim[0].dim_value = frames * patches // 4
    image_attention(model, frames, patches)
    aliases, constants, initializers = {}, {}, []
    for tensor in model.graph.initializer:
        if tensor.name.startswith("camera_fused_attention_"):
            key = (tensor.data_type, tuple(tensor.dims), tuple(tensor.int64_data))
            if key in constants:
                aliases[tensor.name] = constants[key]
                continue
            constants[key] = tensor.name
        initializers.append(tensor)
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            node.input[index] = aliases.get(name, name)
    names = {
        "camera_fused_attention_0_batch_shape": "camera_mha_batch_shape",
        "camera_fused_attention_0_output_shape": "camera_mha_output_shape",
        "camera_fused_attention_0_split_sizes": "camera_single_frame_split_sizes",
    }
    for tensor in initializers:
        tensor.name = names.get(tensor.name, tensor.name)
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            node.input[index] = names.get(name, name)
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    target = output / "vision.onnx.data"
    offset = 0
    with target.open("xb") as destination:
        for tensor in model.graph.initializer:
            region = {item.key: item.value for item in tensor.external_data}
            if not region:
                continue
            length = int(region["length"])
            offset = (offset + 4095) // 4096 * 4096
            destination.seek(offset)
            with (source.parent / region["location"]).open("rb") as incoming:
                incoming.seek(int(region.get("offset", 0)))
                remaining = length
                while remaining:
                    data = incoming.read(min(remaining, 16 * 1024 * 1024))
                    if not data:
                        raise ValueError("Source vision tensor storage is truncated.")
                    destination.write(data)
                    remaining -= len(data)
            tensor.ClearField("external_data")
            for key, text in (("location", "vision.onnx.data"), ("offset", str(offset)), ("length", str(length))):
                tensor.external_data.add(key=key, value=text)
            offset += length
    return model, offset

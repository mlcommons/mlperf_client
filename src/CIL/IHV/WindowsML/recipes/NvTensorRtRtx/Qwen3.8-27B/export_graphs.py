"""Construct the Qwen3.8 decoder from the public Mobius model definition."""

import math
from pathlib import Path

import numpy as np
import onnx
import onnx_ir as ir
from onnx_ir.passes import common as ir_passes

import mobius
from mobius._passes import FoldTransposedInitializerPass
from mobius.components._rms_norm import PostGatedRMSNorm
from mobius.models.qwen35 import Qwen35VL3ModelCausalLMModel

from common import Checkpoint, image_embedding, read


def swish(op, value):
    return op.Swish(value)


class FloatPostGatedNorm(PostGatedRMSNorm):
    def forward(self, op, hidden_states, gate):
        x = op.Cast(hidden_states, to=ir.DataType.FLOAT)
        weight = op.Cast(self.weight, to=ir.DataType.FLOAT)
        normalized = op.RMSNormalization(
            x, weight, epsilon=self.variance_epsilon, stash_type=1, axis=-1)
        gate = op.Cast(gate, to=ir.DataType.FLOAT)
        return op.CastLike(op.Mul(normalized, op.Swish(gate)), hidden_states)


class Model(Qwen35VL3ModelCausalLMModel):
    def __init__(self, config):
        super().__init__(config)
        for layer in self.decoder.model.layers:
            layer.mlp.act_fn = swish
            if layer.layer_type == "linear_attention":
                previous = layer.linear_attn.norm
                replacement = FloatPostGatedNorm(
                    config.linear_value_head_dim, eps=config.rms_norm_eps)
                replacement.weight = previous.weight
                layer.linear_attn.norm = replacement


def decoder(snapshot: Path, source_parameter):
    package = mobius.build(
        str(snapshot), module_class=Model, dtype="f16",
        load_weights=False, execution_provider="trt-rtx")
    model = package["decoder"]
    checkpoint = Checkpoint(snapshot)
    for value in model.graph.initializers.values():
        if value.const_value is not None:
            continue
        original, transform = source_parameter(value.name)
        if transform != "identity" or original not in checkpoint.index:
            raise ValueError(f"Unmapped public decoder parameter: {value.name}")
        dtype = onnx.helper.tensor_dtype_to_np_dtype(int(value.dtype))

        def materialize(name=original, kind=dtype):
            matrix, precision = checkpoint.mapped(name)
            return ir.tensor(checkpoint.convert(matrix, precision, kind))

        value.const_value = ir.LazyTensor(
            materialize, dtype=value.dtype, shape=value.shape, name=value.name)
    FoldTransposedInitializerPass()(model)
    ir_passes.RemoveUnusedNodesPass()(model)
    for value in model.graph.initializers.values():
        size = math.prod(int(dim) for dim in value.shape) * value.dtype.itemsize
        if size >= 512:
            value.const_value = ir.ExternalTensor(
                "text.onnx.data", 0, size, value.dtype, shape=value.shape, name=value.name)
    graph = ir.to_proto(model)
    parameters = {value.name: value for value in graph.graph.initializer}
    quantized = {}
    nodes = []
    for node in graph.graph.node:
        if node.op_type == "MatMul" and node.input[1] in parameters:
            weight = parameters[node.input[1]]
            if weight.name.endswith("_t") and weight.dims[1] >= 128:
                name = weight.name
                k, n = weight.dims
                if k % 32 or n % 2:
                    raise ValueError(f"Unsupported QDQ projection shape: {name}")
                quantized[name] = (
                    onnx.TensorProto(name=name + "_Q", data_type=onnx.TensorProto.INT4, dims=[k, n]),
                    onnx.TensorProto(name=name + "_scale", data_type=onnx.TensorProto.FLOAT16, dims=[k // 32, n]),
                )
                nodes.append(onnx.helper.make_node(
                    "DequantizeLinear", [name + "_Q", name + "_scale"], [name + "_DQ"],
                    name=name + "/DequantizeLinear", axis=0, block_size=32))
                node.input[1] = name + "_DQ"
        nodes.append(node)
    if len(quantized) != 401:
        raise ValueError("The decoder does not contain all 401 quantized projections.")
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    initializers = [value for value in graph.graph.initializer if value.name not in quantized]
    initializers.extend(value for pair in quantized.values() for value in pair)
    config = read(snapshot / "config.json")["text_config"]
    offset = config["vocab_size"] * config["hidden_size"] * 2
    for value in initializers:
        size = (math.prod(value.dims) + 1) // 2 if value.data_type == onnx.TensorProto.INT4 else (
            math.prod(value.dims) * onnx.helper.tensor_dtype_to_np_dtype(value.data_type).itemsize)
        if not value.external_data and value.name not in {
            tensor.name for pair in quantized.values() for tensor in pair
        }:
            continue
        offset = (offset + 4095) // 4096 * 4096
        value.ClearField("raw_data")
        value.ClearField("external_data")
        for key, text in (("location", "text.onnx.data"), ("offset", str(offset)), ("length", str(size))):
            value.external_data.add(key=key, value=text)
        value.data_location = onnx.TensorProto.EXTERNAL
        offset += size
    initializers.append(onnx.helper.make_tensor(
        "autoregressive_last_token_index", onnx.TensorProto.INT64, [1], [-1]))
    del graph.graph.initializer[:]
    graph.graph.initializer.extend(initializers)
    projection = next(node for node in graph.graph.node if "logits" in node.output)
    nodes = list(graph.graph.node)
    position = nodes.index(projection)
    nodes.insert(position, onnx.helper.make_node(
        "Gather", [projection.input[0], "autoregressive_last_token_index"],
        ["autoregressive_last_hidden_token"], axis=1, name="SelectLastTokenForAutoregressiveLogits"))
    projection.input[0] = "autoregressive_last_hidden_token"
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    logits = next(value for value in graph.graph.output if value.name == "logits")
    logits.type.tensor_type.shape.dim[1].ClearField("dim_param")
    logits.type.tensor_type.shape.dim[1].dim_value = 1
    inputs = []
    embedded = None
    for value in graph.graph.input:
        if value.name == "inputs_embeds":
            embedded = value
        else:
            inputs.append(value)
    if embedded is None:
        raise ValueError("The decoder is missing its embedding input.")
    embedded.type.tensor_type.shape.dim[1].dim_param = "sequence"
    inputs.append(embedded)
    del graph.graph.input[:]
    graph.graph.input.extend(inputs)
    for value in list(graph.graph.input) + list(graph.graph.output):
        if value.name == "inputs_embeds":
            continue
        for dim in value.type.tensor_type.shape.dim:
            if dim.HasField("dim_param"):
                dim.dim_param = "component.decoder." + dim.dim_param
    produced = {value for node in graph.graph.node for value in node.output}
    outputs = {value.name for value in graph.graph.output}
    info = [value for value in graph.graph.value_info if value.name in produced and value.name not in outputs]
    for value in info:
        for dim in value.type.tensor_type.shape.dim:
            if dim.HasField("dim_param"):
                dim.ClearField("dim_param")
    del graph.graph.value_info[:]
    graph.graph.value_info.extend(info)
    graph.graph.name = "multimodal_decoder"
    graph.ir_version = 12
    graph.ClearField("functions")
    return graph, offset


def embedding(config):
    text = config["text_config"]
    hidden, vocabulary = text["hidden_size"], text["vocab_size"]
    weight_name = "emb/embedding.embed_tokens.weight"
    weight = onnx.TensorProto(
        name=weight_name, data_type=onnx.TensorProto.FLOAT16, dims=[vocabulary, hidden])
    for key, value in (("location", "text.onnx.data"), ("offset", "0"),
                       ("length", str(vocabulary * hidden * 2))):
        weight.external_data.add(key=key, value=value)
    weight.data_location = onnx.TensorProto.EXTERNAL
    return image_embedding(
        weight, config["image_token_id"], "multimodal_embedding", 12, 24,
        "emb/embedding/embed_tokens/Gather_node_0", "emb/v_embedding.embed_tokens.Gather_0")

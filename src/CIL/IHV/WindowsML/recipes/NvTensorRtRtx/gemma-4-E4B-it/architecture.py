"""Export Gemma4 from public Transformers code and construct its split embedding."""

import types

import numpy as np
import onnx
import onnx_ir as ir
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from transformers import Gemma4Config
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4MultimodalEmbedder,
    Gemma4TextModel,
    Gemma4VisionModel,
    apply_rotary_pos_emb,
)

from common import clean_graph, external, read


class ConcatKVDecoder(nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.layers = model.layers
        self.norm = model.norm
        self.rotary = model.rotary_emb
        self.lm_weight = model.embed_tokens.weight
        self.config = config
        self.cache_layers = config.num_hidden_layers - config.num_kv_shared_layers

    def attention(self, index, hidden, cos, sin, mask, past_key, past_value, shared):
        attention = self.layers[index].self_attn
        sequence = hidden.shape[1]
        shape = (1, sequence, -1, attention.head_dim)
        query = attention.q_proj(hidden).view(shape)
        query = attention.q_norm(query)
        query = apply_rotary_pos_emb(query, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        if attention.is_kv_shared_layer:
            key, value = shared[attention.layer_type]
        else:
            key = attention.k_proj(hidden).view(shape)
            value = attention.v_proj(hidden).view(shape)
            key = attention.k_norm(key)
            key = apply_rotary_pos_emb(key, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            value = attention.v_norm(value).transpose(1, 2)
            key = torch.cat((past_key, key), dim=2)
            value = torch.cat((past_value, value), dim=2)
            shared[attention.layer_type] = (key, value)
        present = key, value

        def repeat(tensor):
            batch, heads, length, dimension = tensor.shape
            groups = attention.num_key_value_groups
            return tensor.unsqueeze(2).expand(batch, heads, groups, length, dimension).reshape(
                batch, heads * groups, length, dimension
            )

        key, value = repeat(key), repeat(value)
        weights = torch.matmul(query, key.transpose(2, 3)).float() + mask
        weights = torch.softmax(weights, dim=-1).to(hidden.dtype)
        result = torch.matmul(weights, value).transpose(1, 2).reshape(1, sequence, -1)
        return attention.o_proj(result), present

    def forward(self, inputs_embeds, attention_mask, per_layer_inputs, *past):
        config = self.config
        batch, sequence, _ = inputs_embeds.shape
        total = attention_mask.shape[1]
        previous = total - sequence
        query_position = torch.arange(sequence, dtype=torch.int64) + previous
        key_position = torch.arange(total, dtype=torch.int64)
        position_ids = query_position.unsqueeze(0).expand(batch, sequence)
        distance = query_position[:, None] - key_position[None, :]
        padding = attention_mask[:, None, None, :] > 0
        causal = (distance >= 0)[None, None] & padding
        sliding = causal & (distance < config.sliding_window)[None, None]
        negative = torch.tensor(torch.finfo(torch.float32).min)
        zero = torch.tensor(0.0)
        masks = {
            "full_attention": torch.where(causal, zero, negative),
            "sliding_attention": torch.where(sliding, zero, negative),
        }
        rope = {kind: self.rotary(inputs_embeds, position_ids, kind)
                for kind in ("full_attention", "sliding_attention")}
        ple = per_layer_inputs.reshape(batch, sequence, config.num_hidden_layers,
                                       config.hidden_size_per_layer_input)
        hidden = inputs_embeds
        shared, present = {}, []
        for index, layer in enumerate(self.layers):
            kind = config.layer_types[index]
            cos, sin = rope[kind]
            key, value = past[2 * index:2 * index + 2] if index < self.cache_layers else (None, None)
            residual = hidden
            result = layer.input_layernorm(hidden)
            result, cache = self.attention(index, result, cos, sin, masks[kind], key, value, shared)
            if index < self.cache_layers:
                present.extend(cache)
            hidden = residual + layer.post_attention_layernorm(result)
            residual = hidden
            result = layer.mlp(layer.pre_feedforward_layernorm(hidden))
            hidden = residual + layer.post_feedforward_layernorm(result)
            residual = hidden
            result = layer.act_fn(layer.per_layer_input_gate(hidden)) * ple[:, :, index, :]
            result = layer.post_per_layer_input_norm(layer.per_layer_projection(result))
            hidden = (residual + result) * layer.layer_scalar
        hidden = self.norm(hidden)
        logits = torch.matmul(hidden, self.lm_weight.t()).float()
        cap = config.final_logit_softcapping
        logits = (torch.tanh(logits / cap) * cap).to(inputs_embeds.dtype)
        return logits, *present


def axial_frequencies(self, frequencies):
    height = frequencies.select(2, 0)
    width = frequencies.select(2, 1)
    return torch.cat((height, height, width, width), dim=-1)


class SpatialPool(nn.Module):
    def __init__(self, config, tokens):
        super().__init__()
        self.register_buffer("bins", torch.arange(tokens))
        self.root = config.hidden_size ** 0.5
        self.kernel = config.pooling_kernel_size

    def forward(self, hidden_states, pixel_position_ids):
        kernel = self.kernel
        max_x = pixel_position_ids[..., 0].max(dim=-1, keepdim=True)[0] + 1
        indices = torch.div(pixel_position_ids, kernel, rounding_mode="floor")
        indices = indices[..., 0] + (max_x // kernel) * indices[..., 1]
        weights = (indices.unsqueeze(-1) == self.bins).float() / (kernel * kernel)
        output = weights.transpose(1, 2) @ hidden_states.float()
        return output * self.root


class VisionEncoder(nn.Module):
    def __init__(self, tower, embedder, config, tokens):
        super().__init__()
        self.tower = tower
        self.embedder = embedder
        self.pool = SpatialPool(config.vision_config, tokens)
        rotary = self.tower.encoder.rotary_emb
        rotary.inv_freq = rotary.inv_freq.half()
        rotary.recomposition_frequencies = types.MethodType(axial_frequencies, rotary)

    def forward(self, pixel_values, pixel_position_ids):
        tower = self.tower
        no_pad = torch.zeros(pixel_position_ids.shape[:2], dtype=torch.bool)
        hidden = tower.patch_embedder(pixel_values, pixel_position_ids, no_pad)
        positions = tower.encoder.rotary_emb(hidden, pixel_position_ids)
        for layer in tower.encoder.layers:
            hidden = layer(hidden, attention_mask=None, position_embeddings=positions,
                           position_ids=pixel_position_ids)
        pooled = self.pool(hidden, pixel_position_ids)
        pooled = pooled.to(hidden.dtype).reshape(-1, pooled.shape[-1])
        return self.embedder(inputs_embeds=pooled)


def export_component(config, component, initialize_inline):
    original_dtype = torch.get_default_dtype()
    try:
        with FakeTensorMode():
            torch.set_default_dtype(torch.float16)
            if component == "vision":
                model = VisionEncoder(
                    Gemma4VisionModel(config.vision_config),
                    Gemma4MultimodalEmbedder(config.vision_config, config.text_config),
                    config, 256,
                ).eval()
                vision = config.vision_config
                patches = 256 * vision.pooling_kernel_size ** 2
                inputs = (torch.empty((2, patches, 3 * vision.patch_size ** 2), dtype=torch.float16),
                          torch.zeros((2, patches, 2), dtype=torch.int64))
                names, outputs = ["pixel_values", "pixel_position_ids"], ["image_features"]
                dynamic = ({0: torch.export.Dim("num_images")}, {0: torch.export.Dim("num_images")})
                opset = 20
            else:
                text = config.text_config
                model = ConcatKVDecoder(Gemma4TextModel(text), text).eval()
                dimensions = [text.per_layer_config[index].head_dim
                              for index in range(model.cache_layers)]
                cache = [torch.empty((1, text.num_key_value_heads, 3, dimension), dtype=torch.float16)
                         for dimension in dimensions for _ in range(2)]
                inputs = (torch.empty((1, 2, text.hidden_size), dtype=torch.float16),
                          torch.ones((1, 5), dtype=torch.int64),
                          torch.empty((1, 2, text.num_hidden_layers * text.hidden_size_per_layer_input),
                                      dtype=torch.float16), *cache)
                names = ["inputs_embeds", "attention_mask", "per_layer_inputs"] + [
                    f"past_key_values.{index}.{kind}"
                    for index in range(model.cache_layers) for kind in ("key", "value")]
                outputs = ["logits"] + [f"present.{index}.{kind}"
                                       for index in range(model.cache_layers) for kind in ("key", "value")]
                dim = torch.export.Dim.AUTO
                dynamic = ({0: dim, 1: dim}, {0: dim, 1: dim}, {0: dim, 1: dim},
                           tuple({0: dim, 2: dim} for _ in cache))
                opset = 24
            torch.set_default_dtype(torch.float32)
            program = torch.onnx.export(
                model, inputs, input_names=names, output_names=outputs, dynamic_shapes=dynamic,
                opset_version=opset, optimize=False, verbose=False,
            )
    finally:
        torch.set_default_dtype(original_dtype)
    for name, value in program.model.graph.initializers.items():
        value.const_value = ir.ExternalTensor(
            "source.data", 0, value.const_value.nbytes, value.dtype, shape=value.shape, name=name,
        )
    graph = ir.serde.serialize_model(program.model)
    for tensor in graph.graph.initializer:
        if int(external(tensor)["length"]) < 256:
            initialize_inline(tensor)
    return graph


def infer_annotations(model):
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, data_prop=True)
    infos = {value.name: value for value in model.graph.value_info}
    outputs = {value.name for value in model.graph.output}
    del model.graph.value_info[:]
    for node in model.graph.node:
        for name in node.output:
            if name not in outputs:
                model.graph.value_info.append(infos[name])
    return model


def rewrite_splits(model):
    constants = {node.output[0]: numpy_helper.to_array(next(
        attribute.t for attribute in node.attribute if attribute.name == "value"))
        for node in model.graph.node if node.op_type == "Constant"
        and any(attribute.name == "value" for attribute in node.attribute)}
    splits, identities = {}, 0
    for node in model.graph.node:
        if node.op_type == "SplitToSequence":
            name = node.output[0]
            outputs = [name + "__" + str(index) for index in range(len(constants[node.input[1]]))]
            splits[name] = outputs
            axis = next(attribute.i for attribute in node.attribute if attribute.name == "axis")
            node.op_type = "Split"
            del node.attribute[:]
            node.attribute.append(helper.make_attribute("axis", axis))
            del node.output[:]
            node.output.extend(outputs)
        elif node.op_type == "SequenceAt" and node.input[0] in splits:
            selected = splits[node.input[0]][int(constants[node.input[1]])]
            identities += 1
            node.op_type = "Identity"
            node.name = "n0" if identities == 1 else "n0_" + str(identities)
            del node.input[:]
            node.input.append(selected)


def tensor_definition(name, dimensions, dtype=TensorProto.FLOAT16):
    tensor = TensorProto(name=name, data_type=dtype)
    tensor.dims.extend(dimensions)
    return tensor


def construct_embedding(config):
    text = config.text_config
    layers, width, hidden = text.num_hidden_layers, text.hidden_size_per_layer_input, text.hidden_size
    packed = layers * width
    table = "emb/embedding.embed_tokens_per_layer.weight"
    nodes = []

    def node(operation, inputs, outputs, name="", **attributes):
        nodes.append(helper.make_node(operation, inputs, outputs, name=name, **attributes))

    def embedding_node(operation, inputs, number, component="", **attributes):
        prefix = component + "." if component else ""
        output = f"emb/v_embedding.{prefix}{operation}_{number}"
        path = component + "/" if component else ""
        node(operation, inputs, [output], f"emb/embedding/{path}{operation}_node_{number}", **attributes)
        return output

    def scalar(value):
        return numpy_helper.from_array(np.array(value, dtype=np.float16))

    visual = "gemma_visual"
    node("Equal", ["input_ids", visual + "_image_token"], [visual + "_mask"])
    node("Where", [visual + "_mask", visual + "_zero", "input_ids"], [visual + "_safe_ids"])
    node("Cast", [visual + "_mask"], [visual + "_mask_i64"], to=TensorProto.INT64)
    node("CumSum", [visual + "_mask_i64", visual + "_sequence_axis"], [visual + "_indices"])
    node("Concat", [visual + "_dummy", "image_features"], [visual + "_features"], axis=0)
    node("Unsqueeze", [visual + "_mask", visual + "_last_axis"], [visual + "_expanded_mask"])
    embedding = embedding_node("Gather", ["emb/embedding.embed_tokens.weight", visual + "_safe_ids"],
                               0, "embed_tokens")
    scale = embedding_node("Constant", [], 1, "embed_tokens", value=scalar(hidden ** 0.5))
    scaled = embedding_node("Mul", [embedding, scale], 2, "embed_tokens")
    node("Gather", [visual + "_features", visual + "_indices"], [visual + "_aligned"], axis=0)
    node("Where", [visual + "_expanded_mask", visual + "_aligned", scaled],
         ["inputs_embeds"], "InjectRealGemmaVisionFeatures")
    image = embedding_node("Constant", [], 3, value_int=config.image_token_id)
    image_mask = embedding_node("Equal", ["input_ids", image], 4)
    zero = embedding_node("Constant", [], 11, value_int=text.pad_token_id)
    audio = embedding_node("Constant", [], 19, value_int=config.audio_token_id)
    projected = embedding_node("MatMul", ["inputs_embeds", "emb/embedding.per_layer_model_projection.weight_t"],
                               36, "per_layer_model_projection")
    model_scale = f"emb/const_{hidden ** -0.5}_f16"
    projected = embedding_node("Mul", [projected, model_scale], 37)
    shape = embedding_node("Constant", [], 38, value_ints=[0, 0, layers, width])
    projected = embedding_node("Reshape", [projected, shape], 39)
    projected = embedding_node("RMSNormalization",
                               [projected, "emb/embedding.per_layer_projection_norm.weight"],
                               40, "per_layer_projection_norm", axis=-1, epsilon=text.rms_norm_eps)
    ids = embedding_node("Where", [image_mask, zero, "input_ids"], 44)
    audio_mask = embedding_node("Equal", [ids, audio], 46)
    ids = embedding_node("Where", [audio_mask, zero, ids], 47)
    rows = text.vocab_size_per_layer_input // 4
    for index in range(4):
        base = f"{table}__sharded"
        shifted, clipped, gathered = [f"{base}_{kind}_{index}" for kind in ("shifted", "clipped", "gather")]
        node("Sub", [ids, f"{base}_start_{index}"], [shifted])
        node("Clip", [shifted, base + "_zero", base + "_max"], [clipped])
        node("Gather", [f"{base}_weight_{index}", clipped], [gathered], axis=0)
    for index in range(2, -1, -1):
        base = table + "__sharded"
        less, condition = f"{base}_less_{index}", f"{base}_condition_{index}"
        node("Less", [ids, f"{base}_start_{index + 1}"], [less])
        node("Unsqueeze", [less, base + "_axis"], [condition])
        right = f"{base}_gather_3" if index == 2 else f"{base}_merged_{index + 1}"
        output = f"{base}_merged_{index}" if index else "emb/v_embedding.embed_tokens_per_layer.Gather_48"
        node("Where", [condition, f"{base}_gather_{index}", right], [output])
    scale = embedding_node("Constant", [], 49, "embed_tokens_per_layer", value=scalar(width ** 0.5))
    per_layer = embedding_node("Mul", [output, scale], 50, "embed_tokens_per_layer")
    per_layer = embedding_node("Reshape", [per_layer, shape], 52)
    per_layer = embedding_node("Add", [projected, per_layer], 53)
    input_scale = f"emb/const_{2.0 ** -0.5}_f16"
    per_layer = embedding_node("Mul", [per_layer, input_scale], 54)
    shape = embedding_node("Constant", [], 55, value_ints=[0, 0, packed])
    embedding_node("Reshape", [per_layer, shape], 56)
    nodes[-1].output[0] = "emb/per_layer_inputs"
    node("Identity", ["emb/per_layer_inputs"], ["per_layer_inputs"], "emb/out_per_layer_inputs")
    tensors = [
        tensor_definition("emb/embedding.embed_tokens.weight", [text.vocab_size, hidden]),
        numpy_helper.from_array(np.array(hidden ** -0.5, dtype=np.float16), name=model_scale),
        tensor_definition("emb/embedding.per_layer_projection_norm.weight", [width]),
        numpy_helper.from_array(np.array(2.0 ** -0.5, dtype=np.float16), name=input_scale),
        tensor_definition("emb/embedding.per_layer_model_projection.weight_t", [hidden, packed]),
        helper.make_tensor(table + "__sharded_zero", TensorProto.INT64, [], [0]),
        helper.make_tensor(table + "__sharded_max", TensorProto.INT64, [], [rows - 1]),
        helper.make_tensor(table + "__sharded_axis", TensorProto.INT64, [1], [-1]),
    ]
    for index in range(4):
        tensors.extend([
            tensor_definition(f"{table}__sharded_weight_{index}", [rows, packed]),
            helper.make_tensor(f"{table}__sharded_start_{index}", TensorProto.INT64, [], [index * rows]),
        ])
    tensors.extend([
        helper.make_tensor(visual + "_image_token", TensorProto.INT64, [], [config.image_token_id]),
        helper.make_tensor(visual + "_zero", TensorProto.INT64, [], [0]),
        helper.make_tensor(visual + "_sequence_axis", TensorProto.INT64, [], [1]),
        helper.make_tensor(visual + "_last_axis", TensorProto.INT64, [1], [-1]),
        helper.make_tensor(visual + "_dummy", TensorProto.FLOAT16, [1, hidden], [0] * hidden),
    ])
    outputs = [
        helper.make_tensor_value_info("inputs_embeds", TensorProto.FLOAT16, [1, "sequence", hidden]),
        helper.make_tensor_value_info("per_layer_inputs", TensorProto.FLOAT16, [1, "sequence", packed]),
    ]
    graph = helper.make_graph(nodes, "gemma4_multimodal_embedding", [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "sequence"]),
        helper.make_tensor_value_info("image_features", TensorProto.FLOAT16, ["image_tokens", hidden]),
    ], outputs, initializer=tensors)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 24)], ir_version=12)


def quantize_decoder(model, embedding):
    values = {tensor.name: tensor for tensor in model.graph.initializer}
    projections, replaced, nodes, quantized = [], {}, [], []
    for node in model.graph.node:
        if node.op_type == "Transpose" and node.input[0] in values:
            name = node.input[0]
            quantize = name == "lm_weight" or any(
                name.endswith(f".{component}.weight") for component in (
                    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
            if quantize:
                n, k = values[name].dims
                weight = tensor_definition(name + "_Q", [k, n], TensorProto.INT4)
                scale = tensor_definition(name + "_scale", [k // 32, n])
                quantized.extend((weight, scale))
                projections.append(name)
                replaced[node.output[0]] = name + "_DQ"
                nodes.append(helper.make_node(
                    "DequantizeLinear", [weight.name, scale.name], [name + "_DQ"],
                    name=name + "/DequantizeLinear", axis=0, block_size=32,
                ))
                continue
        for index, name in enumerate(node.input):
            if name in replaced:
                node.input[index] = replaced[name]
        nodes.append(node)
    if len(projections) != 259:
        raise ValueError("The decoder must have exactly 259 signed block-32 projections.")
    tensors = [tensor for tensor in model.graph.initializer if tensor.name not in projections] + quantized
    del model.graph.initializer[:]
    model.graph.initializer.extend(tensors)
    infos = [value for value in model.graph.value_info if value.name not in replaced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(infos)
    projection = next(node for node in nodes if node.input[-1:] == ["lm_weight_DQ"])
    index = nodes.index(projection)
    nodes.insert(index, helper.make_node(
        "Gather", [projection.input[0], "last_hidden_index"], ["last_hidden_token"],
        name="SelectLastHiddenTokenBeforeVocabularyProjection", axis=1,
    ))
    projection.input[0] = "last_hidden_token"
    model.graph.initializer.append(helper.make_tensor("last_hidden_index", TensorProto.INT64, [1], [-1]))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    inputs = [value for value in model.graph.input if value.name not in ("inputs_embeds", "per_layer_inputs")]
    del model.graph.input[:]
    model.graph.input.extend(inputs)
    model.graph.input.extend(embedding.graph.output)
    logits = next(value for value in model.graph.output if value.name == "logits")
    logits.type.tensor_type.shape.dim[1].ClearField("dim_param")
    logits.type.tensor_type.shape.dim[1].dim_value = 1
    model.graph.name = "gemma4_multimodal_decoder"
    model.ir_version = embedding.ir_version


class Storage:
    def __init__(self, location):
        self.location, self.length = location, 0

    def allocate(self, tensor):
        offset = (self.length + 4095) // 4096 * 4096
        elements = int(np.prod(tensor.dims, dtype=np.int64))
        bits = {TensorProto.FLOAT16: 16, TensorProto.FLOAT: 32, TensorProto.INT64: 64,
                TensorProto.INT4: 4}[tensor.data_type]
        length = (elements * bits + 7) // 8
        del tensor.external_data[:]
        for key, value in (("location", self.location), ("offset", str(offset)), ("length", str(length))):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, value
        tensor.data_location = TensorProto.EXTERNAL
        self.length = offset + length


def create_model(recipe, output, raw_config, initialize_inline):
    config = Gemma4Config.from_dict(raw_config)
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    if (config.text_config.num_hidden_layers != 42
            or config.text_config.num_kv_shared_layers != 18
            or config.text_config.hidden_size_per_layer_input != 256
            or config.text_config.vocab_size_per_layer_input != 262144
            or not config.text_config.tie_word_embeddings):
        raise ValueError("The source config does not describe the supported tied-head Gemma4 architecture.")
    embedding = construct_embedding(config)
    decoder = infer_annotations(export_component(config, "decoder", initialize_inline))
    quantize_decoder(decoder, embedding)
    vision = export_component(config, "vision", initialize_inline)
    rewrite_splits(vision)
    vision = infer_annotations(vision)
    graphs = {"embedding.onnx": embedding, "decoder.onnx": decoder, "vision.onnx": vision}
    text_storage, vision_storage = Storage("text.onnx.data"), Storage("vision.onnx.data")
    embedding_values = {tensor.name: tensor for tensor in embedding.graph.initializer}
    embedding_layout = [
        "emb/embedding.embed_tokens.weight", "emb/embedding.per_layer_projection_norm.weight",
        *[f"emb/embedding.embed_tokens_per_layer.weight__sharded_weight_{index}" for index in range(4)],
        "emb/embedding.per_layer_model_projection.weight_t",
    ]
    for name in embedding_layout:
        text_storage.allocate(embedding_values[name])
    for tensor in decoder.graph.initializer:
        if external(tensor) or tensor.name.endswith(("_Q", "_scale")):
            text_storage.allocate(tensor)
    for tensor in vision.graph.initializer:
        if external(tensor):
            vision_storage.allocate(tensor)
    plan = read(recipe / "model.json")
    storage = {item.location: item for item in (text_storage, vision_storage)}
    if any(storage[name].length != specification["bytes"] for name, specification in plan["weights"].items()):
        raise ValueError("Constructed external-data layout differs from the declared model layout.")
    model = output / "model"
    model.mkdir(parents=True, exist_ok=False)
    paths = {}
    for name, item in storage.items():
        paths[name] = model / name
        with paths[name].open("xb") as stream:
            stream.truncate(item.length)
    tensors = {}
    for graph in graphs.values():
        clean_graph(graph)
        for tensor in graph.graph.initializer:
            if tensor.name in tensors and tensors[tensor.name] != tensor:
                raise ValueError("Conflicting shared initializer: " + tensor.name)
            tensors[tensor.name] = tensor
    return graphs, tensors, paths

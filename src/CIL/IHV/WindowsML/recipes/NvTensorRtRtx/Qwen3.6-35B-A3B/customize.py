"""Lower the GenAI decoder's fused operations to standard ONNX."""

import re

import numpy as np
import onnx
from onnx import TensorProto, helper


def lower_fused(model, head_size=256, value_head_size=128):
    result = []
    for node in model.graph.node:
        if node.op_type not in ("GatedRMSNorm", "GatedAdd", "LinearAttentionGate", "MRotaryEmbedding"):
            if node.op_type == "SimplifiedLayerNormalization":
                node.op_type = "RMSNormalization"
                node.ClearField("domain")
            result.append(node)
            continue
        prefix = node.name + "__rtx_unfused"
        values = {item.name: helper.get_attribute_value(item) for item in node.attribute}
        emitted = []
        counter = 0

        def constant(name, dtype, dims, data):
            name = prefix + "/" + name
            model.graph.initializer.append(helper.make_tensor(name, dtype, dims, data))
            return name

        def emit(operation, inputs, output=None, **attrs):
            nonlocal counter
            counter += 1
            name = prefix + f"/{counter}_{operation}"
            output = output or name + "_out"
            emitted.append(helper.make_node(operation, inputs, [output], name=name, **attrs))
            return output

        if node.op_type == "GatedAdd":
            value = emit("Mul", [node.input[1], node.input[2]])
            emit("Add", [node.input[0], value], node.output[0])
        elif node.op_type == "LinearAttentionGate":
            value = emit("Cast", [node.input[0]], to=TensorProto.FLOAT)
            value = emit("Add", [value, node.input[1]])
            value = emit("Softplus", [value])
            value = emit("Mul", [value, node.input[2]])
            emit("Cast", [value], node.output[0], to=TensorProto.FLOAT16)
            value = emit("Cast", [node.input[3]], to=TensorProto.FLOAT)
            value = emit("Sigmoid", [value])
            emit("Cast", [value], node.output[1], to=TensorProto.FLOAT16)
        elif node.op_type == "GatedRMSNorm":
            shape = constant("group_shape", TensorProto.INT64, [2], [-1, value_head_size])
            axis = constant("last_axis", TensorProto.INT64, [1], [-1])
            epsilon = constant("epsilon", TensorProto.FLOAT, [], [values["epsilon"]])
            value = emit("Cast", [node.input[0]], to=TensorProto.FLOAT)
            gate = emit("Cast", [node.input[2]], to=TensorProto.FLOAT)
            grouped = emit("Reshape", [value, shape])
            variance = emit("Mul", [grouped, grouped])
            variance = emit("ReduceMean", [variance, axis], keepdims=1)
            variance = emit("Add", [variance, epsilon])
            variance = emit("Sqrt", [variance])
            normalized = emit("Div", [grouped, variance])
            weight = emit("Cast", [node.input[1]], to=TensorProto.FLOAT)
            normalized = emit("Mul", [normalized, weight])
            activated = emit("Sigmoid", [gate])
            activated = emit("Mul", [gate, activated])
            activated = emit("Reshape", [activated, shape])
            normalized = emit("Mul", [normalized, activated])
            original_shape = emit("Shape", [node.input[0]])
            normalized = emit("Reshape", [normalized, original_shape])
            emit("Cast", [normalized], node.output[0], to=TensorProto.FLOAT16)
        else:
            dimensions, heads = values["rotary_embedding_dim"], values["num_heads"]
            width = dimensions // 2
            if values.get("interleaved", 0) or values.get("mrope_layout") != 1:
                raise ValueError("Unsupported multi-axis rotary layout.")
            indices = np.arange(width)
            height = constant("height_mask", TensorProto.BOOL, [width], (indices % 3 == 1).tolist())
            horizontal = constant("width_mask", TensorProto.BOOL, [width], (indices % 3 == 2).tolist())
            axes = [constant(f"position_axis_{i}", TensorProto.INT64, [], [i]) for i in range(3)]
            head_axis = constant("head_axis", TensorProto.INT64, [1], [2])
            shape = constant("head_shape", TensorProto.INT64, [4], [0, 0, heads, -1])
            split = constant("split_sizes", TensorProto.INT64, [3], [width, width, head_size - dimensions])
            positions = [emit("Gather", [node.input[1], axis], axis=0) for axis in axes]
            gathered = [emit("Gather", [node.input[2], pos], axis=0) for pos in positions]
            cosine = emit("Where", [height, gathered[1], gathered[0]])
            cosine = emit("Where", [horizontal, gathered[2], cosine])
            cosine = emit("Cast", [cosine], to=TensorProto.FLOAT)
            cosine = emit("Unsqueeze", [cosine, head_axis])
            gathered = [emit("Gather", [node.input[3], pos], axis=0) for pos in positions]
            sine = emit("Where", [height, gathered[1], gathered[0]])
            sine = emit("Where", [horizontal, gathered[2], sine])
            sine = emit("Cast", [sine], to=TensorProto.FLOAT)
            sine = emit("Unsqueeze", [sine, head_axis])
            value = emit("Cast", [node.input[0]], to=TensorProto.FLOAT)
            value = emit("Reshape", [value, shape])
            pieces = [prefix + f"/split_{i}" for i in range(3)]
            emitted.append(helper.make_node("Split", [value, split], pieces, name=prefix + "/SplitHeads", axis=3))
            first = emit("Mul", [pieces[0], cosine])
            second = emit("Mul", [pieces[1], sine])
            first = emit("Sub", [first, second])
            second = emit("Mul", [pieces[1], cosine])
            third = emit("Mul", [pieces[0], sine])
            second = emit("Add", [second, third])
            value = emit("Concat", [first, second, pieces[2]], axis=3)
            original_shape = emit("Shape", [node.input[0]])
            value = emit("Reshape", [value, original_shape])
            emit("Cast", [value], node.output[0], to=TensorProto.FLOAT)
        result.extend(emitted)
    del model.graph.node[:]
    model.graph.node.extend(result)
    return model


def connect_experts(model):
    for node in model.graph.node:
        if node.op_type != "Add" or not node.name.endswith("/SkipLayerNorm/Add"):
            continue
        layer = re.search(r"/layers\.(\d+)/input_layernorm/", node.name)
        if layer and int(layer[1]) > 0:
            previous = int(layer[1]) - 1
        elif "/final_norm_layernorm/" in node.name:
            previous = 39
        else:
            continue
        node.input[1] = f"/model/layers.{previous}/moe/GatedAdd/output_0"
    return model


def separate_embeddings(model, hidden_size=2048):
    gather = next(node for node in model.graph.node if node.name == "/model/embed_tokens/Gather")
    embedded = gather.output[0]
    nodes = []
    for node in model.graph.node:
        if node is gather:
            continue
        for index, value in enumerate(node.input):
            if value == embedded:
                node.input[index] = "inputs_embeds"
        nodes.append(node)
    projection = next(node for node in nodes if node.name == "/lm_head/MatMul_matmul_Q4")
    model.graph.initializer.append(helper.make_tensor(
        "autoregressive_last_token_index", TensorProto.INT64, [1], [-1]))
    position = nodes.index(projection)
    nodes.insert(position, helper.make_node(
        "Gather", [projection.input[0], "autoregressive_last_token_index"],
        ["autoregressive_last_hidden_token"], axis=1, name="SelectLastTokenForAutoregressiveLogits"))
    projection.input[0] = "autoregressive_last_hidden_token"
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    inputs = [item for item in model.graph.input if item.name != "input_ids"]
    inputs.append(helper.make_tensor_value_info(
        "inputs_embeds", TensorProto.FLOAT16, ["batch_size", "sequence_length", hidden_size]))
    del model.graph.input[:]
    model.graph.input.extend(inputs)
    logits = next(output for output in model.graph.output if output.name == "logits")
    logits.type.tensor_type.shape.dim[1].ClearField("dim_param")
    logits.type.tensor_type.shape.dim[1].dim_value = 1
    return model


def embedding(model, config):
    from common import image_embedding

    weight = next(value for value in model.graph.initializer if value.name == "model.embed_tokens.weight")
    return image_embedding(
        weight, config["image_token_id"], "qwen36_multimodal_embedding", 10, 23,
        "restored_token_embedding", "text_embeddings")


def decoder(model):
    connect_experts(model)
    separate_embeddings(model)
    lower_fused(model)
    used = {value for node in model.graph.node for value in node.input}
    initializers = [value for value in model.graph.initializer if value.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    produced = {value for node in model.graph.node for value in node.output}
    outputs = {value.name for value in model.graph.output}
    values = [value for value in model.graph.value_info if value.name in produced and value.name not in outputs]
    del model.graph.value_info[:]
    model.graph.value_info.extend(values)
    model.graph.name = "qwen36_multimodal_decoder"
    for imported in model.opset_import:
        if imported.domain == "":
            imported.version = 23
    return model

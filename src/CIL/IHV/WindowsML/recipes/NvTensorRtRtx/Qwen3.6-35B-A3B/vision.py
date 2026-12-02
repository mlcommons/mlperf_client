"""Specialize the public vision encoder for eight independent images."""

import copy

import numpy as np
import onnx
from onnx import helper, numpy_helper


def prune(model):
    needed = {value.name for value in model.graph.output}
    retained = []
    for node in reversed(model.graph.node):
        if needed.intersection(node.output):
            retained.append(node)
            needed.update(node.input)
    retained.reverse()
    del model.graph.node[:]
    model.graph.node.extend(retained)
    initializers = [value for value in model.graph.initializer if value.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    produced = {name for node in retained for name in node.output}
    values = [value for value in model.graph.value_info if value.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(values)


def integer(name, values):
    array = np.asarray(values, dtype=np.int64)
    return helper.make_tensor(name, onnx.TensorProto.INT64, array.shape, array.reshape(-1).tolist())


def single_image(model, patches, rows, columns):
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray([[1, rows, columns]], dtype=np.int64), name="image_grid_thw"),
        integer("camera_attention_sequence_axis", [1]),
        integer("camera_frame_0_start", [0]),
        integer("camera_frame_0_end", [patches]),
    ])
    inputs = [value for value in model.graph.input if value.name != "image_grid_thw"]
    del model.graph.input[:]
    model.graph.input.extend(inputs)
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = patches
    model.graph.output[0].type.tensor_type.shape.dim[0].dim_value = patches // 4
    model.graph.value_info.append(copy.deepcopy(model.graph.output[0]))
    nodes = []
    count = 0
    for node in model.graph.node:
        if node.op_type != "Loop":
            nodes.append(node)
            continue
        body = next(attribute.g for attribute in node.attribute if attribute.name == "body")
        attention = next(value for value in body.node if value.op_type == "MultiHeadAttention")
        slices = {value.output[0]: value for value in body.node if value.op_type == "Slice"}
        prefix = "camera_" + node.name + "_frame_0"
        outputs = []
        for label, name in zip(("query", "key", "value"), attention.input):
            captured = slices[name].input[0]
            output = prefix + "_" + label
            nodes.append(helper.make_node(
                "Slice", [captured, "camera_frame_0_start", "camera_frame_0_end",
                          "camera_attention_sequence_axis"], [output], name=output))
            outputs.append(output)
        fused = copy.deepcopy(attention)
        fused.name = prefix + "_attention"
        del fused.input[:]
        fused.input.extend(outputs)
        del fused.output[:]
        fused.output.append(prefix + "_output")
        nodes.append(fused)
        nodes.append(helper.make_node(
            "Concat", [prefix + "_output"], list(node.output),
            name="camera_" + node.name + "_join", axis=1))
        count += 1
    if count != 27:
        raise ValueError("The public vision encoder does not contain 27 attention loops.")
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    prune(model)
    return model


def build(source, frames=8, width=1376, height=768):
    if frames != 8 or width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("The vision encoder requires eight images with complete merged patches.")
    rows, columns = height // 16, width // 16
    patches = rows * columns
    model = single_image(onnx.load(source, load_external_data=False), patches, rows, columns)
    shared = {value.name for value in model.graph.initializer}
    initializers = list(model.graph.initializer)
    initializers.append(integer("camera_pixel_axis", [0]))
    nodes, values, features = [], [], []
    for frame in range(frames):
        prefix = f"camera_frame_{frame}/"

        def renamed(name):
            return name if not name or name in shared else prefix + name

        start, end = prefix + "pixel_start", prefix + "pixel_end"
        initializers.extend([
            integer(start, [frame * patches]), integer(end, [(frame + 1) * patches]),
        ])
        nodes.append(helper.make_node(
            "Slice", ["pixel_values", start, end, "camera_pixel_axis"],
            [prefix + "pixel_values"], name=prefix + "select_image_pixels"))
        for node in model.graph.node:
            cloned = copy.deepcopy(node)
            cloned.name = prefix + node.name
            for index, name in enumerate(cloned.input):
                cloned.input[index] = renamed(name)
            for index, name in enumerate(cloned.output):
                cloned.output[index] = renamed(name)
            nodes.append(cloned)
        for value in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
            cloned = copy.deepcopy(value)
            cloned.name = renamed(value.name)
            values.append(cloned)
        features.append(prefix + "image_features")
    nodes.append(helper.make_node(
        "Concat", features, ["image_features"], name="camera_join_independent_image_features", axis=0))
    pixels, features = copy.deepcopy(model.graph.input[0]), copy.deepcopy(model.graph.output[0])
    pixels.type.tensor_type.shape.dim[0].dim_value = frames * patches
    features.type.tensor_type.shape.dim[0].dim_value = frames * patches // 4
    graph = helper.make_graph(
        nodes, "qwen36_eight_independent_camera_frames", [pixels], [features],
        initializer=initializers, value_info=values)
    return helper.make_model(
        graph, ir_version=10, opset_imports=[
            helper.make_opsetid("", 20), helper.make_opsetid("com.microsoft", 1)])

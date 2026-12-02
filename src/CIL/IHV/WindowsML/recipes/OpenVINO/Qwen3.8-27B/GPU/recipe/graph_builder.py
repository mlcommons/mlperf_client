"""Adapt pinned OpenVINO Qwen IR into three connected native GenAI roles."""

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import mmap
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import onnx
from onnx import helper
import openvino as ov
from openvino import opset13 as ops


HEIGHT, WIDTH = 768, 1376
PATCHES = (HEIGHT // 16) * (WIDTH // 16)
TOKENS = PATCHES // 4


def vision_positions(h: int, w: int, config: dict) -> tuple:
    """Build bilinear position-table indices, weights, permutation, and axial RoPE."""
    merge = config["spatial_merge_size"]
    side = math.isqrt(config["num_position_embeddings"])
    if side * side != config["num_position_embeddings"]:
        raise ValueError("Vision positional embedding table must have a square grid")
    y = np.linspace(0, side - 1, h, dtype=np.float32)
    x = np.linspace(0, side - 1, w, dtype=np.float32)
    y0, x0 = y.astype(np.int64), x.astype(np.int64)
    y1, x1 = np.minimum(y0 + 1, side - 1), np.minimum(x0 + 1, side - 1)
    dy, dx = y - y0, x - x0
    indices = np.stack(
        [(yy[:, None] * side + xx[None, :]).ravel()
         for yy, xx in ((y0, x0), (y0, x1), (y1, x0), (y1, x1))]
    )
    weights = np.stack(
        [np.outer(yy, xx).ravel()
         for yy, xx in ((1 - dy, 1 - dx), (1 - dy, dx), (dy, 1 - dx), (dy, dx))]
    ).astype(np.float32)
    permutation = np.arange(h * w).reshape(
        h // merge, merge, w // merge, merge
    ).transpose(0, 2, 1, 3).ravel()
    yy, xx = np.indices((h, w))
    spatial_dim = config["hidden_size"] // config["num_heads"] // 2
    inverse = np.float32(1) / np.power(
        np.float32(10000),
        np.arange(0, spatial_dim, 2, dtype=np.float32) / np.float32(spatial_dim),
    )
    rotary = np.concatenate(
        (yy.ravel()[permutation, None] * inverse, xx.ravel()[permutation, None] * inverse),
        axis=1,
    ).astype(np.float32)
    return indices, weights, permutation, rotary


def replace(parameter, value) -> None:
    output = value if isinstance(value, ov.Output) else value.output(0)
    for target in list(parameter.output(0).get_target_inputs()):
        target.replace_source_output(output)


def result_value(model: ov.Model) -> ov.Output:
    return model.get_results()[0].input_value(0)


def parameter(model: ov.Model, name: str):
    return next(node for node in model.get_parameters() if name in node.output(0).get_names())


def large_constants(xml: Path) -> Counter:
    """Fingerprint raw constants >=4096 bytes, including packed INT4."""
    constants = Counter()
    with xml.with_suffix(".bin").open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for layer in ET.parse(xml).findall(".//layer"):
                if layer.get("type") != "Const":
                    continue
                attrs = layer.find("data").attrib
                size, offset = int(attrs.get("size", 0)), int(attrs.get("offset", 0))
                if size < 4096:
                    continue
                digest = hashlib.sha256(memoryview(data)[offset:offset + size]).hexdigest()
                constants[(attrs["element_type"], attrs["shape"], size, digest)] += 1
    return constants


def write_role(model: ov.Model, output: Path, role: str, expected: Counter) -> None:
    model.validate_nodes_and_infer_types()
    xml = output / f"{role}.xml"
    # save_model's default FP16 compression would change source constants.
    ov.serialize(model, xml, xml.with_suffix(".bin"))
    actual = large_constants(xml)
    missing = expected - actual
    if missing:
        raise ValueError(f"Source weight bits changed or disappeared in {role}: {len(missing)}")
    io = []
    for direction, ports in (("input", model.inputs), ("output", model.outputs)):
        values = []
        for index, port in enumerate(ports):
            shape = [
                dim.get_length() if dim.is_static else f"{direction}_{index}_{axis}"
                for axis, dim in enumerate(port.partial_shape)
            ]
            values.append(helper.make_tensor_value_info(
                port.get_any_name(),
                helper.np_dtype_to_tensor_dtype(port.element_type.to_dtype()),
                shape,
            ))
        io.append(values)
    node = helper.make_node(
        "EPContext", [value.name for value in io[0]], [value.name for value in io[1]],
        domain="com.microsoft", name=role, embed_mode=0, ep_cache_context=xml.name,
        ep_sdk_version="2026.4", main_context=1, max_size=0,
        source="OpenVINOExecutionProvider", DeviceClass="GPU",
    )
    wrapped = helper.make_model(
        helper.make_graph([node], role, *io),
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    wrapped.ir_version = 10
    onnx.checker.check_model(wrapped)
    onnx.save(wrapped, output / f"{role}.onnx")
    report = {
        "role": role,
        "preserved_source_constants_ge_4096_bytes": sum(expected.values()),
        "missing_source_constants": 0,
        "inputs": {p.get_any_name(): str(p.partial_shape) for p in model.inputs},
        "outputs": {p.get_any_name(): str(p.partial_shape) for p in model.outputs},
    }
    (output / f"{role}.build.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report), flush=True)


def build_embedding(core: ov.Core, source: Path, output: Path, config: dict) -> None:
    xml = source / "openvino_text_embeddings_model.xml"
    expected = large_constants(xml)
    original = core.read_model(xml)
    old_ids = parameter(original, "input")
    ids = ops.parameter([1, -1], ov.Type.i64, name="input_ids")
    ids.output(0).set_names({"input_ids"})
    hidden = config["text_config"]["hidden_size"]
    features = ops.parameter([-1, hidden], ov.Type.f32, name="image_features")
    features.output(0).set_names({"image_features"})
    mask = ops.equal(ids, ops.constant(np.int64(config["image_token_id"])))
    replace(old_ids, ops.select(mask, ops.constant(np.int64(0)), ids))
    indices = ops.cum_sum(ops.convert(mask, ov.Type.i64), ops.constant(np.int64(1)))
    table = ops.concat([ops.constant(np.zeros((1, hidden), np.float32)), features], 0)
    aligned = ops.gather(table, indices, ops.constant(np.int64(0)))
    result = ops.select(
        ops.unsqueeze(mask, ops.constant(np.array([2], np.int64))),
        aligned, result_value(original),
    )
    result.output(0).set_names({"inputs_embeds"})
    write_role(ov.Model([result], [ids, features]), output, "embedding", expected)


def build_decoder(core: ov.Core, source: Path, output: Path) -> None:
    xml = source / "openvino_language_model.xml"
    expected = large_constants(xml)
    model = core.read_model(xml)
    old_positions = parameter(model, "position_ids")
    positions = ops.parameter([3, 1, -1], ov.Type.i64, name="position_ids")
    positions.output(0).set_names({"position_ids"})
    mask = parameter(model, "attention_mask")
    embeddings = parameter(model, "inputs_embeds")
    mask.set_partial_shape(ov.PartialShape([1, -1]))
    embeddings.set_partial_shape(
        ov.PartialShape([1, -1, embeddings.output(0).get_partial_shape()[2]])
    )
    total = ops.gather(
        ops.reduce_sum(mask, ops.constant(np.array([1], np.int64)), False),
        ops.constant(np.int64(0)), ops.constant(np.int64(0)),
    )
    length = ops.gather(
        ops.shape_of(embeddings, "i64"),
        ops.constant(np.int64(1)), ops.constant(np.int64(0)),
    )
    physical = ops.range(ops.subtract(total, length), total, ops.constant(np.int64(1)), "i64")
    physical = ops.reshape(physical, ops.constant(np.array([1, 1, -1], np.int64)), False)
    replace(old_positions, ops.concat([physical, positions], 0))
    model.remove_parameter(old_positions)
    model.add_parameters([positions])
    beam = parameter(model, "beam_idx")
    replace(beam, ops.constant(np.zeros(1, np.int32)))
    model.remove_parameter(beam)
    write_role(model, output, "decoder", expected)


def build_vision(core: ov.Core, source: Path, output: Path, config: dict) -> None:
    xmls = [source / f"openvino_{name}.xml" for name in (
        "vision_embeddings_model", "vision_embeddings_pos_model",
        "vision_embeddings_merger_model",
    )]
    expected = sum((large_constants(path) for path in xmls), Counter())
    patch, positional, merger = [core.read_model(path) for path in xmls]
    sliced = ops.parameter([1, PATCHES, 1536], ov.Type.f32, name="image")
    flat = ops.reshape(sliced, ops.constant(np.array([PATCHES, 1536], np.int64)), False)
    replace(parameter(patch, "hidden_states"), flat)
    indices, weights, permutation, rotary = vision_positions(
        HEIGHT // 16, WIDTH // 16, config["vision_config"]
    )
    replace(parameter(positional, "input"), ops.constant(indices))
    learned = ops.reduce_sum(
        ops.multiply(result_value(positional), ops.constant(weights[..., None])),
        ops.constant(np.array([0], np.int64)), False,
    )
    learned = ops.gather(learned, ops.constant(permutation), ops.constant(np.int64(0)))
    replace(parameter(merger, "hidden_states"), ops.add(result_value(patch), learned))
    replace(parameter(merger, "rotary_pos_emb"), ops.constant(rotary))
    replace(parameter(merger, "attention_mask"), ops.broadcast(
        ops.constant(np.float32(0)), ops.constant(np.array([1, PATCHES, PATCHES], np.int64))
    ))
    hidden = config["text_config"]["hidden_size"]
    image_features = ops.reshape(
        result_value(merger), ops.constant(np.array([1, TOKENS, hidden], np.int64)), False
    )
    body = ov.Model([image_features], [sliced])
    pixels = ops.parameter(
        ov.PartialShape([ov.Dimension(PATCHES, PATCHES * 8), 1536]),
        ov.Type.f32, name="pixel_values",
    )
    pixels.output(0).set_names({"pixel_values"})
    batches = ops.reshape(pixels, ops.constant(np.array([-1, PATCHES, 1536], np.int64)), False)
    loop = ops.tensor_iterator()
    loop.set_body(body)
    loop.set_sliced_input(sliced, batches.output(0), 0, 1, 1, -1, 0)
    merged = loop.get_concatenated_slices(image_features.output(0), 0, 1, 1, -1, 0)
    result = ops.reshape(merged, ops.constant(np.array([-1, hidden], np.int64)), False)
    result.output(0).set_names({"image_features"})
    write_role(ov.Model([result], [pixels]), output, "vision", expected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--role", choices=("embedding", "decoder", "vision"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.source / "config.json").read_text(encoding="utf-8"))
    core = ov.Core()
    if args.role == "embedding":
        build_embedding(core, args.source, args.output, config)
    elif args.role == "decoder":
        build_decoder(core, args.source, args.output)
    else:
        build_vision(core, args.source, args.output, config)
    gc.collect()


if __name__ == "__main__":
    main()

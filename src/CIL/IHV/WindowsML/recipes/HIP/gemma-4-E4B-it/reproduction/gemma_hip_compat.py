import collections
import copy
import hashlib
import json
import pathlib
import re
import sys

import onnx
import onnx_ir as ir
from onnx_ir.passes.common import RemoveUnusedNodesPass
from onnxscript import rewriter
from onnxscript.rewriter._rewrite_rule import RewriteRuleSet

from mobius.rewrite_rules._group_query_attention import AttentionToGQA

source, target = map(pathlib.Path, sys.argv[1:3])
original = onnx.load(source, load_external_data=False)
model = copy.deepcopy(original)
producers = {name: node for node in model.graph.node for name in node.output}
graph_inputs = {value.name for value in model.graph.input}
original_inputs = {value.name: value for value in model.graph.input}
existing_names = {name for node in model.graph.node for name in (*node.input, *node.output)}
borrowed_count = 0


def owner_for(value, output_index):
    reshape = producers[value]
    if reshape.op_type != "Reshape":
        raise ValueError(f"Expected shared-KV Reshape for {value}")
    transpose = producers[reshape.input[0]]
    if transpose.op_type != "Transpose":
        raise ValueError(f"Expected shared-KV Transpose for {value}")
    attributes = {attr.name: onnx.helper.get_attribute_value(attr) for attr in transpose.attribute}
    if attributes.get("perm") != [0, 2, 1, 3]:
        raise ValueError(f"Unexpected shared-KV layout for {value}")
    owner = producers[transpose.input[0]]
    if (owner.op_type != "Attention" or len(owner.input) != 6
            or owner.output[output_index] != transpose.input[0]
            or owner.input[4] not in graph_inputs or owner.input[5] not in graph_inputs):
        raise ValueError(f"Could not prove shared-KV ownership for {value}")
    return owner


for node in model.graph.node:
    if node.op_type != "Attention" or node.domain:
        continue
    if len(node.input) == 6:
        continue
    if len(node.input) != 4 or len(node.output) != 1:
        raise ValueError(f"Unexpected Attention signature: {node.name}")
    owner = owner_for(node.input[1], 1)
    value_owner = owner_for(node.input[2], 2)
    if owner.name != value_owner.name:
        raise ValueError(f"K/V owners differ for {node.name}")
    layer_match = re.search(r"/layers\.(\d+)/", node.name)
    if layer_match is None:
        raise ValueError(f"Missing layer identity: {node.name}")
    layer = int(layer_match.group(1))
    cache_names = []
    present_names = []
    # Keep identical K/V projections but materialize a separate cache per layer.
    # Keep cache inputs single-writer for the target HIP compiler.
    for kind, source_cache in (("key", owner.input[4]), ("value", owner.input[5])):
        cache_name = f"past_key_values.{layer}.{kind}"
        present_name = f"present.{layer}.{kind}"
        if cache_name in existing_names or present_name in existing_names:
            raise ValueError(f"Generated cache name collision for layer {layer}")
        cache = copy.deepcopy(original_inputs[source_cache])
        cache.name = cache_name
        model.graph.input.append(cache)
        present = copy.deepcopy(cache)
        present.name = present_name
        model.graph.output.append(present)
        cache_names.append(cache_name)
        present_names.append(present_name)
        existing_names.update((cache_name, present_name))
    node.input[:] = [node.input[0], owner.input[1], owner.input[2], node.input[3], *cache_names]
    for attr in node.attribute:
        if attr.name == "is_causal":
            attr.i = 1
    node.output.extend(present_names)
    borrowed_count += 1
if borrowed_count != 18:
    raise ValueError(f"Expected 18 shared-KV layers, found {borrowed_count}")

ir_model = ir.serde.deserialize_model(model)
rewriter.rewrite(ir_model, pattern_rewrite_rules=RewriteRuleSet([AttentionToGQA.rule()]))
RemoveUnusedNodesPass()(ir_model)
converted = ir.serde.serialize_model(ir_model)
input_types = {value.name: value.type for value in converted.graph.input}
for output in converted.graph.output:
    if output.name.startswith("present."):
        cache_name = output.name.replace("present.", "past_key_values.", 1)
        output.type.CopyFrom(input_types[cache_name])
attention = [node for node in converted.graph.node if node.op_type == "Attention"]
gqa = [node for node in converted.graph.node if node.op_type == "GroupQueryAttention"]
if attention or len(gqa) != 42:
    raise ValueError(f"Incomplete conversion: Attention={len(attention)}, GQA={len(gqa)}")
new_producers = {name: node for node in converted.graph.node for name in node.output}
sequence_values = set()
for name in {node.input[5] for node in gqa}:
    cast = new_producers[name]
    subtract = new_producers[cast.input[0]]
    reduction = new_producers[subtract.input[0]]
    if (cast.op_type, subtract.op_type, reduction.op_type) != ("Cast", "Sub", "ReduceSum") or reduction.input[0] != "attention_mask":
        raise ValueError("Unexpected GQA sequence-length construction")
    if any(attr.name == "keepdims" for attr in reduction.attribute):
        raise ValueError("Unexpected existing keepdims override")
    reduction.attribute.append(onnx.helper.make_attribute("keepdims", 0))
    sequence_values.update((*cast.output, *subtract.output, *reduction.output))
value_info = [value for value in converted.graph.value_info if value.name not in sequence_values]
del converted.graph.value_info[:]
converted.graph.value_info.extend(value_info)
inferred = onnx.shape_inference.infer_shapes(converted)
inferred_types = {value.name: value.type.tensor_type for value in inferred.graph.value_info}
for name in {node.input[5] for node in gqa}:
    if inferred_types[name].elem_type != onnx.TensorProto.INT32 or len(inferred_types[name].shape.dim) != 1:
        raise ValueError(f"GQA seqlens must be an INT32 vector: {name}")


def tensor_descriptor(tensor):
    return (tensor.data_type, tuple(tensor.dims), dict((entry.key, entry.value) for entry in tensor.external_data), tensor.raw_data)


after = {tensor.name: tensor for tensor in converted.graph.initializer}
for tensor in original.graph.initializer:
    if tensor.external_data and (tensor.name not in after or tensor_descriptor(tensor) != tensor_descriptor(after[tensor.name])):
        raise ValueError(f"External learned-weight descriptor changed: {tensor.name}")


def quantized_signature(graph):
    return {
        node.name: (tuple(node.input), tuple(node.output),
                    tuple(sorted((attr.name, onnx.helper.get_attribute_value(attr)) for attr in node.attribute)))
        for node in graph.node if node.op_type == "MatMulNBits"
    }


if quantized_signature(original.graph) != quantized_signature(converted.graph):
    raise ValueError("Quantized MatMul operators changed")
projections = [
    node for node in converted.graph.node
    if node.op_type == "MatMulNBits"
    and {attr.name: attr.i for attr in node.attribute}.get("N") == 262144
]
if len(projections) != 1:
    raise ValueError("Expected one Gemma vocabulary projection")
projection = projections[0]
index_name = "__gemma_hip_last_token_index"
hidden_name = "__gemma_hip_last_hidden_tile"
starts_name = "__gemma_hip_vocab_starts"
ends_name = "__gemma_hip_vocab_ends"
axes_name = "__gemma_hip_vocab_axes"
tile_logits = "__gemma_hip_tile_logits"
if any(name in existing_names for name in (index_name, hidden_name, starts_name, ends_name, axes_name, tile_logits)):
    raise ValueError("Last-token projection name collision")
converted.graph.initializer.extend([
    onnx.helper.make_tensor(index_name, onnx.TensorProto.INT64, [1], [-1]),
    onnx.helper.make_tensor(starts_name, onnx.TensorProto.INT64, [1], [-32]),
    onnx.helper.make_tensor(ends_name, onnx.TensorProto.INT64, [1], [2**63 - 1]),
    onnx.helper.make_tensor(axes_name, onnx.TensorProto.INT64, [1], [1]),
])
position = list(converted.graph.node).index(projection)
converted.graph.node.insert(position, onnx.helper.make_node(
    "Slice", [projection.input[0], starts_name, ends_name, axes_name], [hidden_name],
    name="GemmaBoundedVocabularyProjection",
))
projection.input[0] = hidden_name
logit_values = set(projection.output)
for node in converted.graph.node[position + 2:]:
    if any(name in logit_values for name in node.input):
        if node.op_type not in {"Cast", "Div", "Mul", "Tanh", "Identity", "Add"}:
            raise ValueError(f"Unexpected operation after vocabulary projection: {node.op_type}")
        logit_values.update(node.output)
if "logits" not in logit_values:
    raise ValueError("Vocabulary branch does not reach logits")
for node in converted.graph.node:
    for index, name in enumerate(node.input):
        if name == "logits":
            node.input[index] = tile_logits
    for index, name in enumerate(node.output):
        if name == "logits":
            node.output[index] = tile_logits
for value in converted.graph.value_info:
    if value.name in logit_values:
        if value.name == "logits":
            value.name = tile_logits
        dims = value.type.tensor_type.shape.dim
        if len(dims) != 3:
            raise ValueError(f"Unexpected vocabulary output rank: {value.name}")
        dims[1].ClearField("dim_value")
        dims[1].dim_param = "vocabulary_tile_length"
logits_output = next(value for value in converted.graph.output if value.name == "logits")
logits_output.type.tensor_type.shape.dim[1].ClearField("dim_param")
logits_output.type.tensor_type.shape.dim[1].dim_value = 1
converted.graph.node.append(onnx.helper.make_node(
    "Gather", [tile_logits, index_name], ["logits"], axis=1, name="GemmaSelectFinalLogitRow",
))
windows = collections.Counter()
for node in gqa:
    attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
    windows[str(attrs.get("local_window_size", "global"))] += 1
converted.metadata_props.add(
    key="mlcommons.modification_notice",
    value="Derived from AMD's Gemma-4-E4B-it INT4 export. Attention converted to GQA with independent per-layer KV state; learned weight bytes unchanged.",
)
onnx.save(converted, target)
receipt = {
    "attention_nodes_converted": 42,
    "original_cache_owner_layers": 24,
    "materialized_cache_layers": 42,
    "shared_kv_layers": borrowed_count,
    "shared_kv_strategy": "Reuse owner current K/V projections with independent per-layer caches; no empty K/V inputs or multiple cache writers",
    "window_counts": windows,
    "quantized_matmuls_preserved": len(quantized_signature(original.graph)),
    "source_graph_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "derived_graph_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    "weights_changed": False,
    "last_token_only_logits": True,
    "vocabulary_projection_max_rows": 32,
    "runtime_changed": False,
    "mobius_commit": "d69efe03a9f4c1ada744bc31dd01077a710b3c39",
}
target.with_suffix(".attention-transformation.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
print(json.dumps(receipt, indent=2))

"""Export ordinary ONNX components for the upstream Diffusers FLUX.2 pipeline.

INT8 means symmetric, per-channel W8 weight-only DequantizeLinear, not W8A8.
fp8/nvfp4 transformers come from BFL's prequantized checkpoints and also
quantize linear inputs, so they only make sense on GPUs with those tensor cores.
Activations run in FP16 by default (like OpenVINO GPU); public tensors stay FP32.
The text encoder emits one `prompt_embeds` tensor (layers 9, 18, 27 joined along the
feature axis, like DIN-Deploy's export); --split-text-layers keeps the three outputs."""
from __future__ import annotations

import argparse
import ast
import gc
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import onnx
from onnx import TensorProto, external_data_helper, helper, numpy_helper
import torch

SCRIPTS = Path(__file__).resolve().parents[3] / "src/CIL/IHV/Diffusers/src/scripts"
sys.path.insert(0, str(SCRIPTS))
from opts.tensorrt_rtx import (  # noqa: E402
    _Flux2TextEncoderExportModule,
    _Flux2VaeDecodeExportModule,
    build_flux2_dummy_inputs,
    build_textencoder_dummy_inputs,
    build_vae_dummy_inputs,
)

DEFAULT_SOURCE = "black-forest-labs/FLUX.2-klein-4B"
DEFAULT_REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
OUT_LAYERS = (9, 18, 27)
TEXT_ENCODER_JOINED = "prompt_embeds"  # the three layers joined along the feature axis# BFL's prequantized transformers (the ones NVIDIA's Diffusers path loads).
CHECKPOINTS = {
    "fp8": ("black-forest-labs/FLUX.2-klein-4b-fp8", "flux-2-klein-4b-fp8.safetensors",
            "5b4408e59397a4a37ccb46afe426d8ed86379441"),
    "nvfp4": ("black-forest-labs/FLUX.2-klein-4b-nvfp4", "flux-2-klein-4b-nvfp4.safetensors",
              "1db2b2f776c24b76f1122e5f69ab1949fc620068"),
}
FP4_VALUES = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])

def native_metadata(bundle):
    """Small host-side constants read by the C++ pipeline."""
    from safetensors.numpy import load_file
    from transformers import AutoTokenizer

    bundle = Path(bundle)
    transformer = json.loads((bundle / "transformer" / "config.json").read_text(encoding="utf-8"))
    vae = json.loads((bundle / "vae_decoder" / "config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(bundle / "tokenizer"), local_files_only=True)
    stats = load_file(str(bundle / "vae_decoder" / "batch_norm.safetensors"))
    if tokenizer.pad_token_id is None or tokenizer.padding_side not in ("left", "right"):
        raise ValueError("Native inference requires a pad token and a valid padding side")
    return {
        "latent_channels": transformer["in_channels"],
        "prompt_embed_dim": transformer["joint_attention_dim"],
        "vae_scale_factor": 2 ** (len(vae["block_out_channels"]) - 1),
        "pad_token_id": tokenizer.pad_token_id,
        "padding_side": tokenizer.padding_side,
        "vae_batch_norm": {
            "running_mean": stats["running_mean"].tolist(),
            "running_var": stats["running_var"].tolist(),
            "epsilon": vae.get("batch_norm_eps", 1e-5),
        },
    }


def normalize_bool_gather(model):
    """Intel GPU lacks Boolean GatherND; float 0/1 indexing is exactly equivalent."""
    types = {v.name: v.type.tensor_type.elem_type
             for v in [*model.graph.input, *model.graph.value_info, *model.graph.output]}
    types.update({t.name: t.data_type for t in model.graph.initializer})
    nodes = []
    for index, node in enumerate(model.graph.node):
        if node.op_type == "GatherND" and types.get(node.input[0]) == TensorProto.BOOL:
            original_output = node.output[0]
            prefix = f"{node.name}__bool_{index}"
            nodes.append(helper.make_node(
                "Cast", [node.input[0]], [prefix + "_input"], to=TensorProto.FLOAT,
            ))
            node.input[0], node.output[0] = prefix + "_input", prefix + "_output"
            nodes.extend([node, helper.make_node(
                "Cast", [node.output[0]], [original_output], to=TensorProto.BOOL,
            )])
        else:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def join_outputs(model, names, joined, axis=-1):
    """Join graph outputs along `axis` into one output so the runtime needs no host-side concat."""
    graph = model.graph
    outputs = {value.name: value for value in graph.output}
    parts = [outputs[name] for name in names]
    elem_type = parts[0].type.tensor_type.elem_type
    shapes = [[dim.dim_value if dim.HasField("dim_value") else dim.dim_param
               for dim in part.type.tensor_type.shape.dim] for part in parts]
    rank = len(shapes[0])
    axis %= rank
    if any(len(shape) != rank or shape[:axis] != shapes[0][:axis] or shape[axis + 1:] != shapes[0][axis + 1:]
           for shape in shapes) or any(not isinstance(shape[axis], int) for shape in shapes):
        raise ValueError(f"Cannot join outputs {names}: incompatible shapes {shapes}")
    shape = list(shapes[0])
    shape[axis] = sum(shape_[axis] for shape_ in shapes)
    graph.node.append(helper.make_node("Concat", list(names), [joined], axis=axis, name=joined + "__join"))
    graph.value_info.extend(parts)
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info(joined, elem_type, shape))


def float32_interface(model):
    """Put FP32 casts around a half-precision graph so callers keep FP32 tensors."""
    graph = model.graph
    renames = {}
    head, tail = [], []
    for value in graph.input:
        if value.type.tensor_type.elem_type == TensorProto.FLOAT16:
            renames[value.name] = value.name + "__fp16"
            head.append(helper.make_node("Cast", [value.name], [renames[value.name]],
                                         to=TensorProto.FLOAT16))
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    for value in graph.output:
        if value.type.tensor_type.elem_type == TensorProto.FLOAT16:
            renames[value.name] = value.name + "__fp16"
            tail.append(helper.make_node("Cast", [renames[value.name]], [value.name],
                                         to=TensorProto.FLOAT))
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    for node in graph.node:
        node.input[:] = [renames.get(name, name) for name in node.input]
        node.output[:] = [renames.get(name, name) for name in node.output]
    for value in graph.value_info:
        value.name = renames.get(value.name, value.name)
    nodes = head + list(graph.node) + tail
    del graph.node[:]
    graph.node.extend(nodes)


def name_dynamic_axes(model, dynamic_shapes):
    """torch.export renames Dims to s0, s1, ...; restore the names the runtime pins."""
    inputs = {value.name: value for value in model.graph.input}
    names = {}
    for input_name, axes in dynamic_shapes.items():
        for axis, dim in (axes or {}).items():
            symbol = inputs[input_name].type.tensor_type.shape.dim[axis].dim_param
            if symbol:
                names[symbol] = dim.__name__
    for value in [*model.graph.input, *model.graph.output, *model.graph.value_info]:
        for dim in value.type.tensor_type.shape.dim:
            if dim.dim_param in names:
                dim.dim_param = names[dim.dim_param]


def export_component(module, inputs, destination, output_names, dynamic_shapes=None, join=None):
    """Use PyTorch's supported large-model exporter, never inline >2 GB weights."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    module.eval()
    with torch.inference_mode():
        program = torch.onnx.export(
            module, (), kwargs=inputs,
            input_names=[key for key, value in inputs.items() if isinstance(value, torch.Tensor)],
            output_names=output_names, opset_version=18, dynamo=True,
            external_data=True, verbose=False, dynamic_shapes=dynamic_shapes,
        )
    # ONNX Script's SlicesSplit rewrite can place a Split after its first use.
    # Use its public IR sort, rather than changing any model operation.
    program.model.graph.sort()
    program.save(str(destination), external_data=True)
    # Diffusers constructs rotary frequencies in float64 on CPU. ORT has no
    # double-precision Cos/Sin kernel. Lower that dtype, not the positional math.
    model = onnx.load(str(destination), load_external_data=False)
    used = {name for node in model.graph.node for name in node.input}
    for value in list(model.graph.input):
        if value.name == "guidance" and value.name not in used:
            model.graph.input.remove(value)
    for value in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        if value.type.tensor_type.elem_type == TensorProto.DOUBLE:
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    tensors = list(model.graph.initializer)
    for node in model.graph.node:
        for attribute in node.attribute:
            if node.op_type == "Cast" and attribute.name == "to" and attribute.i == TensorProto.DOUBLE:
                attribute.i = TensorProto.FLOAT
            if attribute.type == onnx.AttributeProto.TENSOR:
                tensors.append(attribute.t)
    for tensor in tensors:
        if tensor.data_type == TensorProto.DOUBLE:
            array = numpy_helper.to_array(tensor, base_dir=str(destination.parent))
            tensor.CopyFrom(numpy_helper.from_array(array.astype(np.float32), tensor.name))
    normalize_bool_gather(model)
    if join:
        join_outputs(model, output_names, join)
    float32_interface(model)
    if dynamic_shapes:
        name_dynamic_axes(model, dynamic_shapes)
    onnx.save(model, str(destination))
    onnx.checker.check_model(str(destination))


def load_checkpoint(precision):
    """BFL's prequantized transformer, renamed to Diffusers module names."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from opts.nvidia_quantize import (
        convert_flux2_fp8_state_dict, convert_flux2_nvfp4_state_dict,
    )

    repo, filename, revision = CHECKPOINTS[precision]
    path = hf_hub_download(repo, filename, revision=revision)
    convert = (convert_flux2_fp8_state_dict if precision == "fp8"
               else convert_flux2_nvfp4_state_dict)
    return convert(load_file(path))


def linear_module(node):
    """Module path of the nn.Linear an exported MatMul/Gemm came from."""
    for prop in node.metadata_props:
        if prop.key == "pkg.torch.onnx.name_scopes":
            scopes = ast.literal_eval(prop.value)
            return scopes[-2] if len(scopes) > 1 else None
    return None


def raw_tensor(name, data_type, array):
    """TensorProto from raw bytes, for types numpy has no dtype for."""
    tensor = TensorProto(name=name, data_type=data_type, dims=array.shape)
    tensor.raw_data = np.ascontiguousarray(array).tobytes()
    return tensor


def checkpoint_weights(model, checkpoint, precision):
    """Swap the reference weight for the checkpoint's quantized one.

    Returns a callback for the streaming loop plus the activation scales of
    every quantized linear, keyed by the consuming node's name.
    """
    nodes = {}
    for node in model.graph.node:
        module = linear_module(node) if node.op_type in ("MatMul", "Gemm") else None
        if module and f"{module}.weight_scale" in checkpoint:
            transposed = node.op_type == "MatMul" or not any(
                a.name == "transB" and a.i for a in node.attribute)
            nodes.setdefault(node.input[1], []).append((node, module, transposed))
    if len(nodes) != sum(1 for k in checkpoint if k.endswith(".weight_scale")):
        raise ValueError("Checkpoint linears do not match the exported graph")
    input_scales = {}

    def rewrite(tensor, load):
        uses = nodes.get(tensor.name)
        if not uses or len(uses) != 1:
            return None
        node, module, transposed = uses[0]
        reference = load()
        weight = checkpoint[f"{module}.weight"]
        weight_scale = checkpoint[f"{module}.weight_scale"].float()
        input_scales[node.name] = float(checkpoint[f"{module}.input_scale"])
        name, dtype = tensor.name, reference.dtype
        if precision == "fp8":
            # Per-tensor E4M3 weights, exactly as BFL ships them.
            dequantized = weight.float() * weight_scale
            packed = weight.view(torch.uint8).numpy()
            if transposed:
                packed, dequantized = packed.T, dequantized.T
            initializers = [
                raw_tensor(name + "__fp8", TensorProto.FLOAT8E4M3FN, packed),
                numpy_helper.from_array(np.array(weight_scale.item(), dtype), name + "__scale"),
                raw_tensor(name + "__zero", TensorProto.FLOAT8E4M3FN, np.zeros((), np.uint8)),
            ]
            nodes_out = [helper.make_node(
                "DequantizeLinear", [name + "__fp8", name + "__scale", name + "__zero"],
                [name], name=name + "__dequantize",
            )]
        else:
            # NVFP4: E2M1 pairs (BFL packs high nibble first), one E4M3 scale
            # per 16 inputs, and a per-tensor FP32 scale over those scales.
            from opts.nvidia_quantize import from_128x4_tiled_scale
            low_first = ((weight & 0x0F) << 4) | (weight >> 4)
            block_scale = from_128x4_tiled_scale(checkpoint[f"{module}.weight_scale"])
            global_scale = checkpoint[f"{module}.weight_scale_2"].float()
            out_features, in_features = weight.shape[0], weight.shape[1] * 2
            codes = torch.stack([low_first & 0x0F, low_first >> 4], -1).reshape(out_features, in_features)
            dequantized = (FP4_VALUES[codes.long()].reshape(out_features, -1, 16)
                           * (block_scale.float() * global_scale)[..., None]).reshape(out_features, in_features)
            axis = 1
            if transposed:
                # Repack along the output dimension so blocks stay on K.
                codes, dequantized, axis = codes.T.contiguous(), dequantized.T, 0
                block_scale = block_scale.T.contiguous()
                low_first = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
            initializers = [
                raw_tensor(name + "__fp4", TensorProto.FLOAT4E2M1, low_first.numpy()),
                raw_tensor(name + "__block_scale_fp8", TensorProto.FLOAT8E4M3FN,
                           block_scale.view(torch.uint8).numpy()),
                numpy_helper.from_array(np.array(global_scale.item(), dtype), name + "__global_scale"),
            ]
            # raw_tensor took the packed byte shape; FP4 dims count elements.
            initializers[0].dims[:] = list(codes.shape)
            nodes_out = [
                helper.make_node(
                    "DequantizeLinear", [name + "__block_scale_fp8", name + "__global_scale"],
                    [name + "__block_scale"], name=name + "__dequantize_scale",
                ),
                helper.make_node(
                    "DequantizeLinear", [name + "__fp4", name + "__block_scale"],
                    [name], name=name + "__dequantize", axis=axis, block_size=16,
                ),
            ]
        # Guards against a wrong module mapping or transpose.
        error = (dequantized - torch.from_numpy(reference.astype(np.float32))).abs().mean()
        if error > 0.25 * float(torch.from_numpy(reference.astype(np.float32)).abs().mean()):
            raise ValueError(f"{module}: checkpoint weight does not match the reference")
        return initializers[0], initializers[1:], nodes_out

    return rewrite, input_scales


def quantize_inputs(model, input_scales, precision):
    """Static Q/DQ on each quantized linear's input, from the checkpoint scale."""
    added, shared, nodes = [], {}, []
    for node in model.graph.node:
        scale = input_scales.get(node.name)
        if scale is not None:
            source = node.input[0]
            key = (source, scale)
            if key not in shared:
                prefix = f"{node.name}__input"
                shared[key] = prefix + "_dq"
                if precision == "fp8":
                    added += [
                        numpy_helper.from_array(np.array(scale, np.float16), prefix + "_scale"),
                        raw_tensor(prefix + "_zero", TensorProto.FLOAT8E4M3FN, np.zeros((), np.uint8)),
                    ]
                    nodes += [
                        helper.make_node("QuantizeLinear", [source, prefix + "_scale", prefix + "_zero"],
                                         [prefix + "_q"], name=prefix + "_quantize"),
                        helper.make_node("DequantizeLinear", [prefix + "_q", prefix + "_scale", prefix + "_zero"],
                                         [prefix + "_dq"], name=prefix + "_dequantize"),
                    ]
                else:
                    # TensorRT's dynamic NVFP4 activation quantization: per-16
                    # E4M3 scales computed on the fly under the static scale.
                    # ORT has no type inference for the custom op.
                    model.graph.value_info.extend([
                        helper.make_tensor_value_info(prefix + "_fp4", TensorProto.FLOAT4E2M1, None),
                        helper.make_tensor_value_info(prefix + "_block_scale_fp8",
                                                      TensorProto.FLOAT8E4M3FN, None),
                    ])
                    added.append(numpy_helper.from_array(np.array(scale, np.float16), prefix + "_scale"))
                    nodes += [
                        helper.make_node(
                            "TRT_FP4DynamicQuantize", [source, prefix + "_scale"],
                            [prefix + "_fp4", prefix + "_block_scale_fp8"],
                            name=prefix + "_quantize", domain="trt", axis=-1, block_size=16,
                            scale_type=TensorProto.FLOAT8E4M3FN,
                        ),
                        helper.make_node("DequantizeLinear", [prefix + "_block_scale_fp8", prefix + "_scale"],
                                         [prefix + "_block_scale"], name=prefix + "_dequantize_scale"),
                        helper.make_node("DequantizeLinear", [prefix + "_fp4", prefix + "_block_scale"],
                                         [prefix + "_dq"], name=prefix + "_dequantize",
                                         axis=-1, block_size=16),
                    ]
            node.input[0] = shared[key]
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(added)


def prepare_weights(source, destination, precision="int8", checkpoint=None):
    """Rewrite one external initializer at a time using ONNX/ORT utilities.

    This intentionally never loads all external weights into a ModelProto.
    Only 2D constant linear/embedding weights are reduced; normalizations,
    biases, positional calculations and activations are left untouched.
    fp8/nvfp4 take the transformer linears from BFL's checkpoint instead
    and quantize their inputs too; the remaining weights stay FP16.
    """
    from onnxruntime.quantization.quant_utils import quantize_data

    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or destination.exists():
        raise ValueError("Weight preparation requires a new destination")
    model = onnx.load(str(source), load_external_data=False)
    consumers = {}
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            consumers.setdefault(name, []).append((node, index))
    destination.parent.mkdir(parents=True, exist_ok=True)
    data_path = destination.with_suffix(".data")
    if data_path.exists():
        raise ValueError(f"Refusing to overwrite {data_path}")
    rewrite = input_scales = None
    if precision != "int8":
        rewrite, input_scales = checkpoint_weights(model, checkpoint, precision)
    added_initializers, added_nodes = [], []
    quantized = 0
    for original_tensor in model.graph.initializer:
        # Loading raw bytes directly into a child of ModelProto can retain them
        # in protobuf's arena even after ClearField. Keep each weight detached.
        tensor = TensorProto()
        tensor.CopyFrom(original_tensor)
        uses = consumers.get(tensor.name, [])
        if rewrite:
            replaced = rewrite(tensor, lambda: numpy_helper.to_array(
                tensor, base_dir=str(source.parent)))
            if replaced:
                packed, initializers, nodes = replaced
                added_initializers.extend(initializers)
                added_nodes.extend(nodes)
                tensor.CopyFrom(packed)
                quantized += 1
            elif external_data_helper.uses_external_data(tensor):
                external_data_helper.load_external_data_for_tensor(tensor, str(source.parent))
            uses = []
        eligible = not rewrite and (
            tensor.data_type in (TensorProto.FLOAT, TensorProto.FLOAT16)
            and len(tensor.dims) == 2
            and all(tensor.dims)
            and uses and all(
                (node.op_type in ("MatMul", "Gemm") and index == 1)
                or (node.op_type == "Gather" and index == 0)
                for node, index in uses
            )
        )
        if eligible:
            array = numpy_helper.to_array(tensor, base_dir=str(source.parent))
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite source weight: {tensor.name}")
            name = tensor.name
            packed_name = name + "__int8"
            # MatMul [K,N] weights quantize per output channel. Gather and
            # transposed Gemm weights quantize per row instead.
            axes = {
                0 if node.op_type == "Gather" or (
                    node.op_type == "Gemm" and any(
                        a.name == "transB" and a.i for a in node.attribute
                    )
                ) else 1 for node, _ in uses
            }
            if len(axes) != 1:
                raise ValueError(f"Incompatible shared weight axes: {name}")
            axis = axes.pop()
            channels = np.moveaxis(array.astype(np.float32), axis, 0)
            packed = np.empty(channels.shape, dtype=np.int8)
            scales = np.empty(channels.shape[0], dtype=np.float32)
            zeros = np.empty(channels.shape[0], dtype=np.int8)
            for index, channel in enumerate(channels):
                zeros[index], scales[index], packed[index] = quantize_data(
                    channel, TensorProto.INT8, symmetric=True,
                )
            packed = np.ascontiguousarray(np.moveaxis(packed, 0, axis))
            scale_name, zero_name = name + "__scale", name + "__zero"
            added_initializers.extend([
                # DequantizeLinear returns the scale's type, so FP16 graphs keep FP16 scales.
                numpy_helper.from_array(scales.astype(array.dtype), scale_name),
                numpy_helper.from_array(zeros, zero_name),
            ])
            added_nodes.append(helper.make_node(
                "DequantizeLinear", [packed_name, scale_name, zero_name],
                [name], name=name + "__dequantize", axis=axis,
            ))
            tensor.CopyFrom(numpy_helper.from_array(packed, packed_name))
            quantized += 1
            del array, packed, channels, channel
        elif external_data_helper.uses_external_data(tensor):
            external_data_helper.load_external_data_for_tensor(tensor, str(source.parent))
        if tensor.HasField("raw_data") and len(tensor.raw_data) > 1024:
            # The supported helper streams this tensor, then we discard its
            # bytes before reading the next. Keep the final protobuf small.
            external_data_helper.set_external_data(tensor, data_path.name)
            external_data_helper.save_external_data(tensor, str(destination.parent))
            tensor.ClearField("raw_data")
            tensor.data_location = TensorProto.EXTERNAL
        elif tensor.HasField("raw_data"):
            # ORT shape inference needs small axes/shape constants inline.
            tensor.ClearField("external_data")
            tensor.data_location = TensorProto.DEFAULT
        original_tensor.CopyFrom(tensor)
    if not quantized:
        raise ValueError("No supported constant linear/embedding weights were found")
    if rewrite and quantized != len(input_scales):
        raise ValueError("Some checkpoint linears were not rewritten")
    for tensor in added_initializers:
        if len(tensor.raw_data) > 1024:  # NVFP4 block scales
            external_data_helper.set_external_data(tensor, data_path.name)
            external_data_helper.save_external_data(tensor, str(destination.parent))
            tensor.ClearField("raw_data")
            tensor.data_location = TensorProto.EXTERNAL
    model.graph.initializer.extend(added_initializers)
    # FP16 DequantizeLinear scales need opset 19; FP4 needs 23.
    opset_version = 23 if precision == "nvfp4" else 19
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx") and opset.version < opset_version:
            opset.version = opset_version
    if precision == "nvfp4":
        model.ir_version = max(model.ir_version, 11)
        model.opset_import.append(helper.make_opsetid("trt", 1))
    if input_scales:
        quantize_inputs(model, input_scales, precision)
    original_nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(added_nodes + original_nodes)
    # Renamed initializers must not retain stale FP32 ValueInfo declarations.
    renamed = {node.output[0] for node in added_nodes}
    kept = [value for value in model.graph.value_info if value.name not in renamed]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    onnx.save(model, str(destination))
    onnx.checker.check_model(str(destination))


def export_bundle(source, output, *, height=1024, width=1024,
                  max_sequence_length=512, source_revision=None, dtype=torch.float16,
                  precisions=("int8",), split_text_layers=False):
    from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel
    from diffusers import FlowMatchEulerDiscreteScheduler
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    source, output = Path(source), Path(output)
    vae_config = AutoencoderKLFlux2.load_config(source / "vae")
    alignment = 2 ** len(vae_config["block_out_channels"])
    if (height < alignment or width < alignment or height % alignment
            or width % alignment or max_sequence_length < 1):
        raise ValueError(f"Resolution must be a positive multiple of {alignment}; sequence length must be positive")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be empty; source weights are never overwritten")
    output.mkdir(parents=True, exist_ok=True)
    index = json.loads((source / "model_index.json").read_text(encoding="utf-8"))
    if index.get("_class_name") != "Flux2KleinPipeline":
        raise ValueError("Source must be a Diffusers Flux2KleinPipeline")
    tokenizer = AutoTokenizer.from_pretrained(str(source / "tokenizer"), local_files_only=True)
    tokenizer.save_pretrained(output / "tokenizer")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(source / "scheduler"))
    scheduler.save_pretrained(output / "scheduler")
    metadata = {
        "height": height, "width": width,
        "source_revision": source_revision,
        "max_sequence_length": max_sequence_length,
        "dynamic_shapes": True,
        "text_encoder_out_layers": list(OUT_LAYERS),
        "precision": precisions[0],
        "precisions": {precision: {} for precision in precisions},
    }
    if not split_text_layers:
        metadata["text_encoder_output"] = TEXT_ENCODER_JOINED
    # Keep only one original component resident. The pipeline objects below
    # provide upstream dummy-input preparation, not a second inference flow.
    for component in ("text_encoder", "transformer", "vae_decoder"):
        folder = output / component
        folder.mkdir()
        print(f"Exporting {component}", flush=True)
        if component == "text_encoder":
            original = Qwen3ForCausalLM.from_pretrained(
                str(source / component), dtype=dtype,
                attn_implementation="eager", local_files_only=True,
            ).eval()
            pipe = Flux2KleinPipeline(scheduler, None, original, tokenizer, None,
                                      is_distilled=index.get("is_distilled", False))
            inputs = build_textencoder_dummy_inputs(
                pipe, dtype=dtype, device=torch.device("cpu"),
                max_sequence_length=max_sequence_length,
            )
            module = _Flux2TextEncoderExportModule(original, OUT_LAYERS)
            outputs = [f"hidden_states_{layer}" for layer in OUT_LAYERS]
        elif component == "transformer":
            original = Flux2Transformer2DModel.from_pretrained(
                str(source / component), torch_dtype=dtype, local_files_only=True,
            ).eval()
            # Construct only a config-sized VAE on meta for the scale factor.
            with torch.device("meta"):
                vae = AutoencoderKLFlux2.from_config(
                    vae_config,
                )
            pipe = Flux2KleinPipeline(scheduler, vae, None, tokenizer, original,
                                      is_distilled=index.get("is_distilled", False))
            inputs = build_flux2_dummy_inputs(
                pipe, dtype=dtype, device=torch.device("cpu"),
                height=height, width=width, max_sequence_length=max_sequence_length,
            )
            inputs["img_ids"] = inputs["img_ids"].float()
            inputs["txt_ids"] = inputs["txt_ids"].float()
            # Klein has no guidance embedding, so the input would be dropped anyway.
            del inputs["guidance"], inputs["joint_attention_kwargs"]
            module, outputs = original, ["noise"]
        else:
            original = AutoencoderKLFlux2.from_pretrained(
                str(source / "vae"), torch_dtype=dtype, local_files_only=True,
            ).eval()
            save_file({
                "running_mean": original.bn.running_mean.detach().float().contiguous(),
                "running_var": original.bn.running_var.detach().float().contiguous(),
            }, str(folder / "batch_norm.safetensors"))
            pipe = Flux2KleinPipeline(scheduler, original, None, tokenizer, None,
                                      is_distilled=index.get("is_distilled", False))
            inputs = build_vae_dummy_inputs(
                pipe, dtype=dtype, device=torch.device("cpu"),
                height=height, width=width,
            )
            module, outputs = _Flux2VaeDecodeExportModule(original), ["sample"]
        source_component = "vae" if component == "vae_decoder" else component
        shutil.copy2(source / source_component / "config.json", folder / "config.json")
        suffix = "fp16" if dtype == torch.float16 else "fp32"
        reference = folder / ("model.onnx" if component == "vae_decoder" else f"model.{suffix}.onnx")
        # Height, width and text length stay symbolic; the runtime pins them
        # (and the batch) per run, so each EP still compiles a static graph.
        text_tokens = torch.export.Dim("text_tokens", min=2, max=4096)
        if component == "text_encoder":
            axes = {"input_ids": {1: text_tokens}, "attention_mask": {1: text_tokens}}
        else:
            # num_images_per_prompt batches the transformer and VAE. Trace with
            # two images; torch.export would pin a batch of one as a constant.
            inputs = {key: value.repeat(2, *[1] * (value.ndim - 1))
                      if isinstance(value, torch.Tensor) else value
                      for key, value in inputs.items()}
            batch = torch.export.Dim("batch", min=1, max=64)
            if component == "transformer":
                image_tokens = torch.export.Dim("image_tokens", min=1, max=65536)
                axes = {"hidden_states": {1: image_tokens}, "img_ids": {1: image_tokens},
                        "encoder_hidden_states": {1: text_tokens},
                        "txt_ids": {1: text_tokens}, "timestep": {}}
            else:
                axes = {"z": {2: torch.export.Dim("latent_height", min=2, max=1024),
                              3: torch.export.Dim("latent_width", min=2, max=1024)}}
            for key in axes:
                axes[key][0] = batch
        dynamic_shapes = {key: axes.get(key) for key in inputs}
        join = TEXT_ENCODER_JOINED if component == "text_encoder" and not split_text_layers else None
        export_component(module, inputs, reference, outputs, dynamic_shapes, join)
        del module, original, pipe, inputs
        gc.collect()
        path = folder / "model.onnx"
        if component != "vae_decoder":
            print(f"Preparing {component} int8", flush=True)
            prepare_weights(reference, path)
        for precision in precisions:
            # Only the transformer changes; fp8/nvfp4 reuse the INT8 text encoder.
            if component == "transformer" and precision != "int8":
                print(f"Preparing transformer {precision}", flush=True)
                variant = folder / f"model.{precision}.onnx"
                prepare_weights(reference, variant, precision, load_checkpoint(precision))
                gc.collect()
                metadata["precisions"][precision][component] = variant.relative_to(output).as_posix()
            else:
                metadata["precisions"][precision][component] = path.relative_to(output).as_posix()
    metadata.update(native_metadata(output))
    (output / "winml_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    shutil.copy2(source / "model_index.json", output / "model_index.json")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--revision", help="Source revision (the default model uses a pinned commit)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16",
                        help="Activation and VAE precision; weights are INT8 either way")
    parser.add_argument("--precisions", nargs="+", choices=("int8", "fp8", "nvfp4"),
                        default=["int8"],
                        help="Transformer weights to emit; the first is the bundle default. "
                             "fp8/nvfp4 use BFL's prequantized checkpoints (W8A8 / W4A4)")
    parser.add_argument("--split-text-layers", action="store_true",
                        help="Keep the text encoder's three hidden_states_* outputs instead of one prompt_embeds")
    parser.add_argument("--download", action="store_true",
                        help="Allow downloading a source snapshot; otherwise use the local HF cache")
    args = parser.parse_args()
    revision = args.revision or (DEFAULT_REVISION if args.source == DEFAULT_SOURCE else None)
    source = Path(args.source)
    if not source.is_dir():
        from huggingface_hub import snapshot_download
        source = Path(snapshot_download(
            args.source, revision=revision, local_files_only=not args.download,
        ))
    export_bundle(source, args.output, height=args.height, width=args.width,
                  max_sequence_length=args.max_sequence_length,
                  source_revision=revision, dtype=getattr(torch, args.dtype),
                  precisions=tuple(dict.fromkeys(args.precisions)),
                  split_text_layers=args.split_text_layers)


if __name__ == "__main__":
    main()

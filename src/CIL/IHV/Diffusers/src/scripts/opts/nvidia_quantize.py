"""FP8 / NVFP4 weight loading for FLUX.2 Klein via NVIDIA ModelOpt.

Both quantized paths build a meta Flux2 transformer, apply ModelOpt
quantizers, and load the pre-quantized BFL weights; they pair with the
tensorrt_rtx opt and register no-op `apply` handlers (`fp8` / `nvfp4`) whose
real work happens in the model loader at `models/flux2_klein.py`.

- FP8 (E4M3) targets per-tensor FP8 (SM >= 8.9 / Ada), so GPUs without NVFP4
  (Blackwell) tensor cores can still run a quantized FLUX.2 transformer.
- NVFP4 targets Blackwell (sm_100+).

The two formats share almost everything; the differences are isolated to the
state-dict suffix/qkv-chunk rules (`convert_flux2_*_state_dict`) and the
ModelOpt quant config + pre-quantized loader patch fed into the shared
`_load_modelopt_transformer`.

Adapted from the flux2_trt_sample torch_tensorrt_rtx workflows.

Both paths also share the Qwen3-4B-FP8 text encoder (`load_fp8_text_encoder`),
use cuTile FP8 with BF16 fallback and eligible CUDA Graph replay.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, TYPE_CHECKING

import torch

from registry import register_opt

if TYPE_CHECKING:
    from runtime import Runtime

log = logging.getLogger(__name__)


# FP8 E4M3 max magnitude. ModelOpt's per-tensor FP8 scale is amax / 448, so a
# checkpoint weight_scale (the dequant scale) maps back to amax = scale * 448.
FP8_E4M3_MAX = 448.0


class _DedupLogFilter(logging.Filter):
    """Emits each distinct (logger, level, message) once.

    Some libraries log the same warning on every call (e.g. Torch-TensorRT
    conversion warnings repeated per layer); collapse the flood to one line.
    """

    def __init__(self) -> None:
        super().__init__()
        self._seen: set = set()

    def filter(self, record: logging.LogRecord) -> bool:
        key = (record.name, record.levelno, record.getMessage())
        if key in self._seen:
            return False
        self._seen.add(key)
        return True


# --------------------------------------------------------------------------- #
# BFL FLUX-2 -> diffusers state-dict conversion (shared FP8 / NVFP4)
# --------------------------------------------------------------------------- #
# The rename maps below are identical for FP8 and NVFP4; only the per-linear
# tensor `suffixes` and the qkv `chunk_suffixes` differ (NVFP4 carries an extra
# weight_scale_2 and chunks its per-block weight_scale across q/k/v, while FP8
# scales are per-tensor scalars that are replicated instead of chunked).
_TOP_LEVEL = {
    "img_in.weight": "x_embedder.weight",
    "txt_in.weight": "context_embedder.weight",
    "time_in.in_layer.weight": "time_guidance_embed.timestep_embedder.linear_1.weight",
    "time_in.out_layer.weight": "time_guidance_embed.timestep_embedder.linear_2.weight",
    "double_stream_modulation_img.lin.weight": "double_stream_modulation_img.linear.weight",
    "double_stream_modulation_txt.lin.weight": "double_stream_modulation_txt.linear.weight",
    "single_stream_modulation.lin.weight": "single_stream_modulation.linear.weight",
    "final_layer.linear.weight": "proj_out.weight",
}
_DOUBLE_BLOCK = {
    "img_attn.norm.query_norm": "attn.norm_q",
    "img_attn.norm.key_norm": "attn.norm_k",
    "img_attn.proj": "attn.to_out.0",
    "img_mlp.0": "ff.linear_in",
    "img_mlp.2": "ff.linear_out",
    "txt_attn.norm.query_norm": "attn.norm_added_q",
    "txt_attn.norm.key_norm": "attn.norm_added_k",
    "txt_attn.proj": "attn.to_add_out",
    "txt_mlp.0": "ff_context.linear_in",
    "txt_mlp.2": "ff_context.linear_out",
}
_SINGLE_BLOCK = {
    "linear1": "attn.to_qkv_mlp_proj",
    "linear2": "attn.to_out",
    "norm.query_norm": "attn.norm_q",
    "norm.key_norm": "attn.norm_k",
}


def _convert_flux2_state_dict(
    original_state_dict: dict[str, torch.Tensor],
    *,
    suffixes: tuple[str, ...],
    chunk_suffixes: set[str],
) -> dict[str, torch.Tensor]:
    """Rename BFL FLUX-2 keys to diffusers + split fused qkv.

    `suffixes` lists the per-linear tensor suffixes for the quant format;
    `chunk_suffixes` are the ones chunked across the q/k/v split (others are
    replicated, since per-tensor scalar scales are shared).
    """
    from diffusers.loaders.single_file_utils import swap_scale_shift

    state_dict: dict[str, torch.Tensor] = {}

    for key, tensor in original_state_dict.items():
        if key == "final_layer.adaLN_modulation.1.weight":
            state_dict["norm_out.linear.weight"] = swap_scale_shift(tensor, 0)
            continue
        if key in _TOP_LEVEL:
            state_dict[_TOP_LEVEL[key]] = tensor
            continue

        if key.startswith("double_blocks."):
            parts = key.split(".")
            block_idx = parts[1]
            rest = ".".join(parts[2:])
            for suffix in suffixes:
                if rest.endswith(f".{suffix}"):
                    base = rest[: -(len(suffix) + 1)]
                    break
            else:
                raise ValueError(f"Unrecognized double-block tensor key: {key}")

            param = "weight" if suffix == "scale" else suffix
            if base.endswith("qkv"):
                chunks = (
                    torch.chunk(tensor, 3, dim=0)
                    if suffix in chunk_suffixes
                    else (tensor, tensor, tensor)
                )
                names = (
                    ("attn.to_q", "attn.to_k", "attn.to_v")
                    if parts[2].startswith("img")
                    else ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj")
                )
                for name, chunk in zip(names, chunks, strict=True):
                    state_dict[f"transformer_blocks.{block_idx}.{name}.{param}"] = chunk
            else:
                state_dict[f"transformer_blocks.{block_idx}.{_DOUBLE_BLOCK[base]}.{param}"] = tensor
            continue

        if key.startswith("single_blocks."):
            parts = key.split(".")
            block_idx = parts[1]
            rest = ".".join(parts[2:])
            for suffix in suffixes:
                if rest.endswith(f".{suffix}"):
                    base = rest[: -(len(suffix) + 1)]
                    break
            else:
                raise ValueError(f"Unrecognized single-block tensor key: {key}")
            param = "weight" if suffix == "scale" else suffix
            state_dict[f"single_transformer_blocks.{block_idx}.{_SINGLE_BLOCK[base]}.{param}"] = tensor
            continue

        raise ValueError(f"Unrecognized tensor key: {key}")

    return state_dict


def convert_flux2_fp8_state_dict(
    original_state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Rename BFL FLUX-2 FP8 keys to diffusers + split fused qkv.

    FP8 linears carry only a scalar per-tensor weight_scale / input_scale (no
    weight_scale_2, no tiled scales); those scalars are replicated onto each
    q/k/v split (only weight/bias are chunked).
    """
    return _convert_flux2_state_dict(
        original_state_dict,
        suffixes=("weight_scale", "input_scale", "weight", "bias", "scale"),
        chunk_suffixes={"weight", "bias"},
    )


def convert_flux2_nvfp4_state_dict(
    original_state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Rename BFL FLUX-2 NVFP4 keys to diffusers + split fused qkv."""
    return _convert_flux2_state_dict(
        original_state_dict,
        suffixes=("weight_scale_2", "weight_scale", "input_scale", "weight", "bias", "scale"),
        chunk_suffixes={"weight", "weight_scale", "bias"},
    )


# --------------------------------------------------------------------------- #
# NVFP4 pre-quantized loader patch + scale helpers
# --------------------------------------------------------------------------- #
def from_128x4_tiled_scale(scale: torch.Tensor) -> torch.Tensor:
    """Un-tile a 128x4 block-scale tensor back to its logical layout."""
    if scale.ndim != 2:
        return scale
    outer, inner = scale.shape
    if outer % 128 != 0 or inner % 4 != 0:
        return scale
    return (
        scale.reshape(outer // 128, inner // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(outer, inner)
    )


def swap_bfl_packed_fp4_to_low_first(packed_weight: torch.Tensor) -> torch.Tensor:
    """Swap the two FP4 nibbles in each packed uint8 to low-first order."""
    return ((packed_weight & 0x0F) << 4) | (packed_weight >> 4)


def patch_modelopt_prequantized_loader() -> None:
    """Patch the diffusers ModelOpt quantizer to load BFL-packed NVFP4 weights."""
    from diffusers.quantizers.modelopt.modelopt_quantizer import NVIDIAModelOptQuantizer
    from diffusers.utils import get_module_from_name
    from modelopt.torch.quantization.qtensor import NVFP4QTensor, QTensorWrapper

    if getattr(NVIDIAModelOptQuantizer, "_flux2_mlperf_prequantized_loader_patch", False):
        return

    original_create = NVIDIAModelOptQuantizer.create_quantized_param

    def create_quantized_param(self, model, param_value, param_name, target_device, *args, **kwargs):
        state_dict = args[0] if args else {}
        dtype = kwargs.get("dtype") or torch.bfloat16
        module, tensor_name = get_module_from_name(model, param_name)
        base_name = param_name[: -len(".weight")] if param_name.endswith(".weight") else param_name
        weight_scale = state_dict.get(f"{base_name}.weight_scale")
        weight_scale_2 = state_dict.get(f"{base_name}.weight_scale_2")
        input_scale = state_dict.get(f"{base_name}.input_scale")

        if (
            self.pre_quantized
            and param_value.dtype == torch.uint8
            and weight_scale is not None
            and weight_scale_2 is not None
            and hasattr(module, "weight_quantizer")
        ):
            packed_weight = swap_bfl_packed_fp4_to_low_first(param_value.to(device=target_device))
            original_shape = torch.Size((*packed_weight.shape[:-1], packed_weight.shape[-1] * 2))
            module._parameters[tensor_name] = QTensorWrapper(
                NVFP4QTensor(original_shape, dtype, packed_weight)
            )
            weight_scale = from_128x4_tiled_scale(weight_scale)
            module.weight_quantizer._set_buffer("_scale", weight_scale.to(device=target_device))
            module.weight_quantizer._set_buffer("_double_scale", weight_scale_2.to(device=target_device))
            module.weight_quantizer._dequantize = True
            module.register_buffer("weight_scale", weight_scale.to(device=target_device))
            module.register_buffer("weight_scale_2", weight_scale_2.to(device=target_device))
            if input_scale is not None and hasattr(module, "input_quantizer"):
                module.input_quantizer.amax = input_scale.to(device=target_device).float() * (6.0 * 448.0)
                module.register_buffer("input_scale", input_scale.to(device=target_device))
            return

        if self.pre_quantized:
            module._parameters[tensor_name] = torch.nn.Parameter(
                param_value.to(device=target_device),
                requires_grad=False,
            )
            return

        return original_create(self, model, param_value, param_name, target_device, *args, **kwargs)

    NVIDIAModelOptQuantizer.create_quantized_param = create_quantized_param
    NVIDIAModelOptQuantizer._flux2_mlperf_prequantized_loader_patch = True


# --------------------------------------------------------------------------- #
# FP8 pre-quantized loader patch + cpp-extension warning silencer
# --------------------------------------------------------------------------- #
def patch_modelopt_fp8_prequantized_loader() -> None:
    """Patch the diffusers ModelOpt quantizer to load BFL FP8 weights.

    The BFL FP8 checkpoint stores each quantized linear as a float8_e4m3fn
    weight plus scalar weight_scale / input_scale dequant scales. ModelOpt's
    fake-quant export path wants a real-valued weight plus a quantizer amax,
    so we dequantize (weight * weight_scale) and program the amax values; the
    export then re-emits FP8 via tensorrt.quantize_op Q/DQ nodes.
    """
    from diffusers.quantizers.modelopt.modelopt_quantizer import NVIDIAModelOptQuantizer
    from diffusers.utils import get_module_from_name

    if getattr(NVIDIAModelOptQuantizer, "_flux2_fp8_prequantized_loader_patch", False):
        return

    original_create = NVIDIAModelOptQuantizer.create_quantized_param

    def create_quantized_param(self, model, param_value, param_name, target_device, *args, **kwargs):
        state_dict = args[0] if args else {}
        dtype = kwargs.get("dtype") or torch.bfloat16
        module, tensor_name = get_module_from_name(model, param_name)
        base_name = param_name[: -len(".weight")] if param_name.endswith(".weight") else param_name
        weight_scale = state_dict.get(f"{base_name}.weight_scale")
        input_scale = state_dict.get(f"{base_name}.input_scale")

        if (
            self.pre_quantized
            and param_value.dtype == torch.float8_e4m3fn
            and weight_scale is not None
            and hasattr(module, "weight_quantizer")
        ):
            weight_scale = weight_scale.to(device=target_device).float()
            dequantized = (
                param_value.to(device=target_device).float() * weight_scale
            ).to(dtype)
            module._parameters[tensor_name] = torch.nn.Parameter(
                dequantized, requires_grad=False
            )
            module.weight_quantizer.amax = (weight_scale * FP8_E4M3_MAX).squeeze()
            if input_scale is not None and hasattr(module, "input_quantizer"):
                input_scale = input_scale.to(device=target_device).float()
                module.input_quantizer.amax = (input_scale * FP8_E4M3_MAX).squeeze()
            return

        if self.pre_quantized:
            module._parameters[tensor_name] = torch.nn.Parameter(
                param_value.to(device=target_device),
                requires_grad=False,
            )
            return

        return original_create(self, model, param_value, param_name, target_device, *args, **kwargs)

    NVIDIAModelOptQuantizer.create_quantized_param = create_quantized_param
    NVIDIAModelOptQuantizer._flux2_fp8_prequantized_loader_patch = True


def _silence_cpp_extension_compiler_warning() -> None:
    """Drop torch's noisy 'Error checking compiler version for cl' warning.

    The deployed embedded env has no MSVC ``cl`` on PATH, so torch's
    cpp_extension ABI probe fails and dumps a multi-line traceback to stdout.
    Inference runs via TensorRT and never JIT-builds C++ extensions, so the
    failed probe is harmless noise — drop just that one message.
    """
    target = logging.getLogger("torch.utils.cpp_extension")
    if getattr(target, "_flux2_cpp_ext_filtered", False):
        return

    class _CppExtFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return "Error checking compiler version" not in record.getMessage()

    target.addFilter(_CppExtFilter())
    target._flux2_cpp_ext_filtered = True


# --------------------------------------------------------------------------- #
# Quantizer enable/disable helpers (shared)
# --------------------------------------------------------------------------- #
def disable_unneeded_quantizers(
    model: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
    *,
    quantize_activations: bool,
) -> None:
    """Disable quantizers for layers absent from the quantized state dict."""
    quantized_linear_names = {
        key[: -len(".weight_scale")]
        for key in state_dict
        if key.endswith(".weight_scale")
    }
    for name, module in model.named_modules():
        if not hasattr(module, "weight_quantizer"):
            continue
        if name not in quantized_linear_names:
            module.input_quantizer.disable()
            module.weight_quantizer.disable()
            module.output_quantizer.disable()
        elif not quantize_activations:
            module.input_quantizer.disable()


def disable_quantizer_tree(quantizer: torch.nn.Module, seen: set[int]) -> int:
    """Recursively disable an enabled quantizer and its children."""
    if id(quantizer) in seen:
        return 0
    seen.add(id(quantizer))
    disabled = 0
    if hasattr(quantizer, "disable") and hasattr(quantizer, "is_enabled") and getattr(quantizer, "is_enabled"):
        quantizer.disable()
        disabled += 1
    for child in quantizer.children():
        disabled += disable_quantizer_tree(child, seen)
    return disabled


def disable_uncalibrated_activation_quantizers(model: torch.nn.Module) -> dict[str, object]:
    """Disable input quantizers that have no calibrated amax (would error)."""
    info: dict[str, object] = {"quantizers_disabled": 0, "examples": [], "_seen": set()}
    for name, module in model.named_modules():
        quantizer = getattr(module, "input_quantizer", None)
        if not isinstance(quantizer, torch.nn.Module):
            continue
        if not getattr(quantizer, "is_enabled", False):
            continue
        if getattr(quantizer, "amax", None) is not None:
            continue
        before = int(info["quantizers_disabled"])
        info["quantizers_disabled"] = before + disable_quantizer_tree(quantizer, info["_seen"])
        if int(info["quantizers_disabled"]) > before and len(info["examples"]) < 8:
            info["examples"].append(f"{name}.input_quantizer" if name else "input_quantizer")
    info.pop("_seen", None)
    return info


# --------------------------------------------------------------------------- #
# Shared ModelOpt transformer loader + per-format wrappers
# --------------------------------------------------------------------------- #
def _release_optional_solver_import_tracebacks() -> None:
    """Release loader frames retained by optional PuLP solver import errors."""
    import sys

    for module_name, class_name in (
        ("pulp.apis.copt_api", "COPT_DLL"),
        ("pulp.apis.cplex_api", "CPLEX_PY"),
    ):
        module = sys.modules.get(module_name)
        solver = getattr(module, class_name, None)
        error = getattr(solver, "err", None)
        if isinstance(error, Exception):
            error.__traceback__ = None


def _load_modelopt_transformer(
    checkpoint_path: str | Path,
    *,
    base_model: str,
    cache_dir: str | Path | None,
    local_files_only: bool,
    dtype: torch.dtype,
    quantize_activations: bool,
    quant_type: str,
    modelopt_config: Any,
    convert_fn: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]],
    patch_fn: Callable[[], None],
) -> torch.nn.Module:
    """Build a meta Flux2 transformer, apply ModelOpt quantizers, load weights."""
    import gc

    import modelopt.torch.opt as mto
    from accelerate import init_empty_weights
    from diffusers import Flux2Transformer2DModel, NVIDIAModelOptConfig
    from diffusers.models.model_loading_utils import load_model_dict_into_meta
    from diffusers.quantizers.auto import DiffusersAutoQuantizer
    from modelopt.torch.opt import enable_huggingface_checkpointing
    from safetensors.torch import load_file

    _release_optional_solver_import_tracebacks()
    patch_fn()
    enable_huggingface_checkpointing()

    raw_state_dict = load_file(str(checkpoint_path), device="cpu")
    state_dict = convert_fn(raw_state_dict)
    del raw_state_dict

    quantization_config = NVIDIAModelOptConfig(
        quant_type=quant_type,
        modelopt_config=modelopt_config,
    )
    hf_quantizer = DiffusersAutoQuantizer.from_config(quantization_config, pre_quantized=True)
    hf_quantizer.validate_environment()
    dtype = hf_quantizer.update_torch_dtype(dtype)

    config = Flux2Transformer2DModel.load_config(
        base_model,
        subfolder="transformer",
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    with init_empty_weights():
        transformer = Flux2Transformer2DModel.from_config(config)

    mto.apply_mode(transformer, mode=[("quantize", modelopt_config)])
    disable_unneeded_quantizers(
        transformer,
        state_dict,
        quantize_activations=quantize_activations,
    )

    model_state_dict = transformer.state_dict()
    unexpected_keys = [key for key in state_dict if key not in model_state_dict]
    load_model_dict_into_meta(
        transformer,
        state_dict,
        dtype=dtype,
        device_map={"": "cpu"},
        hf_quantizer=hf_quantizer,
        keep_in_fp32_modules=[],
        unexpected_keys=unexpected_keys,
    )
    hf_quantizer.postprocess_model(transformer)
    transformer.hf_quantizer = hf_quantizer
    transformer.eval()

    gc.collect()
    torch.cuda.empty_cache()
    return transformer


def load_fp8_transformer(
    checkpoint_path: str | Path,
    *,
    base_model: str,
    cache_dir: str | Path | None,
    local_files_only: bool,
    dtype: torch.dtype,
    quantize_activations: bool,
) -> torch.nn.Module:
    """Build a meta Flux2 transformer, apply FP8 quantizers, load the weights."""
    _silence_cpp_extension_compiler_warning()
    import modelopt.torch.quantization as mtq

    return _load_modelopt_transformer(
        checkpoint_path,
        base_model=base_model,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=dtype,
        quantize_activations=quantize_activations,
        quant_type="FP8",
        modelopt_config=mtq.FP8_DEFAULT_CFG,
        convert_fn=convert_flux2_fp8_state_dict,
        patch_fn=patch_modelopt_fp8_prequantized_loader,
    )


def load_nvfp4_transformer(
    checkpoint_path: str | Path,
    *,
    base_model: str,
    cache_dir: str | Path | None,
    local_files_only: bool,
    dtype: torch.dtype,
    quantize_activations: bool,
) -> torch.nn.Module:
    """Build a meta Flux2 transformer, apply NVFP4 quantizers, load the weights."""
    import modelopt.torch.quantization as mtq

    return _load_modelopt_transformer(
        checkpoint_path,
        base_model=base_model,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        dtype=dtype,
        quantize_activations=quantize_activations,
        quant_type="NVFP4",
        modelopt_config=mtq.NVFP4_DEFAULT_CFG,
        convert_fn=convert_flux2_nvfp4_state_dict,
        patch_fn=patch_modelopt_prequantized_loader,
    )


# --------------------------------------------------------------------------- #
# Qwen3-4B-FP8 text encoder (128x128 block FP8 W8A8 matmul via cuTile)
# --------------------------------------------------------------------------- #
# transformers' finegrained-fp8 kernel is replaced by a cuTile kernel, so the
# official FP8 checkpoint runs eager without the `kernels` hub package.
FP8_BLOCK_SIZE = (128, 128)
ct = None
ConstInt = None


@lru_cache(maxsize=1)
def cutile_available() -> bool:
    try:
        import cuda.tile  # noqa: F401
    except ImportError as exc:
        log.warning("cuda.tile unavailable (%s); FP8 text encoder is "
                    "dequantized at load", exc)
        return False
    return True


def _use_cutile_text_encoder() -> bool:
    if not cutile_available() or not torch.cuda.is_available():
        return False
    # The pinned compiler rejects FP8 tiles on SM8x, including Ada SM89.
    if torch.cuda.get_device_capability()[0] < 9:
        log.info("Qwen3: using dequantized text encoder on SM8x")
        return False
    return True


def _cutile():
    global ct, ConstInt
    if ct is None:
        import cuda.tile as _ct
        import cuda.tile._compile as _compile

        ct = _ct
        ConstInt = _ct.Constant[int]
        major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
        _compile.get_sm_arch = lambda: f"sm_{major}{minor}"
    return ct


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _flatten_input(x: torch.Tensor) -> tuple[torch.Tensor, torch.Size]:
    leading = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x
    return x2.contiguous(), leading


def _restore_output(out: torch.Tensor, leading: torch.Size) -> torch.Tensor:
    if len(leading) > 1 or (len(leading) == 1 and leading[0] != out.shape[0]):
        return out.reshape(*leading, out.shape[-1])
    return out


def _dequant_fp8_weight(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: tuple[int, int] = FP8_BLOCK_SIZE,
    dtype: torch.dtype,
) -> torch.Tensor:
    block_n, block_k = block_size
    n, k = weight.shape
    sf = scale_inv.float().reshape(_ceil_div(n, block_n), _ceil_div(k, block_k))
    sf = sf.repeat_interleave(block_n, 0)[:n].repeat_interleave(block_k, 1)[:, :k]
    return (weight.float() * sf).to(dtype)


def _dq_linear_fallback(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    *,
    block_size: tuple[int, int],
    bias: torch.Tensor | None,
    output_dtype: torch.dtype | None,
) -> torch.Tensor:
    import torch.nn.functional as F

    x2, leading = _flatten_input(x)
    w = _dequant_fp8_weight(
        weight,
        weight_scale_inv,
        block_size=block_size,
        dtype=x.dtype,
    )
    out = F.linear(x2, w, bias).to(output_dtype or x.dtype)
    return _restore_output(out, leading)


@lru_cache(maxsize=1)
def _fp8_block_dynamic_kernel():
    _cutile()

    def swizzle_2d_from_bid(m, n, tm, tn, group_size_m, bid):
        num_bid_m = ct.cdiv(m, tm)
        num_bid_n = ct.cdiv(n, tn)
        num_bid_in_group = group_size_m * num_bid_n
        group_id = bid // num_bid_in_group
        first_bid_m = group_id * group_size_m
        group_size = min(num_bid_m - first_bid_m, group_size_m)
        bid_m = first_bid_m + (bid % group_size)
        bid_n = (bid % num_bid_in_group) // group_size
        return bid_m, bid_n

    @ct.kernel
    def kernel(A, B_T, C, Bs, tm: ConstInt, tn: ConstInt, tk: ConstInt):
        group_size_m = 8
        m = A.shape[0]
        n = B_T.shape[1]
        bid_m, bid_n = swizzle_2d_from_bid(m, n, tm, tn, group_size_m, ct.bid(0))
        num_tiles_k = ct.num_tiles(A, axis=1, shape=(tm, tk))
        zero = ct.PaddingMode.ZERO
        acc = ct.full((tm, tn), 0, dtype=ct.float32)
        for k_tile in range(num_tiles_k):
            a_raw = ct.load(
                A, index=(bid_m, k_tile), shape=(tm, tk), padding_mode=zero
            ).astype(ct.float32)
            a_scale = ct.max(ct.abs(a_raw), axis=1) / FP8_E4M3_MAX
            a = (a_raw / ct.maximum(a_scale[:, None], 1e-12)).astype(ct.float8_e4m3fn)
            b = ct.load(B_T, index=(k_tile, bid_n), shape=(tk, tn), padding_mode=zero)
            b_scale = ct.load(
                Bs, index=(bid_n, k_tile), shape=(1, 1), padding_mode=zero
            )
            acc = (
                acc
                + ct.mma(a, b, ct.full((tm, tn), 0, dtype=ct.float32))
                * a_scale[:, None]
                * b_scale
            )
        ct.store(C, index=(bid_m, bid_n), tile=ct.astype(acc, C.dtype))

    return kernel


def cutile_block_dynamic_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    *,
    block_size: tuple[int, int] = FP8_BLOCK_SIZE,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if block_size != FP8_BLOCK_SIZE:
        raise NotImplementedError("only 128x128 FP8 blocks are supported")
    x2, leading = _flatten_input(x)
    n, k = weight.shape
    if x2.shape[1] != k:
        raise ValueError(f"incompatible shapes: input K={x2.shape[1]}, weight K={k}")
    expected = (_ceil_div(n, 128), _ceil_div(k, 128))
    if tuple(weight_scale_inv.shape) != expected:
        raise ValueError(f"scale shape {tuple(weight_scale_inv.shape)} != {expected}")

    torch.cuda.set_device(x.device)
    _ct = _cutile()
    tm, tn, tk = min(max(1 << (x2.shape[0] - 1).bit_length(), 16), 128), 128, 128
    out = torch.empty((x2.shape[0], n), device=x.device, dtype=output_dtype or x.dtype)
    grid = (_ceil_div(x2.shape[0], tm) * _ceil_div(n, tn), 1, 1)
    _ct.launch(
        torch.cuda.current_stream(x.device),
        grid,
        _fp8_block_dynamic_kernel(),
        (
            x2.contiguous(),
            weight.t(),
            out,
            weight_scale_inv.float().contiguous(),
            tm,
            tn,
            tk,
        ),
    )
    if bias is not None:
        out.add_(bias)
    return _restore_output(out, leading)


def cutile_fp8_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: list[int] | tuple[int, int] | None,
    output_dtype: torch.dtype | None = None,
    *,
    activation_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    if activation_scale is not None:
        raise NotImplementedError("static activation_scale is not supported")
    block = tuple(block_size or FP8_BLOCK_SIZE)
    try:
        return cutile_block_dynamic_fp8_linear(
            x,
            weight,
            weight_scale_inv,
            block_size=block,
            output_dtype=output_dtype,
        )
    except Exception as exc:
        if "float8_e4m3fn is not supported" not in str(exc):
            raise
        return _dq_linear_fallback(
            x,
            weight,
            weight_scale_inv,
            block_size=block,
            bias=None,
            output_dtype=output_dtype,
        )


def patch_transformers_fp8_kernel() -> None:
    from transformers.integrations import finegrained_fp8

    # Both Windows architectures use Transformers 5.16.1. Its Dynamo loader
    # returns None and reads this module-global bundle, so keep it intact.
    finegrained_fp8._FINEGRAINED_FP8 = finegrained_fp8.FineGrainedFP8(
        matmul=cutile_fp8_matmul,
        batched_matmul=None,
        grouped_matmul=None,
    )
    # 5.16.1 rewrites dense Qwen3's parallel plan before an expert backend
    # is selected. A missing backend has no plan overrides.
    finegrained_fp8.FP8Experts._impl_tp_layer_overrides.setdefault(None, {})


def truncate_text_encoder(
    te: Any,
    out_layers: tuple[int, ...] = (9, 18, 27),
) -> None:
    """Keep the raw hidden-state prefix FLUX reads; preserve tied embeddings.

    Hidden state i precedes decoder i. A shortened prefix uses an identity
    final norm so its last requested hidden state retains the original value.
    """
    import gc

    n_keep = max(out_layers)
    n_full = len(te.model.layers)
    if n_keep > n_full:
        raise ValueError(f"Need {n_keep} layers but model has {n_full}")
    if n_keep >= n_full:
        return

    te.model.layers = torch.nn.ModuleList(list(te.model.layers[:n_keep]))
    te.model.norm = torch.nn.Identity()
    for cfg in (te.config, te.model.config):
        cfg.num_hidden_layers = n_keep
        if cfg.layer_types is not None:
            cfg.layer_types = cfg.layer_types[:n_keep]

    if not te.config.tie_word_embeddings:
        p = next(te.parameters())
        te.lm_head = torch.nn.Linear(te.config.hidden_size, 1, bias=False).to(
            device=p.device, dtype=p.dtype
        )
        torch.nn.init.zeros_(te.lm_head.weight)

    gc.collect()



def _attach_encoder_graph(model: Any) -> None:
    """Replay one graph for eligible resident encoders, independent of GPU model.

    Every replay executes the encoder with current inputs. Unsupported calls
    and capture failures use eager execution; outputs remain caller-owned.
    """
    from functools import wraps
    import threading
    import time

    eager_forward = model.forward
    cache = {}
    lock = threading.RLock()
    stats = {"captures": 0, "replays": 0, "failures": [], "build_ms": [],
             "allocated_bytes": [], "reserved_bytes": []}
    model._encoder_graph_stats = stats
    original_apply = model._apply

    def invalidate(*_):
        with lock:
            if cache:
                torch.cuda.synchronize(cache["ids"].device)
                cache.clear()

    @wraps(original_apply)
    def apply(*args, **kwargs):
        with lock:
            invalidate()
            return original_apply(*args, **kwargs)

    model._apply = apply
    model.register_load_state_dict_pre_hook(invalidate)

    def clone_value(value, memo):
        if isinstance(value, torch.Tensor):
            if id(value) not in memo:
                memo[id(value)] = value.clone()
            return memo[id(value)]
        if isinstance(value, tuple):
            return tuple(clone_value(item, memo) for item in value)
        return value

    def capture(ids, mask, unpadded, stream, key):
        # Warm and capture in a helper so failed setup releases its tensors
        # before falling back, including on GPUs with less free memory.
        tick = time.perf_counter()
        capture_stream = torch.cuda.Stream(device=ids.device)
        capture_stream.wait_stream(stream)
        with torch.cuda.stream(capture_stream):
            static_ids, static_mask = ids.clone(), mask.clone()

            def run():
                if unpadded:
                    causal = None
                else:
                    positions = torch.arange(512, device=ids.device)
                    causal = (positions[:, None] >= positions[None, :])[None, None, :, :]
                    causal = causal & static_mask[:, None, None, :].to(torch.bool)
                return eager_forward(
                    input_ids=static_ids, attention_mask={"full_attention": causal},
                    output_hidden_states=True, use_cache=False,
                )

            for _ in range(3):
                warm = run()
            del warm
        stream.wait_stream(capture_stream)
        torch.cuda.synchronize(ids.device)
        allocated = torch.cuda.memory_allocated(ids.device)
        reserved = torch.cuda.memory_reserved(ids.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            output = run()
        entry = dict(key=key, ids=static_ids, mask=static_mask, graph=graph,
                     output=output, parameters=tuple(model.parameters()))
        stats["captures"] += 1
        stats["build_ms"].append((time.perf_counter() - tick) * 1000)
        stats["allocated_bytes"].append(torch.cuda.memory_allocated(ids.device) - allocated)
        stats["reserved_bytes"].append(torch.cuda.memory_reserved(ids.device) - reserved)
        return entry

    @wraps(eager_forward)
    def forward(*args, **kwargs):
        ids = args[0] if len(args) == 1 else kwargs.get("input_ids")
        mask = kwargs.get("attention_mask")
        supported = (
            len(args) <= 1 and isinstance(ids, torch.Tensor) and ids.is_cuda
            and tuple(ids.shape) == (1, 512) and ids.dtype == torch.long
            and isinstance(mask, torch.Tensor) and mask.device == ids.device
            and tuple(mask.shape) == tuple(ids.shape)
            and not model.training and not torch.is_grad_enabled()
            and kwargs.get("use_cache") is False
            and kwargs.get("output_hidden_states") is True
            and not (set(kwargs) - {"input_ids", "attention_mask", "use_cache", "output_hidden_states"})
            and not getattr(model.model, "has_sliding_layers", True)
            and getattr(model.config, "return_dict", True)
            and next(model.parameters()).device == ids.device
            and not getattr(model, "_hf_hook", None)
            and not getattr(model.model, "_hf_hook", None)
        )
        # Serialize eager calls too: another thread must not launch work on
        # this model while its resident path is being captured.
        with lock:
            if not supported or stats["failures"]:
                return eager_forward(*args, **kwargs)
            with torch.cuda.device(ids.device):
                if torch.cuda.is_current_stream_capturing():
                    return eager_forward(*args, **kwargs)
                # Preserve upstream SDPA's padded/unpadded backend choice.
                unpadded = bool(mask.all())
                stream = torch.cuda.current_stream(ids.device)
                parameter = next(model.parameters())
                key = (ids.device, ids.dtype, mask.dtype, parameter.dtype,
                       parameter.data_ptr(), stream.cuda_stream, unpadded)
                if cache and cache["key"] != key:
                    invalidate()
                if not cache:
                    if (any(p.device != ids.device for p in model.parameters())
                            or any(getattr(module, "_hf_hook", None)
                                   or getattr(module, "_diffusers_hook", None)
                                   for module in model.modules())):
                        return eager_forward(*args, **kwargs)
                    try:
                        cache.update(capture(ids, mask, unpadded, stream, key))
                    except RuntimeError as exc:
                        stats["failures"].append(str(exc))
                        log.warning("Qwen3 encoder CUDA Graph unavailable; using eager: %s", exc)
                    if not cache:
                        return eager_forward(*args, **kwargs)
                    log.debug("[qwen3] CUDA Graph captured for 512-token encoding")
                cache["ids"].copy_(ids)
                cache["mask"].copy_(mask)
                cache["graph"].replay()
                stats["replays"] += 1
                output = cache["output"]
                memo = {}
                return type(output)(**{name: clone_value(value, memo)
                                       for name, value in output.items()})

    model.forward = forward



def _attach_embedding_forward(model):
    """FLUX requests hidden states only; keep the tied vocabulary module intact."""
    from functools import wraps
    original = model.forward

    @wraps(original)
    def forward(*args, **kwargs):
        if (kwargs.get('output_hidden_states') is True
                and kwargs.get('use_cache') is False
                and 'labels' not in kwargs and 'logits_to_keep' not in kwargs):
            return model.model(*args, **kwargs)
        return original(*args, **kwargs)

    model.forward = forward



def load_fp8_text_encoder(
    repo_id: str,
    *,
    cache_dir: str | Path | None,
    local_files_only: bool,
    dtype: torch.dtype,
    out_layers: tuple[int, ...] = (9, 18, 27),
) -> torch.nn.Module:
    """Load the official Qwen3 FP8 checkpoint, truncated to the layers FLUX.2 reads.

    On Ada, or without cuTile, dequantize the FP8 linears once at load.
    """
    use_cutile = _use_cutile_text_encoder()
    # Install the local bundle even for fallback loading: the checkpoint
    # must not trigger an automatic download of another kernel backend.
    patch_transformers_fp8_kernel()
    from transformers import Qwen3ForCausalLM

    model = Qwen3ForCausalLM.from_pretrained(
        repo_id,
        torch_dtype=dtype,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    truncate_text_encoder(model, out_layers)
    from transformers.integrations.finegrained_fp8 import FP8Linear

    for module in model.modules():
        if isinstance(module, FP8Linear):
            module._deepgemm_disabled = True
    del module
    if not use_cutile:
        _dequantize_fp8_linears(model, dtype)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    model._fp8_text_encoder_backend = "cuTile" if use_cutile else str(dtype) + " (dequantized at load)"
    _attach_embedding_forward(model)
    model.eval()
    _attach_encoder_graph(model)
    return model


def _dequantize_fp8_linears(model: torch.nn.Module, dtype: torch.dtype) -> None:
    """Replace every FP8Linear by a plain nn.Linear holding `dtype` weights."""
    if getattr(model, "hf_quantizer", None) is None:
        return
    from transformers.integrations.finegrained_fp8 import FP8Linear

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Keep names rather than modules so replaced FP8 weights can be freed
    # during conversion instead of alongside the complete BF16 encoder.
    names = [name for name, module in model.named_modules()
             if isinstance(module, FP8Linear) and module.weight.element_size() == 1]
    for name in names:
        module = model.get_submodule(name)
        weight = _dequant_fp8_weight(
            module.weight.to(device),
            module.weight_scale_inv.to(device),
            block_size=tuple(module.block_size or module.weight.shape),
            dtype=dtype,
        ).to(module.weight.device)
        linear = torch.nn.Linear(
            module.in_features, module.out_features,
            bias=module.bias is not None, device="meta", dtype=dtype,
        )
        linear.weight = torch.nn.Parameter(weight, requires_grad=False)
        if module.bias is not None:
            linear.bias = torch.nn.Parameter(
                module.bias.to(dtype), requires_grad=False)
        model.set_submodule(name, linear)

    hf_quantizer = getattr(model, "hf_quantizer", None)
    if hf_quantizer is not None:
        hf_quantizer.remove_quantization_config(model)


@register_opt("fp8")
def apply_fp8(runtime: "Runtime", params: dict[str, Any]) -> dict[str, Any]:
    """No-op — real FP8 ModelOpt work happens in the model loader."""
    target = params.get("target", "transformer")
    return {"target": target, "applied_at_load_time": True}


@register_opt("nvfp4")
def apply_nvfp4(runtime: "Runtime", params: dict[str, Any]) -> dict[str, Any]:
    """No-op — real NVFP4 ModelOpt work happens in the model loader."""
    target = params.get("target", "transformer")
    return {"target": target, "applied_at_load_time": True}

# Qwen3.8-27B - Windows ML HIP

## Input and environment

- ONNX source: Hugging Face `amd/Qwen3.8-27B_gpuep_1.0_gpu_128`,
  revision `3d00750aaa18e3e09e0b271a82e7762a4586718f`.
- Tokenizer source: `Qwen/Qwen3.8-27B`,
  revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
- Windows, Python 3.11.9 and the pinned packages in `requirements.txt`.
  Allow approximately 200 GB of working space.

## Model creation

1. Download the pinned split ONNX export, already quantized INT4/block 128.
2. Lower 48 FP32 Softplus nodes using the rounding-corrected stable transform
   in `hip65_compat.py`; do not use a naive overflowing Exp/Log replacement.
3. Rename decoder `text.onnx` to `model.onnx` and its external weight
   reference to `model.onnx.data`. Preserve embedding, vision and learned weights.
4. Set context/search length to 16,384 and component provider options to
   `AMDGPUExecutionProvider` with `profile=hip`, as specified in `qwen38.json`.
5. Create the base ZIPs and apply the canonical tokenizer repair specified by
   `qwen38-canonical-tokenizer.json`.
6. Set `search.chunk_size=512` in `model.onnx.data.zip` using
   `qwen3.8-27b-chunk512.json`; preserve other archive members.

Run from this model's recipe directory with a new output directory:

```powershell
py -3.11 -m venv C:\mlperf-build\qwen38-hip-env
C:\mlperf-build\qwen38-hip-env\Scripts\python.exe -m pip install -r .\reproduction\requirements.txt
C:\mlperf-build\qwen38-hip-env\Scripts\python.exe .\reproduction\rebuild.py --output C:\mlperf-build\qwen38-hip
```

The output `model` directory contains `model.onnx`, `model.onnx.data.zip` and
`tokenizer.zip`, pinned by `submission.json`. See reference H5 in the primary
`recipes/README.md` for support filenames.

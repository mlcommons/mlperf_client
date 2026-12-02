# Qwen3.6-35B-A3B - Windows ML HIP

## Input and environment

- ONNX source: Hugging Face `amd/Qwen3.6-35B-A3B_gpuep_1.0_gpu_128`,
  revision `061f05d3b6bd2350b274e11c3bc7975251732269`.
- Tokenizer source: `Qwen/Qwen3.6-35B-A3B`,
  revision `995ad96eacd98c81ed38be0c5b274b04031597b0`.
- Windows, Python 3.11.9 and the pinned packages in `requirements.txt`.
  Allow approximately 200 GB of working space.

## Model creation

1. Download the pinned AMD ONNX export: RTN INT4/group 32 with FP16
   activations, vision and embedding. Do not requantize the weights.
2. Use `embedding.onnx` as the `model.onnx` entry point; retain decoder
   `text.onnx`. Lower 30 FP32 Softplus nodes while preserving Sigmoid,
   MatMulNBits, quantized MoE operators and learned weights.
3. Apply the HIP decoder and GenAI metadata in `qwen36.json`.
4. Derive the special-token map from the source tokens and create the base
   ZIPs with the specified CRLF JSON, ZIP64 and compression settings.
5. Replace only the tokenizer pre-tokenizer using
   `qwen36-canonical-tokenizer.json`; preserve all export special-token IDs.
6. Set `search.chunk_size=512` in `model.onnx.data.zip` using
   `qwen3.6-35b-a3b-chunk512.json`; preserve other archive members.

Run from this model's recipe directory with a new output directory:

```powershell
py -3.11 -m venv C:\mlperf-build\qwen36-hip-env
C:\mlperf-build\qwen36-hip-env\Scripts\python.exe -m pip install -r .\reproduction\requirements.txt
C:\mlperf-build\qwen36-hip-env\Scripts\python.exe .\reproduction\rebuild.py --output C:\mlperf-build\qwen36-hip
```

The output `model` directory contains `model.onnx`, `model.onnx.data.zip` and
`tokenizer.zip`, pinned by `submission.json`. See reference H4 in the primary
`recipes/README.md` for support filenames.

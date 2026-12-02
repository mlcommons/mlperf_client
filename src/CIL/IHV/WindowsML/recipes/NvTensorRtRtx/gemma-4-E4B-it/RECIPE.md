# Gemma 4 E4B - Windows ML NvTensorRtRtx

## Public inputs

The only model input is Hugging Face `google/gemma-4-E4B-it` at immutable
revision `ee0ef6023621cff504d758262d4e04895a5af4a2`. `sources.json` records
the byte lengths and SHA-256 hashes of the raw checkpoint, model configuration,
tokenizer, chat template and processor configuration. Download access requires
accepting the Gemma model terms. No exported ONNX model or architecture archive
is needed.

Use Windows x64, Python 3.12 and the public package versions in
`requirements.txt`. Model export uses fake tensors; learned parameters are read
from the safetensors checkpoint in CPU chunks, without loading the complete
PyTorch model into memory.

## Build

From this recipe directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe .\build.py --output .\generated
```

The output directory must not already exist. `--cache-dir` selects the Hugging
Face download cache. `--source-dir` and `--tokenizer-dir` can supply existing
copies of the pinned public files; the same full-file integrity checks apply.

## Generation steps

1. `build.py` downloads and validates the pinned public checkpoint.
   `architecture.py` exports the public Transformers Gemma4 decoder and vision
   classes using `torch.onnx.export`. Its concat-KV wrapper retains all 42
   decoder layers and the 24 independent KV caches; the remaining layers share
   the last cache of their attention type. Vision sequence operations are
   rewritten to standard ONNX `Split` operations.
2. Construct the FP16 token and per-layer embedding graph with ONNX Python
   operators. Split the 262,144-row per-layer table into four exact
   65,536-row, 10,752-column views. Inject actual image features before the
   context-dependent per-layer projection. Tie the vocabulary head to the
   public token embedding and select the last hidden token before projecting.
3. Generate all floating parameters and quantize the 259 attention, MLP and
   vocabulary projections with signed reference Q4_0, block size 32, axis 0.
   Select the first signed absolute maximum per block, divide it by `-8` in
   FP32 and use FP32 inverse-scale arithmetic. Store FP16 scales and pack
   adjacent output-row nibbles for symmetric ONNX QDQ. Per-layer gating and
   embedding projections and the vision encoder remain FP16.
4. Generate full text RoPE with dimension 512, theta 1,000,000 and partial
   factor 0.25, and sliding text RoPE with dimension 256 and theta 10,000,
   using Torch CPU FP32 arithmetic. Store vision RoPE in FP16 and pooling
   bins in INT64. Allocate external tensors at 4,096-byte boundaries.
5. `runtime.py` embeds the public chat template in `tokenizer_config.json`
   and changes the image token budget to 256. Generate a `gemma4` OGA
   configuration with audio disabled, context length 16,384,
   `search.chunk_size` 2,048, concat-KV caches and `NvTensorRtRtx` profiles.
   Write flat ZIP64 weight archives using stored compression and a separate
   deflated tokenizer/runtime archive. `model.json` declares the output layout.

## Outputs

`decoder.onnx`, `embedding.onnx`, `vision.onnx`, `text.onnx.data.zip`,
`vision.onnx.data.zip` and `tokenizer.zip`. The weight archives contain
`text.onnx.data` and `vision.onnx.data`, respectively.
Unarchived external-data and metadata files are also retained in `model`.
`source_info.json` records the public source pin and conversion settings.

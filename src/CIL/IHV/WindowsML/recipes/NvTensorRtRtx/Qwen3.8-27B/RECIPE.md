# Qwen3.8-27B - Windows ML NvTensorRtRtx

## Input and environment

- Raw model: Hugging Face `Qwen/Qwen3.8-27B`,
  revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
- Quantized model: `unsloth/Qwen3.8-27B-GGUF`,
  revision `4ca720788d1e01f1bff70c033e0d0028fd02e502`.
  Use `Qwen3.8-27B-Q4_0.gguf`; its hash is recorded in `source_info.json`.
- Public exporter: `onnxruntime/mobius`,
  revision `b913b231262669006d0a7a657764fca2aade1bc8`.
- Windows x64, Git and Python 3.12. Install `requirements.txt` from the
  parent directory and `requirements-export.txt` from this directory.
  Graph export and parameter generation run on CPU.

## Model creation

1. Construct the decoder with the public Mobius Qwen3.5-family model
   definition and the pinned checkpoint configuration. Use FP32
   post-gated RMS normalization and Swish activations; lower selected
   projections to INT4 QDQ and select the final hidden token before logits.
   Construct the connected embedding graph in `export_graphs.py`.
2. Read floating and inline parameters, embeddings and RoPE buffers from
   the raw checkpoint. Apply the mapped transposes and BF16-to-FP16
   conversions; create absent convolution biases as zeros.
3. Preserve the codes and scales of 344 Q4_0 projections from the public
   GGUF, repacking them as signed INT4 QDQ with block size 32.
4. For the other 56 projections stored in higher or asymmetric precision in
   the GGUF, and for the language-model head, quantize the raw checkpoint
   tensors with reference Q4_0. Select the first signed absolute maximum
   and compute the scale as that value divided by `-8` in FP32. Use FP32
   inverse-scale arithmetic and FP16 stored scales. Pack adjacent
   output-row nibbles for ONNX QDQ.
5. Restore GatedDeltaNet value-head ordering in the QKV and Z projections:
   16 key heads, 48 value heads and head dimension 128. Leave Q/K rows
   unchanged. The head mapping is recorded in `source_info.json`.
6. Export the public Transformers `Qwen3_5VisionModel` and checkpoint
   weights through the patch-position and axial-RoPE wrapper in `vision.py`.
   Specialize eight images at 1376 by 768 pixels and replace each attention
   block with eight independent `MultiHeadAttention` calls.
7. Store external parameters at 4096-byte-aligned offsets in
   `text.onnx.data` and `vision.onnx.data`. Archive each weight file separately.
8. Copy the public tokenizer, template and preprocessor files. Generate
   `processor_config.json` and `genai_config.json` with `runtime.py`, using
   a 16384-token context, connected image embeddings and `NvTensorRtRtx`.
   Package these files in `tokenizer.zip`.

GenAI chunking was used with a chunk size of 1024 tokens.

## Build

From the `NvTensorRtRtx` directory, create the Python environment described
in `README.md`, then run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt -r .\Qwen3.8-27B\requirements-export.txt
.\.venv\Scripts\python.exe .\Qwen3.8-27B\build.py --output C:\model-builds\qwen38
```

`build.py` downloads the pinned public exporter into the output directory
and constructs all graphs from Python source. No prebuilt ONNX graph or
binary recipe asset is required. The GGUF is only a quantized source input;
the output is an ONNX model. `sources.json` pins the inputs; `model.json`
defines the model's file layout.

## Outputs

`decoder.onnx`, `embedding.onnx`, `vision.onnx`, `text.onnx.data.zip`,
`vision.onnx.data.zip` and `tokenizer.zip`. The weight archives contain
`text.onnx.data` and `vision.onnx.data`, respectively.
`source_info.json` records the public source pins and conversion settings.

# Qwen3-8B - Windows ML NvTensorRtRtx

## Input and environment

- Hugging Face model `Qwen/Qwen3-8B`,
  revision `b968826d9c46dd6066d109eabc6255188de91218`.
- Calibration dataset `Salesforce/wikitext`, configuration `wikitext-2-raw-v1`,
  train split, revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
- Windows x64, Python 3.12 and an NVIDIA GPU. Use separate export and
  quantization environments: ONNX Runtime GenAI 0.17.1 for export and
  NVIDIA ModelOpt 0.47.0 with ONNX Runtime GPU 1.30.0 for quantization.
  The GPU environment uses CUDA 13 and cuDNN 9.

## Model creation

1. Export the pinned model to FP16 ONNX with the GenAI model builder,
   selecting `NvTensorRtRtx`. Keep the source
   tokenizer and the exported GroupQueryAttention graph.
2. Join nonempty calibration texts with two newlines. Tokenize without added
   special tokens and take the first 32 contiguous 512-token examples,
   without random sampling. Use empty past-KV inputs and head dimension 128.
3. Apply ModelOpt AWQ-lite weight-only quantization on CUDA device 0:
   signed symmetric INT4, block size 128 and no zero point. Quantize all
   projections, including the language-model head; do not enable mixed
   precision or exclude nodes.
4. Keep the quantized ONNX graph unchanged. Its default-domain
   `SimplifiedLayerNormalization` operators require NVIDIA/ORT support.
5. Set the generated runtime context and maximum length to 16,384 tokens
   without changing the exported decoder parameters. Copy the public
   tokenizer files, set `tokenizer_class` to `PreTrainedTokenizerFast`,
   and retain the generated `chat_template.jinja`.
6. Store external weights as `model.onnx.data` in `model.onnx.data.zip`.
   Package the tokenizer files, template and generated `genai_config.json`
   together in `tokenizer.zip`. No bundled binary template is required.

GenAI chunking was used with a chunk size of 2048 tokens.

## Build

From the `NvTensorRtRtx` directory, create the export and quantization
environments described in `README.md`, then run:

```powershell
.\.quantize-env\Scripts\python.exe .\Qwen3-8B\build.py --output C:\model-builds\qwen3 --export-python .\.export-env\Scripts\python.exe
```

`build.py` downloads and checks the pinned source and calibration files,
exports FP16 ONNX, runs AWQ-lite and creates the runtime archives.
`sources.json` pins its inputs; `model.json` defines the model's file layout.

## Outputs

`model.onnx`, `model.onnx.data.zip` and `tokenizer.zip`.
`source_info.json` records the public source pins and conversion settings.

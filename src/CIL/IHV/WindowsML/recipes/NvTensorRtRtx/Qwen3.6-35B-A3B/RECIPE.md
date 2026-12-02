# Qwen3.6-35B-A3B - Windows ML NvTensorRtRtx

## Input and environment

- Raw Hugging Face model `Qwen/Qwen3.6-35B-A3B`,
  revision `995ad96eacd98c81ed38be0c5b274b04031597b0`.
- Public Hugging Face vision export
  `amd/Qwen3.6-35B-A3B_gpuep_1.0_gpu_128`,
  revision `061f05d3b6bd2350b274e11c3bc7975251732269`.
  Download `vision.onnx`, `vision.onnx.data`, `genai_config.json` and
  `processor_config.json` from that revision.
- Windows x64, Python 3.12 and the packages pinned in the parent
  `requirements.txt` and this directory's `requirements-export.txt`.
  Model generation runs on CPU.

## Model creation

1. Export the raw checkpoint with ONNX Runtime GenAI 0.17.1, selecting
   `NvTensorRtRtx`, INT4, symmetric default RTN, block size 32 and
   `exclude_embeds=false`. Keep all 40 decoder layers and 256 experts per layer.
   The exporter uses block-128 BF16 arithmetic for the packed expert tensors.
2. Apply `customize.py`: reconnect shared/routed expert residuals, lower the
   fused gated-normalization, linear-attention gate, rotary and gated-add
   operators, and use standard RMS normalization. Separate the token table
   into the connected image-token embedding graph and select the final
   hidden token before the language-model head.
3. Apply `vision.py` to the public vision graph. Fix the image geometry at
   1376 by 768 pixels, replace each packed-attention loop with a per-image
   `MultiHeadAttention` call, and clone the graph for eight independent images.
   Share its initializers and concatenate the image features.
4. Preserve the generated `model.onnx.data` and public `vision.onnx.data`.
   Package only the decoder, embedding and vision components; auxiliary
   exporter graphs are not runtime inputs.
5. Apply `runtime.py` to the public exporter metadata. Normalize the
   tokenizer class, generate the NVIDIA provider/profile settings, use a
   16384-token context, and configure the connected image processor.
6. Archive each weight file separately. Package tokenizer files,
   `chat_template.jinja`, `processor_config.json` and `genai_config.json`
   in `tokenizer.zip`.

GenAI chunking was used with a chunk size of 4096 tokens.

## Build

From the `NvTensorRtRtx` directory, create the base environment described
in `README.md` and the separate GenAI export environment:

```powershell
py -3.12 -m venv .export-env
.\.export-env\Scripts\python.exe -m pip install -r .\Qwen3.6-35B-A3B\requirements-export.txt
.\.venv\Scripts\python.exe .\Qwen3.6-35B-A3B\build.py --output C:\model-builds\qwen36 --export-python .\.export-env\Scripts\python.exe
```

`build.py` downloads and checks the pinned public inputs, runs the exporter,
and creates all runtime graphs and archives. No bundled binary template or
previous model package is required. `sources.json` pins the inputs;
`model.json` defines the output file layout.

## Outputs

`model.onnx`, `embedding.onnx`, `vision.onnx`, `model.onnx.data.zip`,
`vision.onnx.data.zip` and `tokenizer.zip`.
The weight archives contain `model.onnx.data` and `vision.onnx.data`,
respectively. `source_info.json` records the public sources and build settings.

# Executable NVIDIA Windows ML/OGA model recipes

These recipes produce ONNX graphs, external weights and runtime/tokenizer
archives for `NvTensorRtRtx`. No model weights are stored in this directory.
Inputs are downloaded from pinned public Hugging Face revisions and checked
against the sizes and SHA-256 hashes in each model's `sources.json`.

| Model directory | Entry point | GenAI chunk size |
|---|---|---:|
| `Qwen3-8B` | `build.py` | 2048 |
| `Qwen3.6-35B-A3B` | `build.py` | 4096 |
| `Qwen3.8-27B` | `build.py` | 1024 |
| `gemma-4-E4B-it` | `build.py` | 2048 |

Run the commands below from this directory. Use Windows x64, Python 3.12
and a new output directory for each build. Allow approximately 200 GB of
working space per model. Preserve this directory's layout: each model's
entry point imports `common.py`, and Qwen3.8 also uses the local source
reader in `gguf.py`.

## Base environment

Create an environment with the public packages in `requirements.txt`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

## Qwen3.6

Create a separate environment for the public GenAI exporter:

```powershell
py -3.12 -m venv .export-env
.\.export-env\Scripts\python.exe -m pip install -r .\Qwen3.6-35B-A3B\requirements-export.txt
.\.venv\Scripts\python.exe .\Qwen3.6-35B-A3B\build.py --output C:\model-builds\qwen36 --export-python .\.export-env\Scripts\python.exe
```

The decoder and embedding use the pinned Qwen checkpoint and public GenAI
exporter. The vision graph, learned data and processor inputs are downloaded
from the pinned public Hugging Face revision in `sources.json` and customized
by the Python scripts.

## Qwen3.8 and Gemma4

Install the selected model's additional packages, then run its build command:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\Qwen3.8-27B\requirements-export.txt
.\.venv\Scripts\python.exe .\Qwen3.8-27B\build.py --output C:\model-builds\qwen38
.\.venv\Scripts\python.exe -m pip install -r .\gemma-4-E4B-it\requirements.txt
.\.venv\Scripts\python.exe .\gemma-4-E4B-it\build.py --output C:\model-builds\gemma4
```

Parameter generation runs on CPU. Qwen3.8 uses Git to obtain its pinned
public exporter source. It reads a pinned public quantized
checkpoint as one input and repacks its projection weights into ONNX INT4;
it does not generate a GGUF runtime model.

Gemma requires Hugging Face access under the Gemma model terms. Authenticate
the Hugging Face client separately before downloading that checkpoint.
Do not store credentials in the recipe files.

## Qwen3-8B

This model uses separate GenAI export and ModelOpt quantization environments.
Use at least 64 GB of system RAM and an NVIDIA GPU with approximately 20 GB
of available VRAM. Run this calibration without another model build competing
for host or GPU memory. CUDA 13 and cuDNN 9 must be available to ONNX Runtime
GPU; put their Windows DLL directories on `PATH`.

```powershell
py -3.12 -m venv .export-env
.\.export-env\Scripts\python.exe -m pip install -r .\Qwen3-8B\requirements-export.txt
py -3.12 -m venv .quantize-env
.\.quantize-env\Scripts\python.exe -m pip install -r .\Qwen3-8B\requirements-quantize.txt
.\.quantize-env\Scripts\python.exe -m pip install onnxruntime-gpu==1.30.0
.\.quantize-env\Scripts\python.exe .\Qwen3-8B\build.py --output C:\model-builds\qwen3 --export-python .\.export-env\Scripts\python.exe
```

The final ORT installation replaces ModelOpt's older ORT dependency with the
version required by the exported GroupQueryAttention graph.

## Build inputs and outputs

- Qwen3.8 constructs its decoder from pinned public Mobius source and its
  vision encoder from public Transformers classes. Gemma4 exports public
  Transformers classes. Their Python customizations also construct connected
  embeddings and runtime configuration.
- `sources.json` pins the downloadable raw, quantized and tokenizer inputs.
- `model.json` defines the graph filenames, external-weight storage sizes
  and runtime metadata files used by the generator.
- Each build writes to its output's `model` subdirectory. Weight archives and
  `tokenizer.zip` have flat, deterministic ZIP64 layouts. Weight entries are
  stored uncompressed; tokenizer/runtime entries use DEFLATE. The GenAI
  configuration in `tokenizer.zip` contains the model's documented chunk size.
- Existing output directories and mismatching input hashes are errors.
- No binary templates or pretrained model files are bundled with the recipes.

`--cache-dir` selects a Hugging Face cache. `--source-dir` and
`--tokenizer-dir` can reuse complete pinned inputs already on disk where
supported. Qwen3.6 accepts `--vision-dir` for its public Hugging Face vision
and processor inputs.
Qwen3.8 also accepts `--quantized-dir` for its pinned quantized input.
The default commands download all required inputs; an older ONNX model or
artifact package is not a prerequisite.

The upstream model licenses and access terms apply to generated weights.
ONNX graph documentation and producer strings are not model parameters.

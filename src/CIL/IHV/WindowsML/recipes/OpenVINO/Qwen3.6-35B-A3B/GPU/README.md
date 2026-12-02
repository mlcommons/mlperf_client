# Qwen3.6-35B-A3B - Windows ML OpenVINO GPU

## Input and environment

Use Hugging Face `OpenVINO/Qwen3.6-35B-A3B-int4-ov`,
revision `33648de852df51faf681ec3930ba72b58fa0eae5`. The IR is already quantized;
its architecture is `qwen3_5_moe`. Do not retrain, requantize or export PyTorch
weights. Use the five required IR XML/BIN pairs, tokenizer/configuration files
and model license; source tokenizer/detokenizer IR, MTP and video are not used.
`source.json` specifies the selected files: LFS files use SHA-256 and ordinary
Git files use Git blob SHA-1, both pinned to the full source revision.

Build environment: Windows x64, CPython 3.12, OpenVINO 2026.4.1, NumPy 2.5.4,
ONNX 1.23.2 and huggingface-hub 2.2.0. Allow 64 GB RAM and about 100 GB disk.
No GPU, WinML DLL, Torch, Transformers, Optimum or NNCF is needed for conversion.

## Build commands

Run from the directory containing `recipe.py` and its support files:
`OpenVINO/Qwen3.6-35B-A3B/GPU/recipe` under the repository's recipes directory.
The build-file reference list is in the primary `recipes/README.md`.

Create the build environment using the full dependency lock:

```powershell
py -3.12 -m venv C:\qwen-build\venv
C:\qwen-build\venv\Scripts\python.exe -m pip install -r .\requirements-lock.txt
```

Download and build the model in one step:

```powershell
C:\qwen-build\venv\Scripts\python.exe .\recipe.py build --source C:\qwen-build\source --work C:\qwen-build\intermediate --output C:\qwen-build\output
```

To populate the pinned source cache separately, use
`recipe.py download --source C:\qwen-build\source`. With that cache populated,
the offline build is:

```powershell
C:\qwen-build\venv\Scripts\python.exe .\recipe.py build --offline --source C:\qwen-build\source --work C:\qwen-build\intermediate-offline --output C:\qwen-build\output-offline
```

Keep source, work, output and recipe directories distinct and non-nested.
Use new work/output directories; nonempty directories are rejected. Offline
mode still requires the pinned source files and model license.

## Graph construction

1. **Decoder:** preserve the stateful decoder, KV/recurrent variables and sinks.
   Accept GenAI mRoPE positions of shape `[3, 1, sequence]`. Derive physical
   text positions from the attention-mask sum and embedding sequence length,
   then concatenate them with the three axes for the source's four-axis
   interface. Replace `beam_idx` with constant zero: batch one, one beam.
2. **Embedding:** preserve the source table; accept `input_ids` and flattened
   `image_features`. Use a cumulative image-token index to substitute image
   features. Prepend a zero dummy feature for text-only inputs.
3. **Vision:** fuse patch embedding, learned positional embedding and merger
   graphs. Precompute bilinear positional interpolation, merge-order
   permutation and axial rotary positions for 1376x768 images. Each image has
   4,128 patches and 1,032 visual tokens. A TensorIterator handles 1-8 images
   independently; input rows are bounded to `[4128..33024, 1536]`.
4. **Serialization:** use `ov.serialize`, not `ov.save_model` with default
   FP16 compression. Preserve source constants by element type, shape and raw
   bytes; do not decompress/requantize weights. XML/BIN layout may change.
5. **ONNX wrappers:** wrap each role in one `com.microsoft::EPContext` node
   referencing its XML, with `embed_mode=0`, ONNX IR 10, opset 21 and OpenVINO
   GPU selection. Execution remains OpenVINO IR, not transformer ONNX operators.

## Native metadata and output

Derive decoder dimensions/type from the source configuration. Normalize the
tokenizer class to `PreTrainedTokenizerFast`; derive added-token metadata and
`vocab.json` / `merges.txt` from the source tokenizer's BPE model. Use the native
GenAI processor template rather than the Transformers processor schema.

All roles run on GPU with CPU fallback and ORT graph optimization disabled.
The decoder uses `OpenVINO`, `enable_causallm=True`; embedding and vision use
`OpenVINOExecutionProvider`, `enable_causallm=False`. Both names resolve to the
same EP. Native runtime metadata targets GenAI 0.17.0.

Set context/search length to 16,384, greedy decoding, one beam, source EOS
`[248046, 248044]` and `search.chunk_size=1024`. Chunking is for text-only
prefill, not image-bearing mRoPE prefill or the maximum response length.

Write one logical model under the output's `model` directory:

| File | Contents |
|---|---|
| `decoder.onnx`, `embedding.onnx`, `vision.onnx` | Separate EPContext wrappers. |
| `text.onnx.data.zip` | Exactly `decoder.xml`, `decoder.bin`, `embedding.xml`, `embedding.bin`. |
| `vision.onnx.data.zip` | Exactly `vision.xml`, `vision.bin`. |
| `tokenizer.zip` | GenAI/config/tokenizer/processor/chat-template data and model license. |

The IR archives use ZIP_STORED/ZIP64 with fixed member order and timestamps.
Keep intermediates out of the runtime model directory.
`source_info.json` beside this document records the source and final chunk
setting. See reference O2 in the primary `recipes/README.md`.

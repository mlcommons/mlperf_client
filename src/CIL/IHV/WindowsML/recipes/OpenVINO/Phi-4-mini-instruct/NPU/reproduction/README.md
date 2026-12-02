# Phi-4 Mini Instruct - Windows ML OpenVINO NPU

## Required inputs

Supply the original XML/tokenizer ZIP and a separate `openvino_model.bin`.
`submission.json` pins their sizes and hashes. The BIN is 2,229,427,201 bytes
and is not in the source ZIP. Public acquisition locations for these inputs
are not supplied, so this is not yet a public source-to-model recipe.

Use Python 3.11+ and the pinned ONNX dependency in `requirements.txt`.

## Model creation

1. Keep the quantized OpenVINO XML and BIN unchanged.
2. Create `openvino_model.onnx` with one `com.microsoft::EPContext` node:
   external XML, `embed_mode=0`, `DeviceClass=NPU`, SDK annotation `2026.3`,
   ONNX IR 10, standard opset 17 and `com.microsoft` opset 1.
3. Derive `genai_config.json` from source tokenizer metadata: Phi3 type,
   32 layers, hidden size 3072, 24 attention heads, 8 KV heads, head size 128,
   vocabulary 200064 and context/search length 131072. Retain EOS
   `[200020, 199999]`; use OpenVINO NPU with `enable_causallm=True` and
   disabled ORT graph optimization.
4. Put the BIN, XML and GenAI configuration in `openvino_model.zip`;
   retain `IHV-OV-tokenizers.zip` unchanged.
5. Copy the hash-pinned configuration templates from `package-configs`.
   Their filenames and bytes are required by `rebuild.py`.

Once the required inputs are available, run from this directory:

```powershell
python -m pip install -r .\requirements.txt
python .\rebuild.py --source-zip C:\mlperf-input\source.zip --weights C:\mlperf-input\openvino_model.bin --output C:\mlperf-build\phi4-openvino-npu
```

Use a new output directory outside this recipe and the input directories.
This packages existing IR weights; it does not export or requantize them.
See reference O1 in the primary `recipes/README.md`.

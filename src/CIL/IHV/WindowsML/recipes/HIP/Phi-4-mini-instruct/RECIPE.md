# Phi-4 Mini Instruct - Windows ML HIP

## Input and environment

Use the public MLPerf Windows ML HIP payloads pinned by `public-sources.json`.
This is packaging of an existing ONNX model, not a raw-weight export or a new
quantization. Windows and Python 3.11.9 are required; the helper uses only the
Python standard library.

## Model creation

1. Download `model.onnx`, `model.onnx.data.zip` and `tokenizer.zip` from the
   public locations in `public-sources.json`.
2. Check their pinned sizes and SHA-256 identities.
3. Copy the three payloads unchanged to the output `model` directory.

Run from this model's recipe directory with a new output directory:

```powershell
py -3.11 .\reproduction\rebuild.py --output C:\mlperf-build\phi4-hip
```

`submission.json` pins the output files. See reference H2 in the primary
`recipes/README.md` for support filenames.

# Qwen3-8B - Windows ML HIP

## Input and environment

Use the public MLPerf Windows ML HIP payloads pinned by
`qwen3-public-payload-sources.json`. This starts from an exported ONNX model,
not raw weights. Windows and Python 3.11.9 are required; the helpers use only
the Python standard library.

## Model creation

1. Download the three source payloads and check their pinned SHA-256 identities.
2. Keep `model.onnx` and `model.onnx.data.zip` unchanged.
3. Set `search.chunk_size=512` in `genai_config.json` inside `tokenizer.zip`,
   using `qwen3-8b-chunk512.json` and `configure_public_hip_search.py`.
   Preserve all other members and ZIP64 metadata.
4. Write the three output payloads under `model`.

Run from this model's recipe directory with a new output directory:

```powershell
py -3.11 .\reproduction\rebuild.py --output C:\mlperf-build\qwen3-hip
```

`submission.json` pins the output files. See reference H3 in the primary
`recipes/README.md` for support filenames.

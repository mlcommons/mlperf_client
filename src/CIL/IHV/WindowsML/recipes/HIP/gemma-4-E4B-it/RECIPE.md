# Gemma 4 E4B - Windows ML HIP

## Input and environment

Start from the public Hugging Face bucket `edelaye/gemma-4-E4B-it-fp16-int4-kquant`,
an ONNX export of `google/gemma-4-E4B-it`. `gemma4.json` pins file sizes, Xet
content identities and SHA-256 hashes; the bucket has no Git revision.
This recipe starts from that export, not from raw Google weights.

Use Windows, Python 3.11.9, Windows PowerShell 5.1 and Git. Install the pinned
packages in `requirements.txt`; allow approximately 200 GB of working space.
Keep `LICENSE` and `NOTICE` with redistributed model files.

## Model creation

1. Download the pinned FP16/INT4 K-quant export (4 bits, block size 32).
2. Flatten decoder, embedding, vision and audio filenames and update external
   data references without changing learned weight bytes.
3. Convert 42 Attention nodes to GQA, with independent per-layer caches for
   shared-KV layers. Keep 35 local-window-512 layers and seven global layers.
4. Apply the Mobius GQA rule pinned to
   `d69efe03a9f4c1ada744bc31dd01077a710b3c39`, remove unused nodes and use rank-one
   INT32 sequence lengths. Preserve the INT4 MatMulNBits operators.
5. Limit vocabulary projection to the last 32 rows, gather the final logit row
   and preserve soft-capping.
6. Set context to 16,384 and HIP decoder options. Remove tokenizer `backend`
   and select `PreTrainedTokenizerFast`, preserving the public chat template.
7. Package `model.onnx`, `model.onnx.data.zip` and `tokenizer.zip` using the
   serialization and output hashes in the JSON locks.

Run from this model's recipe directory with a new output directory:

```powershell
py -3.11 -m venv C:\mlperf-build\gemma-hip-env
C:\mlperf-build\gemma-hip-env\Scripts\python.exe -m pip install -r .\reproduction\requirements.txt
C:\mlperf-build\gemma-hip-env\Scripts\python.exe .\reproduction\rebuild.py --output C:\mlperf-build\gemma-hip
```

Outputs are under `C:\mlperf-build\gemma-hip\model`. `rebuild.py` orchestrates
download, transformation and packaging; `submission.json` pins the outputs.
See reference H1 in the primary `recipes/README.md` for support filenames.

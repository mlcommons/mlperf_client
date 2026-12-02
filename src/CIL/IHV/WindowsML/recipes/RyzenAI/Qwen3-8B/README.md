# Qwen3-8B - Windows ML RyzenAI NPU

## Input and environment

Download Hugging Face `amd/Qwen3-8B-awq-quant-onnx`, including LFS files, at
revision `01a4a6abba6ec91ec108ae5799a148c612060213` into `qwen3-8B`.
Use Windows 11 x64, Ryzen AI Software 1.8.0 and its `ryzen-ai-1.8.0` environment
with `ryzenai-onnx-utils` and `ryzenai-dynamic-dispatch` 1.8.0. The optimizer
also requires the AMD NPU driver's XRT DLLs.

## Model creation

1. Optimize the existing AWQ weights without requantization, using eager NPU
   prefill, fused NPU token generation and 16,384-token context:

   ```text
   onnx_utils -v optimize --input-model "qwen3-8B/model.onnx" --output-model "qwen3-8b-full/model.onnx" --force llm --prefill npu_eager --token npu_fusion --model-type qwen3-8b --chunk-prefill --flash-mha --no-page-attention --max-seq-len 16384 --attributes enable_flat_kv=true split_ext_buf=false --no-jit
   ```

2. Set ONNX IR 14 to IR 13 without reserializing the graph. The file must start
   with bytes `08 0E`; change only the second byte to `0D`:

   ```python
   from pathlib import Path
   path = Path("qwen3-8b-full/model.onnx")
   data = bytearray(path.read_bytes())
   assert data[:2] == b"\x08\x0e"
   data[1] = 0x0D
   path.write_bytes(data)
   ```

3. Keep `model.onnx.data`, `model.pb.bin` and the generated `cache` files.
   Copy the complete `dyn_bins.zip` from the environment's
   `Lib\site-packages\ryzenai_dynamic_dispatch` into `cache`. Do not substitute
   a model-filtered kernel archive.
4. Start from the source `genai_config.json`. Set `model.context_length` and
   `search.max_length` to 16384, and `search.chunk_size` to 4096. Use this
   decoder provider configuration:

   ```json
   {
     "RyzenAI": {
       "hybrid_opt_max_seq_length": "4096",
       "external_data_file": "model.pb.bin",
       "hybrid_opt_chunk_context": "1",
       "hybrid_opt_chunk_context_threshold": "1",
       "hybrid_opt_chunk_flash_mha": "1",
       "hybrid_opt_npu_read_ahead": "-1",
       "hybrid_opt_token_backend": "npu"
     }
   }
   ```

5. Preserve source tokenizer files. Put `tokenizer.json`,
   `tokenizer_config.json`, `vocab.json` and `added_tokens.json` in `tokenizer.zip`.
   Keep the GenAI configuration and NPU dependencies beside the model graph.

The chunk size must not exceed the 4096-token per-call prefill limit. Do not add
`flattened_kv` or `fusion_opt_io_bind_kv_cache` options; GenAI 0.17.0 rejects them.
See reference R1 in the primary `recipes/README.md`.

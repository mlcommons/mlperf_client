# Deep Research Scenario Tools

Local RAG helpers used by the deep-research agent prompts: convert documents to text, embed them into a FAISS + SQLite store, then run similarity queries.

## Tools

| Script | Role |
| --- | --- |
| `dr_embed.py` | Convert files to markdown, chunk, embed with BGE ONNX, insert into `demo_collection` |
| `dr_query.py` | Embed a query and search the collection; prints JSON results |
| `dr_utils.py` | Shared FAISS/SQLite client and `BAAI/bge-small-en-v1.5` ONNX embedding helper |

**Supported input formats** (via `dr_embed.py`): `.pdf`, `.html`/`.htm`, `.txt`, `.md`

Sample corpus lives under `data/` (`pdf/`, `html/`, `md/`, `txt/`). Indexes are written under `../temp/faiss_demo/`.

## Install

From this directory:

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install -r dr_requirements.txt
# pymupdf4llm lists pymupdf-layout as a hard dep; layout is unused (dr_embed disables it)
pip install --no-deps pymupdf4llm==1.28.2
```

The `BAAI/bge-small-en-v1.5` files must be placed in a `model/` folder next to `dr_utils.py` (nothing is downloaded at runtime):

```text
model/
  config.json
  tokenizer.json
  tokenizer_config.json
  special_tokens_map.json
  vocab.txt
  onnx/
    model.onnx
```

### Embedding model

- **Model:** `BAAI/bge-small-en-v1.5` by the Beijing Academy of Artificial Intelligence (BAAI)
- **Source:** [huggingface.co/BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5); the ONNX export is `onnx/model.onnx` in the same repo
- **License:** [MIT](https://huggingface.co/BAAI/bge-small-en-v1.5), as declared on the model card; see also [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding/blob/master/LICENSE). Keep the license notice with redistributed model files.

## Usage

Embed the sample corpus (recreates `demo_collection`):

```bash
python dr_embed.py --file_path "data/*/*"
```

Query:

```bash
python dr_query.py -q "self-attention complexity O(n^2) positional encoding Vaswani 2017"
python dr_query.py -q "BERT masked language model" --k 3
```

Optional embed flags: `--chunk_size` (default 200 words), `--overlap` (default 50).  
Optional query flags: `--k` (default 1), `-c`/`--collection` (default `demo_collection`).

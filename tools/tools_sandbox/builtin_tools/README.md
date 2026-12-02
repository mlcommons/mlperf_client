# Builtin Tools

CLI utilities for the tools sandbox: file conversion, patching, checksums, archiving, and lightweight text embeddings.

## Tools

| Script | Role |
| --- | --- |
| `apply_patch_b64.py` | Apply a raw unified diff with `patch-ng` |
| `build_text_embeddings.py` | Chunk files and build hashing-vectorizer embeddings (`embeddings.npy` + `metadata.json`) |
| `csv_to_json.py` | Convert CSV to a JSON array of records |
| `json_to_csv.py` | Flatten JSON (array or object) to CSV |
| `pdf_to_txt.py` | Extract Markdown-formatted PDF text (no OCR) to `.txt` |
| `txt_to_html.py` | Combine text reports from a folder into one HTML file |
| `txt_to_pdf.py` | Combine text reports from a folder into one PDF |
| `zip_folder.py` | Zip a folder or unzip an archive |
| `folder_md5.py` | Compute or verify MD5 checksums for every file in a folder |
| `file_exists.py` | Search a folder for a file by name/glob |
| `delete_temp_folder.py` | Safely delete a folder named `temp` (requires confirmation) |

Stdlib-only tools: `zip_folder.py`, `folder_md5.py`, `file_exists.py`, `delete_temp_folder.py`.

## Install

From this directory:

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install -r requirements.txt
# pymupdf4llm lists pymupdf-layout as a hard dep; layout is unused (pdf_to_txt disables it)
pip install --no-deps pymupdf4llm==1.28.2
```

## Usage examples

```bash
python pdf_to_txt.py --input report.pdf --output report.txt

python build_text_embeddings.py --input ./docs --output ./emb --recursive

python csv_to_json.py --input data.csv --output data.json
python json_to_csv.py --input data.json --output data.csv

python txt_to_html.py --input ./reports --output reports.html
python txt_to_pdf.py --input ./reports --output reports.pdf

python zip_folder.py --mode zip --input ./folder --output folder.zip
python folder_md5.py --input ./folder --manifest checksums.md5 --write
python file_exists.py --input "*.csv" --root . --recursive

python apply_patch_b64.py --patch-text-file change.diff --target path/to/file
```

Run any script with `-h` for full argument details.

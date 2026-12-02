#!/usr/bin/env python3
"""Embed text chunks from a folder of files into embeddings.npy and metadata.json.

Uses scikit-learn's HashingVectorizer, numpy and pymupdf4llm (see requirements.txt).
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from pdf_to_txt import extract_pdf_text

DEFAULT_PATTERNS = "*.txt,*.md,*.rst,*.log,*.csv,*.json,*.pdf"


def extract_text(path: Path, encoding: str) -> str:
    if path.suffix.lower() == ".pdf":
        return extract_pdf_text(path)
    return path.read_text(encoding=encoding, errors="replace")


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """Return (start, end) offsets of overlapping, fixed-size, non-blank character windows."""
    starts = range(0, max(len(text) - overlap, 1), chunk_size - overlap)
    spans = [(start, min(start + chunk_size, len(text))) for start in starts]
    return [(start, end) for start, end in spans if text[start:end].strip()]


def create_embeddings(args: argparse.Namespace, patterns: list[str]) -> tuple[int, int]:
    input_dir, output_dir = Path(args.input), Path(args.output)
    if not input_dir.is_dir():
        raise ValueError(f"input folder not found: {input_dir}")

    glob = input_dir.rglob if args.recursive else input_dir.glob
    files = sorted({path for pattern in patterns for path in glob(pattern) if path.is_file()})
    if not files:
        raise ValueError(f"no files matching {patterns!r} found in {input_dir}")

    records: list[dict[str, object]] = []
    texts: list[str] = []
    skipped: list[str] = []
    for file_path in files:
        try:
            text = extract_text(file_path, args.encoding)
        except (OSError, UnicodeError, ValueError) as error:
            skipped.append(f"{file_path}: {error}")
            continue
        for chunk_index, (start, end) in enumerate(
            chunk_text(text, args.chunk_size, args.chunk_overlap)
        ):
            texts.append(text[start:end])
            records.append(
                {
                    "id": len(records),
                    "source": str(file_path.relative_to(input_dir)),
                    "chunk_index": chunk_index,
                    "start_char": start,
                    "end_char": end,
                    "char_count": end - start,
                    "text": texts[-1],
                }
            )
    if not records:
        raise ValueError("no text chunks were produced from the matched files")

    # Stateless hashing-trick bag-of-words: signed token counts hashed into
    # `dimensions` buckets, then L2-normalized. Deterministic, no training.
    vectorizer = HashingVectorizer(
        n_features=args.dimensions, token_pattern=r"[A-Za-z0-9']+", norm="l2"
    )
    vectors = vectorizer.transform(texts)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "embeddings.npy", np.asarray(vectors.todense(), dtype=np.float32))
    metadata: dict[str, object] = {
        "config": {
            "input": str(input_dir),
            "patterns": patterns,
            "recursive": args.recursive,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "embedding_dim": args.dimensions,
            "method": "sklearn_hashing_vectorizer",
            "encoding": args.encoding,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "files_matched": len(files),
            "files_skipped": skipped,
        },
        "chunks": records,
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return len(files), len(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Extract, chunk, and embed text from a folder of files, saving "
            "embeddings.npy and metadata.json for later use with any vector store."
        )
    )
    parser.add_argument("--input", required=True, help="Folder of files to embed")
    parser.add_argument(
        "--output", required=True, help="Output folder for embeddings.npy and metadata.json"
    )
    parser.add_argument(
        "--pattern",
        default=DEFAULT_PATTERNS,
        help=f"Comma-separated glob patterns (default: {DEFAULT_PATTERNS!r})",
    )
    parser.add_argument(
        "--recursive", action="store_true", help="Search all subfolders (default: top-level only)"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=800, help="Max characters per chunk (default: 800)"
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=100,
        help="Overlapping characters between consecutive chunks (default: 100)",
    )
    parser.add_argument(
        "--dimensions", type=int, default=256, help="Embedding vector size (default: 256)"
    )
    parser.add_argument(
        "--encoding", default="utf-8", help="Text file encoding for non-PDF files (default: utf-8)"
    )
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be a positive integer")
    if not 0 <= args.chunk_overlap < args.chunk_size:
        parser.error("--chunk-overlap must be >= 0 and less than --chunk-size")
    if args.dimensions <= 0:
        parser.error("--dimensions must be a positive integer")
    patterns = [p.strip() for p in args.pattern.split(",") if p.strip()]

    print("=== Text embedding summary ===")
    print(f"input: {Path(args.input)}")
    print(f"output: {Path(args.output)}")
    print(f"pattern: {patterns}")
    print(f"recursive: {args.recursive}")
    print(f"chunk_size: {args.chunk_size}")
    print(f"chunk_overlap: {args.chunk_overlap}")
    print(f"dimensions: {args.dimensions}")

    try:
        file_count, chunk_count = create_embeddings(args, patterns)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"files_matched: {file_count}")
    print(f"chunks_embedded: {chunk_count}")
    print(f"embedding_dim: {args.dimensions}")
    print(f"embeddings_file: {Path(args.output) / 'embeddings.npy'}")
    print(f"metadata_file: {Path(args.output) / 'metadata.json'}")


if __name__ == "__main__":
    main()
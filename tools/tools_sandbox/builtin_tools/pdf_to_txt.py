#!/usr/bin/env python3
"""Extract Markdown-formatted text from PDFs without OCR."""
import argparse
import sys
from pathlib import Path

import pymupdf
import pymupdf4llm
pymupdf4llm.use_layout(False)


def extract_pdf_text(pdf_path: Path) -> str:
    """Return Markdown-formatted text from a PDF in document order."""
    if not pdf_path.is_file():
        raise ValueError(f"pdf file not found: {pdf_path}")
    try:
        text = pymupdf4llm.to_markdown(pdf_path, use_ocr=False)
    except (pymupdf.FileDataError, ValueError) as error:
        raise ValueError(f"cannot read PDF {pdf_path}: {error}") from error
    if not text.strip():
        raise ValueError(f"no text found in {pdf_path}")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract Markdown-formatted PDF text without OCR into a text file."
    )
    parser.add_argument("--input", required=True, type=Path, help="PDF report path")
    parser.add_argument("--output", required=True, type=Path, help="Output .txt path")
    args = parser.parse_args()
    if args.input.suffix.lower() != ".pdf":
        parser.error("--input must use the .pdf extension")
    if args.output.suffix.lower() != ".txt":
        parser.error("--output must use the .txt extension")

    print("=== PDF text extraction summary ===")
    print(f"input: {args.input}")
    print(f"output: {args.output}")

    try:
        document = extract_pdf_text(args.input)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(document + "\n", encoding="utf-8", newline="\n")
    except (OSError, UnicodeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"characters_written: {len(document)}")


if __name__ == "__main__":
    main()
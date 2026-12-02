#!/usr/bin/env python3
"""Combine text reports from a folder into a single PDF (ReportLab, see requirements.txt)."""
import argparse
import sys
import textwrap
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas

LINES_PER_PAGE = 64
CHARACTERS_PER_LINE = 105


def report_lines(report_paths: list[Path], encoding: str) -> list[str]:
    lines: list[str] = []
    for index, report_path in enumerate(report_paths):
        if index:
            lines.extend(["", ""])
        title = f"REPORT: {report_path.name}"
        lines += [title, "=" * min(CHARACTERS_PER_LINE, len(title))]
        for line in report_path.read_text(encoding=encoding).splitlines():
            wrapped = textwrap.wrap(
                line.expandtabs(4),
                width=CHARACTERS_PER_LINE,
                replace_whitespace=False,
                drop_whitespace=False,
                break_on_hyphens=False,
            )
            lines.extend(wrapped or [""])
    return lines


def create_pdf(args: argparse.Namespace) -> tuple[int, int]:
    if not args.input.is_dir():
        raise ValueError(f"reports folder not found: {args.input}")
    report_paths = sorted(
        p for p in args.input.glob(args.pattern) if p.is_file() and p.resolve() != args.output.resolve()
    )
    if not report_paths:
        raise ValueError(f"no report files matching {args.pattern!r} found in {args.input}")

    lines = report_lines(report_paths, args.encoding) or ["No report content found."]
    pages = [lines[i : i + LINES_PER_PAGE] for i in range(0, len(lines), LINES_PER_PAGE)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(args.output), pagesize=letter, invariant=True)
    for page_lines in pages:
        text = canvas.beginText(36, 756)
        text.setFont("Courier", 9, leading=11)
        text.textLines(page_lines, trim=0)
        canvas.drawText(text)
        canvas.showPage()
    canvas.save()
    return len(report_paths), len(pages)


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine text reports from a folder into one PDF.")
    parser.add_argument("--input", required=True, type=Path, help="Folder containing reports")
    parser.add_argument("--output", required=True, type=Path, help="Output PDF path")
    parser.add_argument("--pattern", default="*.txt", help="Report filename pattern (default: *.txt)")
    parser.add_argument("--encoding", default="utf-8", help="Report text encoding (default: utf-8)")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pdf":
        parser.error("--output must use the .pdf extension")

    print("=== PDF report summary ===")
    print(f"input: {args.input}")
    print(f"pattern: {args.pattern}")
    print(f"output: {args.output}")

    try:
        report_count, page_count = create_pdf(args)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"reports_included: {report_count}")
    print(f"pages_written: {page_count}")


if __name__ == "__main__":
    main()
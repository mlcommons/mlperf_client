#!/usr/bin/env python3
"""Combine text reports from a folder into a single HTML file (Jinja2, see requirements.txt)."""
import argparse
import sys
from pathlib import Path

from jinja2 import Environment

TEMPLATE = """\
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{ title }}</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 2rem auto; max-width: 1100px; padding: 0 1rem; color: #202124; }
    h1 { border-bottom: 2px solid #1a73e8; padding-bottom: 0.5rem; }
    .report { margin: 2rem 0; page-break-before: always; }
    .report:first-of-type { page-break-before: auto; }
    pre { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 6px; padding: 1rem; overflow-x: auto; white-space: pre-wrap; overflow-wrap: anywhere; }
    @media print { body { max-width: none; } pre { break-inside: avoid; } }
  </style>
</head>
<body>
  <h1>{{ title }}</h1>
{% for name, content in reports %}
<section class="report">
  <h2>{{ name }}</h2>
  <pre>{{ content }}</pre>
</section>
{% endfor %}
</body>
</html>
"""


def create_html(args: argparse.Namespace) -> int:
    if not args.input.is_dir():
        raise ValueError(f"reports folder not found: {args.input}")
    report_paths = sorted(
        p for p in args.input.glob(args.pattern) if p.is_file() and p.resolve() != args.output.resolve()
    )
    if not report_paths:
        raise ValueError(f"no report files matching {args.pattern!r} found in {args.input}")

    reports = [(p.name, p.read_text(encoding=args.encoding)) for p in report_paths]
    env = Environment(autoescape=True, trim_blocks=True, keep_trailing_newline=True)
    document = env.from_string(TEMPLATE).render(title=args.title, reports=reports)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(document, encoding="utf-8", newline="\n")
    return len(report_paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine text reports from a folder into one HTML file.")
    parser.add_argument("--input", required=True, type=Path, help="Folder containing reports")
    parser.add_argument("--output", required=True, type=Path, help="Output HTML path")
    parser.add_argument("--pattern", default="*.txt", help="Report filename pattern (default: *.txt)")
    parser.add_argument("--encoding", default="utf-8", help="Report text encoding (default: utf-8)")
    parser.add_argument("--title", default="Data Analysis Reports", help="HTML document title")
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".html", ".htm"}:
        parser.error("--output must use the .html or .htm extension")

    print("=== HTML report summary ===")
    print(f"input: {args.input}")
    print(f"pattern: {args.pattern}")
    print(f"output: {args.output}")
    print(f"title: {args.title}")

    try:
        report_count = create_html(args)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"reports_included: {report_count}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""Search a folder tree for a file by exact name or glob pattern (stdout only)."""
import argparse
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path


def report_error(message: str, details: str = "") -> None:
    """Print the error, write a report to error.txt, then exit(1)."""
    print(f"ERROR: {message}", file=sys.stderr)
    timestamp = datetime.now(timezone.utc).isoformat()
    Path("error.txt").write_text(f"[{timestamp}] {message}\n{details}", encoding="utf-8")
    sys.exit(1)


def run(args: argparse.Namespace) -> None:
    root = Path(args.root)
    if not root.is_dir():
        report_error(f"root folder not found: {root}")

    print("=== Schema summary ===")
    print(f"input: {args.input}")
    print(f"root: {root}")
    print(f"recursive: {args.recursive}")

    glob = root.rglob if args.recursive else root.glob
    matches = sorted(p for p in glob(args.input) if p.is_file())

    print(f"\nmatches_found: {len(matches)}")
    for match in matches:
        print(f"  {match}")

    if not matches:
        report_error(f"no file matching {args.input!r} found under {root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Search a folder for a file by name/pattern.")
    parser.add_argument("--input", required=True, help="Exact filename or glob pattern (e.g. *.csv)")
    parser.add_argument("--root", default=".", help="Folder to search in (default: current dir)")
    parser.add_argument("--recursive", action="store_true", help="Search all subfolders (default: top-level only)")
    args = parser.parse_args()

    try:
        run(args)
    except Exception as exc:  # catch-all so any failure writes error.txt
        report_error(f"unhandled {type(exc).__name__}: {exc}", traceback.format_exc())


if __name__ == "__main__":
    main()
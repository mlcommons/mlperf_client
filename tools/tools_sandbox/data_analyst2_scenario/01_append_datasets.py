#!/usr/bin/env python3
"""Append two or more beverage sales CSVs into a single CSV file (stdout summary only)."""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

from beverage_lib import DEFAULT_ENCODING, normalize_fieldnames


def read_header(path: Path, encoding: str) -> list[str]:
    with path.open(newline="", encoding=encoding) as csv_file:
        header = next(csv.reader(csv_file), None)
    if not header:
        raise ValueError(f"CSV has no header row: {path}")
    return normalize_fieldnames(header)


def append_csv(input_paths: list[Path], output_path: Path, encoding: str) -> int:
    expected_header = read_header(input_paths[0], encoding)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows_written = 0
    with output_path.open("w", newline="", encoding=encoding) as output_file:
        writer = csv.writer(output_file)
        writer.writerow(expected_header)

        for input_path in input_paths:
            header = read_header(input_path, encoding)
            if header != expected_header:
                raise ValueError(
                    f"Header mismatch in {input_path}. "
                    f"Expected {expected_header!r}, found {header!r}."
                )

            with input_path.open(newline="", encoding=encoding) as input_file:
                reader = csv.reader(input_file)
                next(reader)
                for row in reader:
                    writer.writerow(row)
                    rows_written += 1

        output_file.flush()
        os.fsync(output_file.fileno())

    return rows_written


def main() -> None:
    parser = argparse.ArgumentParser(description="Append two or more sales CSV datasets.")
    parser.add_argument("--input", nargs="+", required=True, metavar="CSV")
    parser.add_argument("--output", required=True)
    parser.add_argument("--encoding", default=DEFAULT_ENCODING)
    args = parser.parse_args()

    if len(args.input) < 2:
        parser.error("--input requires at least two CSV files")
    input_paths = [Path(p) for p in args.input]
    for input_path in input_paths:
        if not input_path.is_file():
            print(f"ERROR: input not found: {input_path}", file=sys.stderr)
            sys.exit(1)

    output_path = Path(args.output)
    if output_path.resolve() in {p.resolve() for p in input_paths}:
        print("ERROR: --output must not overwrite an input file", file=sys.stderr)
        sys.exit(1)

    print("=== Schema summary ===")
    print(f"input: {', '.join(str(p) for p in input_paths)}")
    print(f"output: {output_path}")
    print(f"encoding: {args.encoding}")

    try:
        rows_written = append_csv(input_paths, output_path, args.encoding)
    except (OSError, UnicodeError, ValueError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"\nrows_written: {rows_written}")


if __name__ == "__main__":
    main()

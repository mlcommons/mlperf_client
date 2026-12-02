#!/usr/bin/env python3
"""Convert a CSV file into a JSON array of records (pandas, see requirements.txt)."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


def unflatten_record(record: dict[str, Any], sep: str = ".") -> dict[str, Any]:
    """Turn {"a.b": 1} into {"a": {"b": 1}}."""
    nested: dict[str, Any] = {}
    for key, value in record.items():
        *parents, leaf = key.split(sep)
        target = nested
        for part in parents:
            target = target.setdefault(part, {})
        target[leaf] = value
    return nested


def create_json(args: argparse.Namespace) -> tuple[int, int]:
    input_path, output_path = Path(args.input), Path(args.output)
    if not input_path.is_file():
        raise ValueError(f"input file not found: {input_path}")

    if args.infer_types:
        # pandas infers one type per column (int, float, bool, string) and
        # reads empty cells and markers such as "null"/"NA" as null.
        frame = pd.read_csv(input_path, sep=args.delimiter, encoding=args.encoding)
        frame = frame.convert_dtypes()  # keep int columns with gaps as ints
    else:
        frame = pd.read_csv(
            input_path, sep=args.delimiter, encoding=args.encoding, dtype=str, keep_default_na=False
        )
    # Round-trip through pandas' JSON writer to get plain Python values (no NaN/NA/numpy types).
    records: list[dict[str, Any]] = json.loads(frame.to_json(orient="records"))
    if args.unflatten:
        records = [unflatten_record(record) for record in records]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        json.dump(records, output_file, indent=args.indent, ensure_ascii=False)
        output_file.write("\n")
    return len(records), len(frame.columns)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a CSV file into a JSON array of records.")
    parser.add_argument("--input", required=True, help="Input .csv path")
    parser.add_argument("--output", required=True, help="Output .json path")
    parser.add_argument("--delimiter", default=",", help="CSV field delimiter (default: ',')")
    parser.add_argument("--encoding", default="utf-8-sig", help="File encoding (default: utf-8-sig)")
    parser.add_argument(
        "--infer-types",
        action="store_true",
        help="Convert columns to numbers/booleans and empty or null-like cells to null",
    )
    parser.add_argument(
        "--unflatten",
        action="store_true",
        help="Split dot-separated column names (e.g. 'a.b') into nested objects",
    )
    parser.add_argument("--indent", type=int, default=2, help="JSON indent width (default: 2)")
    args = parser.parse_args()
    if Path(args.input).suffix.lower() != ".csv":
        parser.error("--input must use the .csv extension")
    if Path(args.output).suffix.lower() != ".json":
        parser.error("--output must use the .json extension")

    print("=== CSV to JSON summary ===")
    print(f"input: {Path(args.input)}")
    print(f"output: {Path(args.output)}")
    print(f"delimiter: {args.delimiter!r}")
    print(f"encoding: {args.encoding}")
    print(f"infer_types: {args.infer_types}")
    print(f"unflatten: {args.unflatten}")

    try:
        row_count, column_count = create_json(args)
    except (OSError, UnicodeError, ValueError) as error:  # pandas parser errors are ValueErrors
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"records_written: {row_count}")
    print(f"columns_read: {column_count}")


if __name__ == "__main__":
    main()
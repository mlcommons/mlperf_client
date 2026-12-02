#!/usr/bin/env python3
"""Convert a JSON file into a flat CSV file using pandas.json_normalize."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


def normalize_records(data: Any, key_field: str) -> list[dict[str, Any]]:
    """Coerce parsed JSON into a list of record dicts.

    - A JSON array is used as-is; non-dict items are wrapped as {"value": item}.
    - A JSON object whose values are all objects is treated as a map of
      records, keyed by `key_field` (e.g. {"a": {...}, "b": {...}}).
    - Any other JSON value is treated as a single record.
    """
    if isinstance(data, list):
        return [item if isinstance(item, dict) else {"value": item} for item in data]
    if isinstance(data, dict):
        if data and all(isinstance(value, dict) for value in data.values()):
            return [{key_field: key, **value} for key, value in data.items()]
        return [data]
    return [{"value": data}]


def to_cell(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def create_csv(args: argparse.Namespace) -> tuple[int, int]:
    input_path = Path(args.input)
    if not input_path.is_file():
        raise ValueError(f"input file not found: {input_path}")

    data = json.loads(input_path.read_text(encoding=args.encoding))
    frame = pd.json_normalize(normalize_records(data, args.key_field), sep=".")
    # JSON-encode lists, and restore ints that became floats because of missing values.
    frame = frame.map(to_cell).convert_dtypes()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        output_path, sep=args.delimiter, encoding=args.encoding, index=False, lineterminator="\r\n"
    )
    return frame.shape


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a JSON file (array or object) into a flat CSV file.")
    parser.add_argument("--input", required=True, help="Input .json path")
    parser.add_argument("--output", required=True, help="Output .csv path")
    parser.add_argument("--delimiter", default=",", help="CSV field delimiter (default: ',')")
    parser.add_argument("--encoding", default="utf-8", help="File encoding (default: utf-8)")
    parser.add_argument(
        "--key-field",
        default="key",
        help="Column name for the outer key when --input maps keys to records (default: 'key')",
    )
    args = parser.parse_args()
    if not args.input.lower().endswith(".json"):
        parser.error("--input must use the .json extension")
    if not args.output.lower().endswith(".csv"):
        parser.error("--output must use the .csv extension")
    if len(args.delimiter) != 1:
        parser.error("--delimiter must be a single character")

    print("=== JSON to CSV summary ===")
    print(f"input: {Path(args.input)}")
    print(f"output: {Path(args.output)}")
    print(f"delimiter: {args.delimiter!r}")
    print(f"encoding: {args.encoding}")

    try:
        row_count, column_count = create_csv(args)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"rows_written: {row_count}")
    print(f"columns_written: {column_count}")


if __name__ == "__main__":
    main()
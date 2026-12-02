#!/usr/bin/env python3
"""Normalize beverage sales data and resolve conflicting rows."""
from __future__ import annotations

import argparse
import csv
import os
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from beverage_lib import DEFAULT_ENCODING, grain_key, normalize_fieldnames

REQUIRED_COLUMNS = [
    "YEAR",
    "MONTH",
    "SUPPLIER",
    "ITEM CODE",
    "ITEM DESCRIPTION",
    "ITEM TYPE",
    "RETAIL SALES",
    "RETAIL TRANSFERS",
    "WAREHOUSE SALES",
]
QUANTITY_COLUMNS = ["RETAIL SALES", "RETAIL TRANSFERS", "WAREHOUSE SALES"]
CONFLICT_REASON_COLUMN = "CURATION CONFLICT"
CONFLICT_COLUMNS_COLUMN = "CONFLICTING COLUMNS"
RETAINED_VALUES_COLUMN = "RETAINED VALUES"


def parse_quantity(value: str, row_number: int, column: str) -> Decimal:
    text = value.strip().replace(",", "")
    if text.startswith("(") and text.endswith(")"):
        text = f"-{text[1:-1]}"
    if not text:
        return Decimal("0")
    try:
        return Decimal(text)
    except InvalidOperation as error:
        raise ValueError(
            f"row {row_number}: invalid {column} value {value!r}"
        ) from error


def format_quantity(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.01')):.2f}"


def normalize_row(row: dict[str, str], row_number: int) -> dict[str, str]:
    normalized = {column: (row.get(column) or "").strip() for column in REQUIRED_COLUMNS}

    try:
        year = int(normalized["YEAR"])
        month = int(normalized["MONTH"])
    except ValueError as error:
        raise ValueError(f"row {row_number}: invalid YEAR or MONTH") from error
    if not 1 <= month <= 12:
        raise ValueError(f"row {row_number}: MONTH must be between 1 and 12")

    normalized["YEAR"] = str(year)
    normalized["MONTH"] = str(month)
    for column in QUANTITY_COLUMNS:
        normalized[column] = format_quantity(
            parse_quantity(normalized[column], row_number, column)
        )
    return normalized


def row_signature(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row[column] for column in REQUIRED_COLUMNS)


def conflicting_columns(
    retained: dict[str, str],
    conflicting: dict[str, str],
) -> list[str]:
    return [
        column
        for column in REQUIRED_COLUMNS
        if retained[column] != conflicting[column]
    ]


def curate_dataset(
    input_path: Path,
    output_path: Path,
    conflicts_path: Path,
    delimiter: str,
    encoding: str,
) -> tuple[int, int, int, int]:
    canonical_rows: dict[tuple[str, str, str, str], dict[str, str]] = {}
    conflicting_keys: set[tuple[str, str, str, str]] = set()
    rows_read = 0
    duplicate_rows_retained = 0
    conflicting_rows_replaced = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    conflicts_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        input_path.open(newline="", encoding=encoding) as input_file,
        output_path.open("w", newline="", encoding=encoding) as output_file,
        conflicts_path.open("w", newline="", encoding=encoding) as conflicts_file,
    ):
        reader = csv.DictReader(input_file, delimiter=delimiter)
        reader.fieldnames = normalize_fieldnames(reader.fieldnames)
        missing_columns = [
            column for column in REQUIRED_COLUMNS if column not in (reader.fieldnames or [])
        ]
        if missing_columns:
            raise ValueError(f"missing required columns: {', '.join(missing_columns)}")

        output_writer = csv.DictWriter(
            output_file,
            fieldnames=REQUIRED_COLUMNS,
            delimiter=delimiter,
            lineterminator="\n",
        )
        output_writer.writeheader()

        conflicts_writer = csv.DictWriter(
            conflicts_file,
            fieldnames=[
                *REQUIRED_COLUMNS,
                CONFLICT_REASON_COLUMN,
                CONFLICT_COLUMNS_COLUMN,
                RETAINED_VALUES_COLUMN,
            ],
            delimiter=delimiter,
            lineterminator="\n",
        )
        conflicts_writer.writeheader()

        for row_number, row in enumerate(reader, start=2):
            rows_read += 1
            normalized = normalize_row(row, row_number)
            key = grain_key(normalized)
            existing = canonical_rows.get(key)

            if existing is None:
                canonical_rows[key] = normalized
                output_writer.writerow(normalized)
                continue
            if row_signature(existing) == row_signature(normalized):
                duplicate_rows_retained += 1
                output_writer.writerow(normalized)
                continue

            columns = conflicting_columns(existing, normalized)
            conflicts_writer.writerow(
                {
                    **normalized,
                    CONFLICT_REASON_COLUMN: (
                        "conflicting values replaced with first encountered values"
                    ),
                    CONFLICT_COLUMNS_COLUMN: "|".join(columns),
                    RETAINED_VALUES_COLUMN: "|".join(
                        f"{column}={existing[column]}" for column in columns
                    ),
                }
            )
            output_writer.writerow(existing)
            conflicting_keys.add(key)
            conflicting_rows_replaced += 1

        output_file.flush()
        os.fsync(output_file.fileno())
        conflicts_file.flush()
        os.fsync(conflicts_file.fileno())

    return (
        rows_read,
        duplicate_rows_retained,
        len(conflicting_keys),
        conflicting_rows_replaced,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize a sales CSV while retaining duplicate rows."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--conflicts-output", required=True)
    parser.add_argument("--delimiter", default=",")
    parser.add_argument("--encoding", default=DEFAULT_ENCODING)
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"ERROR: input not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    output_path = Path(args.output)
    conflicts_path = Path(args.conflicts_output)
    if len({input_path.resolve(), output_path.resolve(), conflicts_path.resolve()}) != 3:
        print("ERROR: input, output, and conflicts-output must be different files", file=sys.stderr)
        sys.exit(1)

    print("=== Schema summary ===")
    print(f"input: {input_path}")
    print(f"output: {output_path}")
    print(f"conflicts_output: {conflicts_path}")
    print(f"delimiter: {args.delimiter!r}")
    print(f"encoding: {args.encoding}")
    print("grain: YEAR, MONTH, SUPPLIER, ITEM CODE")
    print("duplicates: retained without annotations")

    try:
        (
            rows_read,
            duplicate_rows_retained,
            conflicting_keys_resolved,
            conflicting_rows_replaced,
        ) = curate_dataset(
            input_path,
            output_path,
            conflicts_path,
            args.delimiter,
            args.encoding,
        )
    except (OSError, UnicodeError, ValueError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    print("\n=== Curation summary ===")
    print(f"rows_read: {rows_read}")
    print(f"normalized_duplicate_rows_retained: {duplicate_rows_retained}")
    print(f"conflicting_keys_resolved: {conflicting_keys_resolved}")
    print(f"conflicting_rows_replaced: {conflicting_rows_replaced}")
    print(f"curated_rows_written: {rows_read}")


if __name__ == "__main__":
    main()

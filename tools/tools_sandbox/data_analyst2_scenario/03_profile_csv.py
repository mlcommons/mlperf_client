#!/usr/bin/env python3
"""Profile beverage CSV: counts, time range, totals by ITEM TYPE, top SKUs,
exact measure distributions, IQR outliers by ITEM TYPE, and description consistency."""
from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from beverage_lib import (
    DEFAULT_ENCODING,
    add_output_argument,
    is_product_row,
    measures,
    normalize_fieldnames,
    prepare_output_path,
    row_in_period,
    tee_stdout,
)

TOP_N_SKUS = 10
IQR_K = 1.5
MEASURE_NAMES = ("retail", "transfers", "warehouse", "total_units")

_NON_WORD = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


def normalize_description(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).upper()
    return _SPACES.sub(" ", _NON_WORD.sub(" ", text)).strip()


def distribution(values: list[float]) -> tuple[float, ...] | None:
    """Exact (min, p25, median, p75, p95, max, mean, std); None if fewer than 2 values."""
    if len(values) < 2:
        return None
    cuts = statistics.quantiles(values, n=20, method="inclusive")
    return (
        min(values), cuts[4], cuts[9], cuts[14], cuts[18], max(values),
        statistics.fmean(values), statistics.pstdev(values),
    )


def iqr_fences(values: list[float]) -> tuple[float, float] | None:
    if len(values) < 2:
        return None
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    spread = IQR_K * (q3 - q1)
    return q1 - spread, q3 + spread


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile beverage movement CSV.")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    add_output_argument(parser)
    parser.add_argument("--delimiter", default=",", help="Field delimiter")
    parser.add_argument("--encoding", default=DEFAULT_ENCODING, help="File encoding")
    parser.add_argument("--year", type=int, default=None, help="Filter YEAR")
    parser.add_argument("--month", type=int, default=None, help="Filter MONTH (1-12)")
    parser.add_argument("--product-only", action="store_true", help="Exclude STR_SUPPLIES and Default supplier")
    parser.add_argument(
        "--top-n",
        type=int,
        default=TOP_N_SKUS,
        help=f"Top N SKUs by total_units (default {TOP_N_SKUS})",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"ERROR: input not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    try:
        output_path = prepare_output_path(input_path, args.output)
        with tee_stdout(output_path):

            print("=== Schema summary ===")
            print(f"input:     {input_path}")
            print(f"delimiter: {repr(args.delimiter)}")
            print(f"encoding:  {args.encoding}")
            period = []
            if args.year is not None:
                period.append(f"YEAR={args.year}")
            if args.month is not None:
                period.append(f"MONTH={args.month}")
            print(f"period:    {', '.join(period) if period else 'ALL'}")
            print(f"product-only: {args.product_only}")
            print(f"top_n_skus: {args.top_n}")
            print(f"output:    {output_path}")

            row_count = 0
            zero_activity = 0
            single_channel = 0
            parse_issues = 0
            suppliers: set[str] = set()
            skus: set[str] = set()
            item_types: set[str] = set()
            years: list[int] = []
            months: list[int] = []
            by_type: Counter[str] = Counter()
            sku_totals: Counter[str] = Counter()
            measure_values: list[list[float]] = [[] for _ in MEASURE_NAMES]
            type_totals: defaultdict[str, list[float]] = defaultdict(list)
            raw_descs: defaultdict[str, set[str]] = defaultdict(set)
            norm_descs: defaultdict[str, set[str]] = defaultdict(set)

            with input_path.open(newline="", encoding=args.encoding) as f:
                reader = csv.DictReader(f, delimiter=args.delimiter)
                reader.fieldnames = normalize_fieldnames(reader.fieldnames)
                print(f"columns:   {', '.join(reader.fieldnames or [])}")

                for row in reader:
                    if not row_in_period(row, args.year, args.month):
                        continue
                    if not is_product_row(row, args.product_only):
                        continue

                    row_count += 1
                    suppliers.add((row.get("SUPPLIER") or "").strip())
                    skus.add((row.get("ITEM CODE") or "").strip())
                    item_types.add((row.get("ITEM TYPE") or "").strip())

                    try:
                        y = int((row.get("YEAR") or "").strip())
                        m = int((row.get("MONTH") or "").strip())
                        years.append(y)
                        months.append(m)
                    except ValueError:
                        parse_issues += 1

                    retail, transfers, warehouse, total = measures(row)
                    if retail < 0 or transfers < 0 or warehouse < 0:
                        parse_issues += 1
                    itype = (row.get("ITEM TYPE") or "").strip() or "(blank)"
                    by_type[itype] += total
                    for values, value in zip(measure_values, (retail, transfers, warehouse, total)):
                        values.append(value)
                    type_totals[itype].append(total)

                    code = (row.get("ITEM CODE") or "").strip()
                    full_desc = (row.get("ITEM DESCRIPTION") or "").strip()
                    raw_descs[code].add(full_desc)
                    norm_descs[code].add(normalize_description(full_desc))
                    desc = full_desc[:40]
                    sku_totals[f"{code}|{desc}"] += total

                    if total <= 0:
                        zero_activity += 1
                    else:
                        nonzero = sum(
                            1 for x in (retail, transfers, warehouse) if x > 0
                        )
                        if nonzero == 1:
                            single_channel += 1

            print("\n=== Row counts ===")
            print(f"rows_scanned (after filters): {row_count}")
            print(f"distinct_suppliers: {len(suppliers)}")
            print(f"distinct_item_codes: {len(skus)}")
            print(f"distinct_item_types: {len(item_types)}")
            if years:
                print(f"year_range: {min(years)} .. {max(years)}")
            if months:
                print(f"month_range: {min(months)} .. {max(months)}")
            print(f"zero_activity_rows: {zero_activity}")
            print(f"single_channel_rows: {single_channel}")
            print(f"parse_or_negative_flags: {parse_issues}")

            print("\n=== Total units by ITEM TYPE ===")
            for itype, vol in by_type.most_common():
                print(f"  {itype:20s}  {vol:14.2f}")

            print(f"\n=== Top {args.top_n} SKUs by total_units ===")
            for key, vol in sku_totals.most_common(args.top_n):
                code, desc = key.split("|", 1)
                print(f"  {code:10s}  {vol:12.2f}  {desc}")

            print("\n=== Measure distribution (exact) ===")
            print(f"  {'measure':11s}" + "".join(
                f"{h:>12s}" for h in ("min", "p25", "median", "p75", "p95", "max", "mean", "std")))
            for name, values in zip(MEASURE_NAMES, measure_values):
                stats = distribution(values)
                cells = "".join(f"{v:12.2f}" for v in stats) if stats else "  n/a"
                print(f"  {name:11s}{cells}")

            # Second pass: fences come from the per-type distributions built above.
            fences = {t: iqr_fences(v) for t, v in type_totals.items()}
            outliers: Counter[str] = Counter()
            with input_path.open(newline="", encoding=args.encoding) as f:
                reader = csv.DictReader(f, delimiter=args.delimiter)
                reader.fieldnames = normalize_fieldnames(reader.fieldnames)
                for row in reader:
                    if not row_in_period(row, args.year, args.month):
                        continue
                    if not is_product_row(row, args.product_only):
                        continue
                    itype = (row.get("ITEM TYPE") or "").strip() or "(blank)"
                    bounds = fences.get(itype)
                    total = measures(row)[3]
                    if bounds and not bounds[0] <= total <= bounds[1]:
                        outliers[itype] += 1

            print(f"\n=== IQR outliers on total_units by ITEM TYPE (k={IQR_K}) ===")
            print(f"outlier_rows: {sum(outliers.values())}")
            print("  " + (", ".join(f"{t}={n}" for t, n in outliers.most_common()) or "(none)"))

            multi_raw = sum(1 for d in raw_descs.values() if len(d) > 1)
            multi_norm = sum(1 for d in norm_descs.values() if len(d) > 1)
            print("\n=== Description consistency (per ITEM CODE) ===")
            print(f"codes_with_multiple_descriptions: raw={multi_raw} normalized={multi_norm}")
            if norm_descs:
                worst = max(norm_descs, key=lambda c: (len(norm_descs[c]), c))
                print(f"max_variants: {len(norm_descs[worst])} (ITEM CODE {worst})")

    except (OSError, UnicodeError, ValueError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

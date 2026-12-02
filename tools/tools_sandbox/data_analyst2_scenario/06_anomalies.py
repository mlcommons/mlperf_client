#!/usr/bin/env python3
"""Detect duplicates, warehouse spikes, negatives, and inactive rows (stdout only), plus
per-SKU time-series outliers, spike-threshold sensitivity, and a Benford first-digit test."""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from beverage_lib import (
    DEFAULT_ENCODING,
    add_output_argument,
    grain_key,
    is_product_row,
    measures,
    normalize_fieldnames,
    prepare_output_path,
    row_in_period,
    tee_stdout,
)

WAREHOUSE_SPIKE_MIN = 50.0
LOW_OTHER_CHANNELS_MAX = 5.0
ROLLING_WINDOW = 6
ROBUST_Z = 3.5
SPIKE_MIN_FACTORS = (0.5, 0.75, 1.0, 1.5, 2.0)
LOW_OTHER_FACTORS = (0.0, 0.5, 1.0, 2.0, 4.0)
BENFORD = [math.log10(1 + 1 / d) for d in range(1, 10)]
# Nigrini first-digit MAD conformity cut-offs.
BENFORD_LEVELS = ((0.006, "close"), (0.012, "acceptable"), (0.015, "marginal"))


def print_timeseries_outliers(series: dict[tuple[str, str], dict[tuple[int, int], float]]) -> None:
    """Flag months whose total deviates from the SKU's trailing rolling median.

    robust_z = 0.6745 * (x - median) / MAD over the previous ROLLING_WINDOW observed months;
    windows with MAD == 0 are skipped (flat history gives no scale).
    """
    evaluated = flagged = flat = 0
    skus_flagged = 0
    direction: Counter[str] = Counter()
    for periods in series.values():
        if len(periods) <= ROLLING_WINDOW:
            continue
        values = [periods[p] for p in sorted(periods)]
        hit = False
        for i in range(ROLLING_WINDOW, len(values)):
            window = values[i - ROLLING_WINDOW:i]
            median = statistics.median(window)
            mad = statistics.median(abs(v - median) for v in window)
            if mad == 0:
                flat += 1
                continue
            evaluated += 1
            z = 0.6745 * (values[i] - median) / mad
            if abs(z) > ROBUST_Z:
                flagged += 1
                direction["up" if z > 0 else "down"] += 1
                hit = True
        skus_flagged += hit

    print(f"\n=== Per-SKU time-series outliers (rolling median/MAD, window={ROLLING_WINDOW}, |z|>{ROBUST_Z}) ===")
    print(f"  skus_with_history: {sum(1 for p in series.values() if len(p) > ROLLING_WINDOW)}  "
          f"points_evaluated: {evaluated}  flat_windows_skipped: {flat}")
    pct = 100 * flagged / evaluated if evaluated else 0.0
    print(f"  outlier_points: {flagged} ({pct:.2f}%)  up={direction['up']} down={direction['down']}  "
          f"skus_flagged: {skus_flagged}")


def print_spike_sensitivity(pairs: list[tuple[float, float]], args: argparse.Namespace) -> None:
    spike_mins = [args.warehouse_spike_min * f for f in SPIKE_MIN_FACTORS]
    low_maxes = [args.low_other_max * f for f in LOW_OTHER_FACTORS]
    base = [w >= args.warehouse_spike_min and o <= args.low_other_max for w, o in pairs]
    print("\n=== warehouse_spike sensitivity (% rows changing flag vs current thresholds) ===")
    print("spike_min \\ low_other_max " + "".join(f"{v:>8.1f}" for v in low_maxes))
    for spike_min in spike_mins:
        cells = []
        for low_max in low_maxes:
            changed = sum(
                1 for (w, o), flag in zip(pairs, base)
                if (w >= spike_min and o <= low_max) != flag
            )
            cells.append(100 * changed / len(pairs) if pairs else 0.0)
        print(f"{spike_min:<26.1f}" + "".join(f"{c:7.2f}%" for c in cells))


def first_digit(value: float) -> int | None:
    value = abs(value)
    if value == 0 or not math.isfinite(value):
        return None
    # Scientific notation gives the leading significant digit without float round-off.
    return int(f"{value:.14e}"[0])


def print_benford(digits: dict[str, Counter[int]]) -> None:
    print("\n=== Benford first-digit test (non-zero values, MAD vs expected) ===")
    for name, counts in digits.items():
        n = sum(counts.values())
        if n == 0:
            print(f"  {name}: n/a")
            continue
        mad = statistics.fmean(abs(counts[d] / n - BENFORD[d - 1]) for d in range(1, 10))
        label = next((lbl for cut, lbl in BENFORD_LEVELS if mad < cut), "nonconformity")
        top = max(range(1, 10), key=lambda d: counts[d] / n - BENFORD[d - 1])
        print(f"  {name}: n={n}  mad={mad:.4f} ({label})  most_over-represented_digit={top} "
              f"({100 * counts[top] / n:.1f}% vs {100 * BENFORD[top - 1]:.1f}%)")


def run_analysis(
    args: argparse.Namespace,
    input_path: Path,
    output_path: Path,
) -> None:
    print("=== Schema summary ===")
    print(f"input: {input_path}")
    print(f"warehouse_spike_min: {args.warehouse_spike_min}")
    print(f"low_other_max: {args.low_other_max}")
    print(f"output: {output_path}")

    key_counts: Counter[tuple[str, str, str, str]] = Counter()
    rows_for_pass2: list[dict[str, str]] = []

    with input_path.open(newline="", encoding=args.encoding) as f:
        reader = csv.DictReader(f, delimiter=args.delimiter)
        reader.fieldnames = normalize_fieldnames(reader.fieldnames)
        for row in reader:
            if not row_in_period(row, args.year, args.month):
                continue
            if not is_product_row(row, args.product_only):
                continue
            key_counts[grain_key(row)] += 1
            rows_for_pass2.append(row)

    duplicate_keys = {k for k, c in key_counts.items() if c > 1}
    print(f"rows_in_scope: {len(rows_for_pass2)}")
    print(f"duplicate_keys: {len(duplicate_keys)}")

    reason_counts: Counter[str] = Counter()
    anomaly_rows = 0
    spike_pairs: list[tuple[float, float]] = []
    series: dict[tuple[str, str], dict[tuple[int, int], float]] = defaultdict(dict)
    digits: dict[str, Counter[int]] = {"WAREHOUSE SALES": Counter(), "RETAIL SALES": Counter()}

    for row in rows_for_pass2:
        retail, transfers, warehouse, total = measures(row)
        reasons: list[str] = []
        spike_pairs.append((warehouse, retail + transfers))
        for name, value in (("WAREHOUSE SALES", warehouse), ("RETAIL SALES", retail)):
            digit = first_digit(value)
            if digit is not None:
                digits[name][digit] += 1
        try:
            period = (int((row.get("YEAR") or "").strip()), int((row.get("MONTH") or "").strip()))
            key = ((row.get("SUPPLIER") or "").strip(), (row.get("ITEM CODE") or "").strip())
            months = series[key]
            months[period] = months.get(period, 0.0) + total
        except ValueError:
            pass

        if grain_key(row) in duplicate_keys:
            reasons.append("duplicate_key")
        if total <= 0:
            reasons.append("inactive")
        if retail < 0 or transfers < 0 or warehouse < 0:
            reasons.append("negative_qty")
        if warehouse >= args.warehouse_spike_min and (retail + transfers) <= args.low_other_max:
            reasons.append("warehouse_spike")
        if total > 0 and retail > 0 and warehouse == 0 and transfers == 0:
            reasons.append("retail_only")

        if not reasons:
            continue

        anomaly_rows += 1
        for r in reasons:
            reason_counts[r] += 1

    print(f"anomaly_rows: {anomaly_rows}")
    print("\n=== Reason counts (row may have multiple) ===")
    for reason, cnt in reason_counts.most_common():
        print(f"  {reason}: {cnt}")

    print_timeseries_outliers(series)
    print_spike_sensitivity(spike_pairs, args)
    print_benford(digits)


def main() -> None:
    parser = argparse.ArgumentParser(description="Anomaly review.")
    parser.add_argument("--input", required=True)
    add_output_argument(parser)
    parser.add_argument("--delimiter", default=",")
    parser.add_argument("--encoding", default=DEFAULT_ENCODING)
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--month", type=int, default=None)
    parser.add_argument("--product-only", action="store_true")
    parser.add_argument(
        "--warehouse-spike-min",
        type=float,
        default=WAREHOUSE_SPIKE_MIN,
        help="Min WAREHOUSE SALES for spike rule",
    )
    parser.add_argument(
        "--low-other-max",
        type=float,
        default=LOW_OTHER_CHANNELS_MAX,
        help="Max retail+transfers for warehouse spike",
    )
    parser.add_argument(
        "--no-detail",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"ERROR: input not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    try:
        output_path = prepare_output_path(input_path, args.output)
        with tee_stdout(output_path):
            run_analysis(args, input_path, output_path)
    except (OSError, UnicodeError, ValueError, csv.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

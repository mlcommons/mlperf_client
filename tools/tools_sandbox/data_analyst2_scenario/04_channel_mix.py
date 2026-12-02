#!/usr/bin/env python3
"""Category channel mix, row-level channel personas, persona threshold sensitivity,
and month-to-month persona transitions per SKU."""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from beverage_lib import (
    DEFAULT_ENCODING,
    PERSONA_DOMINANCE,
    TRANSFER_HEAVY,
    add_output_argument,
    channel_persona,
    iter_rows,
    measures,
    prepare_output_path,
    tee_stdout,
)

SWEEP_DOMINANCE = (0.50, 0.55, 0.60, 0.65, 0.70)
SWEEP_TRANSFER = (0.40, 0.45, 0.50, 0.55, 0.60)
TOP_TRANSITIONS = 3


def classify(retail: float, transfers: float, warehouse: float,
             dominance: float, transfer_heavy: float) -> str:
    """Same rules as beverage_lib.channel_persona, with explicit thresholds."""
    total = retail + transfers + warehouse
    if total <= 0:
        return "inactive"
    if warehouse / total >= dominance:
        return "warehouse_led"
    if retail / total >= dominance:
        return "retail_led"
    if transfers / total >= transfer_heavy:
        return "transfer_heavy"
    return "balanced"


def print_sensitivity(rows: list[tuple[float, float, float, str]], args: argparse.Namespace) -> None:
    print("\n=== Persona threshold sensitivity (% rows relabeled vs current thresholds) ===")
    print("dominance \\ transfer_heavy " + "".join(f"{t:>8.2f}" for t in SWEEP_TRANSFER))
    for dominance in SWEEP_DOMINANCE:
        cells = []
        for transfer_heavy in SWEEP_TRANSFER:
            changed = sum(
                1 for r, t, w, base in rows
                if classify(r, t, w, dominance, transfer_heavy) != base
            )
            cells.append(100 * changed / len(rows) if rows else 0.0)
        print(f"{dominance:<27.2f}" + "".join(f"{c:7.2f}%" for c in cells))


def print_transitions(monthly: dict[tuple[str, str], dict[tuple[int, int], list[float]]],
                      args: argparse.Namespace) -> None:
    transitions: Counter[tuple[str, str]] = Counter()
    tracked = steps = changed_skus = 0
    for periods in monthly.values():
        if len(periods) < 2:
            continue
        tracked += 1
        previous = None
        sku_changed = False
        for period in sorted(periods):
            persona = classify(*periods[period], args.persona_dominance, args.transfer_heavy)
            if previous is not None:
                steps += 1
                if persona != previous:
                    transitions[(previous, persona)] += 1
                    sku_changed = True
            previous = persona
        changed_skus += sku_changed

    changes = sum(transitions.values())
    print("\n=== Persona transitions between observed months (per SUPPLIER + ITEM CODE) ===")
    print(f"skus_tracked (>=2 months): {tracked}  month_steps: {steps}")
    print(f"persona_changes: {changes} ({100 * changes / steps if steps else 0.0:.2f}% of steps)  "
          f"skus_with_change: {changed_skus}")
    top = ", ".join(f"{a}->{b}={n}" for (a, b), n in transitions.most_common(TOP_TRANSITIONS))
    print(f"top_transitions: {top or '(none)'}")


def run_analysis(
    args: argparse.Namespace,
    input_path: Path,
    output_path: Path,
) -> None:
    import beverage_lib as bl

    bl.PERSONA_DOMINANCE = args.persona_dominance
    bl.TRANSFER_HEAVY = args.transfer_heavy

    print("=== Schema summary ===")
    print(f"input: {input_path}")
    print(f"period: YEAR={args.year} MONTH={args.month}" if args.year or args.month else "period: ALL")
    print(f"thresholds: persona_dominance={args.persona_dominance}, transfer_heavy={args.transfer_heavy}")
    print(f"output: {output_path}")

    type_retail: Counter[str] = Counter()
    type_transfers: Counter[str] = Counter()
    type_warehouse: Counter[str] = Counter()
    persona_by_type: dict[str, Counter[str]] = defaultdict(Counter)
    sweep_rows: list[tuple[float, float, float, str]] = []
    monthly: dict[tuple[str, str], dict[tuple[int, int], list[float]]] = defaultdict(dict)
    row_count = 0

    for row in iter_rows(
        input_path, args.delimiter, args.encoding, args.year, args.month, args.product_only
    ):
        row_count += 1
        retail, transfers, warehouse, total = measures(row)
        itype = (row.get("ITEM TYPE") or "").strip() or "(blank)"
        type_retail[itype] += retail
        type_transfers[itype] += transfers
        type_warehouse[itype] += warehouse

        persona = channel_persona(retail, transfers, warehouse)
        persona_by_type[itype][persona] += 1
        sweep_rows.append((retail, transfers, warehouse, persona))

        # Duplicate-grain rows are summed so each SKU has one persona per month.
        try:
            period = (int((row.get("YEAR") or "").strip()), int((row.get("MONTH") or "").strip()))
        except ValueError:
            continue
        key = ((row.get("SUPPLIER") or "").strip(), (row.get("ITEM CODE") or "").strip())
        channels = monthly[key].setdefault(period, [0.0, 0.0, 0.0])
        channels[0] += retail
        channels[1] += transfers
        channels[2] += warehouse

    print(f"\nrows_scanned: {row_count}")

    print("\n=== Channel totals by ITEM TYPE ===")
    print(
        f"{'ITEM TYPE':20s} {'retail':>12s} {'transfers':>12s} {'warehouse':>12s} {'total':>12s} {'%R':>7s} {'%T':>7s} {'%W':>7s}"
    )
    all_types = sorted(set(type_retail) | set(type_transfers) | set(type_warehouse))
    for itype in all_types:
        r = type_retail[itype]
        t = type_transfers[itype]
        w = type_warehouse[itype]
        tot = r + t + w
        if tot > 0:
            pr, pt, pw = 100 * r / tot, 100 * t / tot, 100 * w / tot
        else:
            pr = pt = pw = 0.0
        print(f"{itype:20s} {r:12.2f} {t:12.2f} {w:12.2f} {tot:12.2f} {pr:6.2f}% {pt:6.2f}% {pw:6.2f}%")

    print("\n=== Persona counts by ITEM TYPE ===")
    for itype in sorted(persona_by_type):
        counts = persona_by_type[itype]
        parts = ", ".join(f"{k}={counts[k]}" for k in sorted(counts))
        print(f"  {itype}: {parts}")

    print_sensitivity(sweep_rows, args)
    print_transitions(monthly, args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Channel mix and personas.")
    parser.add_argument("--input", required=True)
    add_output_argument(parser)
    parser.add_argument("--delimiter", default=",")
    parser.add_argument("--encoding", default=DEFAULT_ENCODING)
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--month", type=int, default=None)
    parser.add_argument("--product-only", action="store_true")
    parser.add_argument(
        "--persona-dominance",
        type=float,
        default=PERSONA_DOMINANCE,
        help="Min share for retail_led / warehouse_led (default 0.60)",
    )
    parser.add_argument(
        "--transfer-heavy",
        type=float,
        default=TRANSFER_HEAVY,
        help="Min transfer share for transfer_heavy (default 0.50)",
    )
    parser.add_argument(
        "--no-persona-detail",
        action="store_true",
        help=argparse.SUPPRESS,  # accepted for backward compatibility; per-row output was removed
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

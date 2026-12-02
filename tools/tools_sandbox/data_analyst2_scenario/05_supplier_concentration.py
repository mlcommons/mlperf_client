#!/usr/bin/env python3
"""Supplier volume concentration and ITEM TYPE breakdown for top suppliers,
supplier-name consolidation, concentration by year, and year-over-year rank stability."""
from __future__ import annotations

import argparse
import itertools
import math
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from beverage_lib import (
    DEFAULT_ENCODING,
    add_output_argument,
    iter_rows,
    measures,
    prepare_output_path,
    tee_stdout,
)

TOP_N_SUPPLIERS = 10
TOKEN_SIMILARITY = 0.65
TRIGRAM_SIMILARITY = 0.60
LEGAL_SUFFIXES = frozenset({
    "INC", "INCORPORATED", "LLC", "LTD", "LIMITED", "CO", "COMPANY", "CORP",
    "CORPORATION", "LP", "LLP", "PLC", "THE", "DBA", "AND", "OF", "A", "S",
})
_NON_WORD = re.compile(r"[^\w\s]")


def name_tokens(name: str) -> frozenset[str]:
    text = _NON_WORD.sub(" ", unicodedata.normalize("NFKC", name).upper())
    tokens = set()
    for token in text.split():
        if token in LEGAL_SUFFIXES:
            continue
        if len(token) > 3 and token.endswith("S") and not token.endswith("SS"):
            token = token[:-1]
        tokens.add(token)
    return frozenset(tokens)


def trigrams(tokens: frozenset[str]) -> frozenset[str]:
    text = " " + " ".join(sorted(tokens)) + " "
    return frozenset(text[i:i + 3] for i in range(len(text) - 2))


def consolidate(names: list[str], volume: Counter[str]) -> dict[str, str]:
    """Map each raw supplier name to a canonical name (its group's highest-volume member).

    A pair is merged when both the IDF-weighted token Jaccard (so generic words such as
    WINE, GROUP or USA count little) and the character-trigram Jaccard pass their
    thresholds; groups are closed transitively (union-find).
    """
    parent = list(range(len(names)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tokens = [name_tokens(n) for n in names]
    grams = [trigrams(t) for t in tokens]
    doc_freq = Counter(t for toks in tokens for t in toks)
    weight = {t: math.log(len(names) / c) for t, c in doc_freq.items()}

    for i, j in itertools.combinations(range(len(names)), 2):
        a, b = tokens[i], tokens[j]
        if not a or not b:
            continue
        union = sum(weight[t] for t in a | b)
        if union <= 0 or sum(weight[t] for t in a & b) / union < TOKEN_SIMILARITY:
            continue
        if len(grams[i] & grams[j]) / len(grams[i] | grams[j]) >= TRIGRAM_SIMILARITY:
            parent[find(i)] = find(j)

    groups: dict[int, list[str]] = defaultdict(list)
    for i, name in enumerate(names):
        groups[find(i)].append(name)
    mapping = {}
    for members in groups.values():
        canonical = max(members, key=lambda n: (volume[n], n))
        for member in members:
            mapping[member] = canonical
    return mapping


def shares(totals: Counter[str]) -> list[float]:
    """Descending volume shares over suppliers with positive volume."""
    positive = sorted((v for v in totals.values() if v > 0), reverse=True)
    whole = sum(positive)
    return [v / whole for v in positive] if whole > 0 else []


def average_ranks(values: dict[str, float]) -> dict[str, float]:
    """Rank 1 = largest volume; ties share their average rank."""
    ordered = sorted(values, key=lambda k: -values[k])
    ranks: dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and values[ordered[j + 1]] == values[ordered[i]]:
            j += 1
        for k in ordered[i:j + 1]:
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a: dict[str, float], b: dict[str, float]) -> float | None:
    common = [k for k in a if k in b]
    if len(common) < 3:
        return None
    ra = average_ranks({k: a[k] for k in common})
    rb = average_ranks({k: b[k] for k in common})
    try:
        return statistics.correlation([ra[k] for k in common], [rb[k] for k in common])
    except statistics.StatisticsError:
        return None


def kendall_tau_b(a: dict[str, float], b: dict[str, float]) -> float | None:
    """Exact O(n^2) Kendall tau-b over suppliers present in both years."""
    common = [k for k in a if k in b]
    if len(common) < 3:
        return None
    xs = [a[k] for k in common]
    ys = [b[k] for k in common]
    concordant = discordant = ties_x = ties_y = 0
    for i in range(len(common)):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, len(common)):
            dx = xi - xs[j]
            dy = yi - ys[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denom if denom else None


def print_consolidation(by_supplier: Counter[str], total_volume: float) -> dict[str, str]:
    mapping = consolidate(sorted(by_supplier), by_supplier)
    merged: Counter[str] = Counter()
    for name, vol in by_supplier.items():
        merged[mapping[name]] += vol
    variants = Counter(mapping.values())
    ranked = merged.most_common()
    top5 = sum(v for _, v in ranked[:5])

    print(f"\n=== Supplier name consolidation (weighted token >= {TOKEN_SIMILARITY}, trigram >= {TRIGRAM_SIMILARITY}) ===")
    print(f"suppliers_raw: {len(by_supplier)}  suppliers_consolidated: {len(merged)}  "
          f"merged_groups: {sum(1 for n in variants.values() if n > 1)}")
    print(f"consolidated share_top1: {100 * ranked[0][1] / total_volume:.2f}% ({ranked[0][0]}, "
          f"{variants[ranked[0][0]]} name variants)  share_top5: {100 * top5 / total_volume:.2f}%")
    return mapping


def print_by_year(year_supplier: dict[int, Counter[str]], mapping: dict[str, str]) -> None:
    consolidated: dict[int, Counter[str]] = {}
    for year, totals in year_supplier.items():
        merged: Counter[str] = Counter()
        for name, vol in totals.items():
            merged[mapping.get(name, name)] += vol
        consolidated[year] = merged

    stats = {}
    for year, totals in sorted(consolidated.items()):
        s = shares(totals)
        if s:
            stats[year] = (100 * sum(s[:5]), sum((100 * x) ** 2 for x in s))

    print("\n=== Concentration by YEAR (consolidated suppliers) ===")
    if not stats:
        print("  n/a")
    else:
        years = sorted(stats)
        for label, idx, fmt in (("top5_share", 0, "{:.2f}%"), ("hhi", 1, "{:.0f}")):
            lo = min(years, key=lambda y: stats[y][idx])
            hi = max(years, key=lambda y: stats[y][idx])
            print(f"  {label}: min {fmt.format(stats[lo][idx])} ({lo})  max {fmt.format(stats[hi][idx])} ({hi})  "
                  f"first {fmt.format(stats[years[0]][idx])} ({years[0]}) -> last {fmt.format(stats[years[-1]][idx])} ({years[-1]})")

    pairs = []
    years = sorted(consolidated)
    for prev, curr in zip(years, years[1:]):
        a = {k: v for k, v in consolidated[prev].items() if v > 0}
        b = {k: v for k, v in consolidated[curr].items() if v > 0}
        rho = spearman(a, b)
        if rho is not None:
            pairs.append((rho, prev, curr, kendall_tau_b(a, b)))

    print("\n=== Supplier rank stability (consecutive years) ===")
    if not pairs:
        print("  n/a (needs >= 2 years with >= 3 shared suppliers)")
    else:
        low = min(pairs)
        taus = [p[3] for p in pairs if p[3] is not None]
        tau_text = f"{statistics.fmean(taus):.3f}" if taus else "n/a"
        print(f"  year_pairs: {len(pairs)}  mean_spearman: {statistics.fmean(p[0] for p in pairs):.3f}  "
              f"mean_kendall_tau_b: {tau_text}  min_spearman: {low[0]:.3f} ({low[1]}->{low[2]})")


def run_analysis(
    args: argparse.Namespace,
    input_path: Path,
    output_path: Path,
) -> None:
    print("=== Schema summary ===")
    print(f"input: {input_path}")
    print(f"product-only: {args.product_only}")
    print(f"top_n: {args.top_n}")
    print(f"output: {output_path}")

    by_supplier: Counter[str] = Counter()
    supplier_type: dict[str, Counter[str]] = defaultdict(Counter)
    year_supplier: dict[int, Counter[str]] = defaultdict(Counter)
    total_volume = 0.0
    rows = 0

    for row in iter_rows(
        input_path, args.delimiter, args.encoding, args.year, args.month, args.product_only
    ):
        rows += 1
        supplier = (row.get("SUPPLIER") or "").strip() or "(blank)"
        _, _, _, total = measures(row)
        by_supplier[supplier] += total
        itype = (row.get("ITEM TYPE") or "").strip() or "(blank)"
        supplier_type[supplier][itype] += total
        total_volume += total
        try:
            year_supplier[int((row.get("YEAR") or "").strip())][supplier] += total
        except ValueError:
            pass

    print(f"rows_scanned: {rows}")
    print(f"total_units: {total_volume:.2f}")

    if total_volume <= 0:
        print("No positive volume in scope.")
        return

    ranked = by_supplier.most_common()
    top1 = ranked[0][1] if ranked else 0.0
    top5 = sum(v for _, v in ranked[:5])
    print(f"\nconcentration:")
    print(f"  share_top1: {100 * top1 / total_volume:.2f}%")
    print(f"  share_top5: {100 * top5 / total_volume:.2f}%")

    print(f"\n=== Top {args.top_n} suppliers by total_units ===")
    print(f"{'SUPPLIER':50s} {'units':>14s} {'share%':>8s}")
    for name, vol in ranked[: args.top_n]:
        print(f"{name[:50]:50s} {vol:14.2f} {100 * vol / total_volume:7.2f}%")

    print("\n=== ITEM TYPE mix for top 5 suppliers ===")
    for name, vol in ranked[:5]:
        print(f"\n--- {name} (total {vol:.2f}) ---")
        for itype, tvol in supplier_type[name].most_common():
            pct = 100 * tvol / vol if vol > 0 else 0.0
            print(f"  {itype:20s} {tvol:12.2f}  ({pct:.1f}%)")

    mapping = print_consolidation(by_supplier, total_volume)
    print_by_year(year_supplier, mapping)


def main() -> None:
    parser = argparse.ArgumentParser(description="Supplier concentration analysis.")
    parser.add_argument("--input", required=True)
    add_output_argument(parser)
    parser.add_argument("--delimiter", default=",")
    parser.add_argument("--encoding", default=DEFAULT_ENCODING)
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--month", type=int, default=None)
    parser.add_argument("--product-only", action="store_true")
    parser.add_argument(
        "--top-n",
        type=int,
        default=TOP_N_SUPPLIERS,
        help=f"Top N suppliers (default {TOP_N_SUPPLIERS})",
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
    except (OSError, UnicodeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Generate a deterministic, representative IFEval subset.

The full IFEval input contains more unique instruction signatures than can fit
in a small development subset (125 of 191 signatures occur only once), so the
subset is chosen to match the full dataset's distributions instead:

1. Stratify by instruction count (1, 2 or 3 instructions per prompt) and give
   each stratum a proportional share of the 105-prompt subset. This keeps the
   difficulty mix intact; multi-instruction prompts are harder to pass fully.
2. Within each stratum, greedily add the prompt that moves the subset closest
   to the full dataset's proportions of instruction IDs, instruction families,
   family combinations and length relations ("at least" / "less than").
3. Refine with deterministic one-for-one swaps inside each stratum until no
   swap improves the match.

Every instruction family and instruction ID must be represented, otherwise
generation fails. No random numbers, hash ordering, or time-dependent values
are used; ties are broken by the lowest prompt key. Given the same input file,
the 105-prompt output is reproducible.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
REDUCED_SIZE = 105
DEFAULT_INPUT = SCRIPT_DIR / "instruction_following_eval" / "data" / "input_data.jsonl"
DEFAULT_OUTPUT = SCRIPT_DIR / "instruction_following_eval" / "data" / f"input_data_reduced_{REDUCED_SIZE}.jsonl"

# Relative importance of each distribution in the selection objective.  Integer
# weights keep the cost exact, so ties never depend on floating-point summation
# order (which would vary with Python's per-process string hash seed).
FEATURE_WEIGHTS = {"id": 2, "family": 2, "family_combo": 1, "relation": 1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Full IFEval JSONL file")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Reduced IFEval JSONL file")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def family_set(item: dict[str, Any]) -> set[str]:
    return {instruction.split(":", 1)[0] for instruction in item["instruction_id_list"]}


def family_combo(item: dict[str, Any]) -> str:
    return " + ".join(sorted(family_set(item)))


def relations(item: dict[str, Any]) -> Counter:
    return Counter(kwargs["relation"] for kwargs in item["kwargs"] if kwargs and kwargs.get("relation"))


def features(item: dict[str, Any]) -> Counter:
    """Count the distribution features a prompt contributes to the subset."""
    result: Counter = Counter()
    result.update(("id", instruction) for instruction in set(item["instruction_id_list"]))
    result.update(("family", family) for family in family_set(item))
    result[("family_combo", family_combo(item))] += 1
    for relation, count in relations(item).items():
        result[("relation", relation)] += count
    return result


def choose_subset(data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if REDUCED_SIZE > len(data):
        raise ValueError(f"reduced size {REDUCED_SIZE} exceeds dataset size {len(data)}")

    ordered = sorted(data, key=lambda item: item["key"])
    item_features = [features(item) for item in ordered]

    # The target for every feature is its full-dataset count scaled to the
    # reduced subset size. Both sides are multiplied by len(data) so that the
    # deviation |selected - full * REDUCED_SIZE / len(data)| stays an integer.
    full_counts: Counter = Counter()
    for feature_counts in item_features:
        full_counts.update(feature_counts)
    scaled_targets = sorted((feature, count * REDUCED_SIZE) for feature, count in full_counts.items())

    def cost(counts: Counter) -> int:
        return sum(
            FEATURE_WEIGHTS[feature[0]] * abs(counts[feature] * len(data) - target)
            for feature, target in scaled_targets
        )

    # Stratify by instruction count.  Floors leave a number of unallocated
    # slots; largest fractional remainders receive those slots.
    strata: dict[int, list[int]] = defaultdict(list)
    for index, item in enumerate(ordered):
        strata[len(item["instruction_id_list"])].append(index)
    quotas = {size: len(indexes) * REDUCED_SIZE // len(data) for size, indexes in strata.items()}
    remaining_slots = REDUCED_SIZE - sum(quotas.values())
    remainder_order = sorted(
        strata,
        key=lambda size: (-(len(strata[size]) * REDUCED_SIZE / len(data) - quotas[size]), size),
    )
    for size in remainder_order[:remaining_slots]:
        quotas[size] += 1

    # Greedy fill, hardest stratum first.  min() keeps the first (lowest key)
    # candidate on ties.
    counts: Counter = Counter()
    selected_by_stratum: dict[int, list[int]] = {}
    for size in sorted(strata, reverse=True):
        pool = list(strata[size])
        chosen: list[int] = []
        for _ in range(quotas[size]):
            best = min(pool, key=lambda index: cost(counts + item_features[index]))
            pool.remove(best)
            chosen.append(best)
            counts += item_features[best]
        selected_by_stratum[size] = chosen

    # Swap refinement: replace a selected prompt with an unselected one from
    # the same stratum whenever that lowers the cost.  Strictly decreasing
    # cost guarantees termination.
    current_cost = cost(counts)
    improved = True
    while improved:
        improved = False
        for size in sorted(strata, reverse=True):
            chosen = selected_by_stratum[size]
            chosen_set = set(chosen)
            outside = [index for index in strata[size] if index not in chosen_set]
            for position, old_index in enumerate(chosen):
                best_swap = None
                for new_index in outside:
                    trial = counts.copy()
                    trial.subtract(item_features[old_index])
                    trial.update(item_features[new_index])
                    trial_cost = cost(trial)
                    if trial_cost < current_cost and (best_swap is None or trial_cost < best_swap[0]):
                        best_swap = (trial_cost, new_index, trial)
                if best_swap is not None:
                    current_cost, new_index, counts = best_swap
                    chosen[position] = new_index
                    outside.remove(new_index)
                    outside.append(old_index)
                    outside.sort()
                    improved = True

    selected_indexes = sorted(index for chosen in selected_by_stratum.values() for index in chosen)
    # Preserve the source file order in the output.
    source_order = {id(item): position for position, item in enumerate(data)}
    selected = sorted((ordered[index] for index in selected_indexes), key=lambda item: source_order[id(item)])

    all_families = set().union(*(family_set(item) for item in data))
    all_instructions = set().union(*(set(item["instruction_id_list"]) for item in data))
    covered_families = set().union(*(family_set(item) for item in selected))
    covered_instructions = set().union(*(set(item["instruction_id_list"]) for item in selected))
    missing_families = sorted(all_families - covered_families)
    missing_instructions = sorted(all_instructions - covered_instructions)
    if missing_families or missing_instructions:
        raise ValueError(
            "The fixed 105-prompt subset is too small to preserve full instruction coverage. "
            f"Missing families: {missing_families}; "
            f"missing instruction IDs: {missing_instructions}."
        )

    return selected


def main() -> None:
    args = parse_args()
    data = read_jsonl(args.input)
    selected = choose_subset(data)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as file:
        for item in selected:
            output_item = {
                "key": item["key"],
                "prompt": item["prompt"],
                "instruction_id_list": item["instruction_id_list"],
                "kwargs": item["kwargs"],
            }
            file.write(json.dumps(output_item, ensure_ascii=False) + "\n")

    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()

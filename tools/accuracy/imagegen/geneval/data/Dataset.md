# evaluation_metadata_subset.jsonl

A 100-prompt stratified subsample of `evaluation_metadata.jsonl` (the full
GenEval benchmark, 553 rows). Built automatically on first use by
`_build_stratified_subset()` in `geneval.py`.

## Original dataset

- Paper: [GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment](https://arxiv.org/abs/2310.11513) (Ghosh et al., NeurIPS 2023)
- Repo: [djghosh13/geneval](https://github.com/djghosh13/geneval)
- `evaluation_metadata.jsonl`: https://raw.githubusercontent.com/djghosh13/geneval/main/prompts/evaluation_metadata.jsonl
- `object_names.txt`: https://raw.githubusercontent.com/djghosh13/geneval/main/evaluation/object_names.txt

Both files are auto-downloaded to `geneval/data/` on first use by `geneval.py` (`_METADATA_URL`, `_OBJECT_NAMES_URL`).

## How it was built

1. Each of the 553 rows in `evaluation_metadata.jsonl` was grouped by its
   existing `tag` field (`position`, `color_attr`, `two_object`, `colors`,
   `single_object`, `counting`) — GenEval's 6 skill categories.
2. Each tag's share of the 100-prompt sample was allocated proportionally to
   its share of the full 553 (rounded)
3. Within each tag, rows were shuffled (seeded, so the subset is
   reproducible) and the allocated count was taken from the front — i.e. a
   random draw within each stratum, not the first N rows.
4. All selected rows were shuffled together for the final file, so tags
   aren't blocked like they are in the full set.

Stratifying by tag guarantees every skill
is represented close to its full-set proportion, where plain
random sampling could plausibly under/over-represent the smaller tags.

## What it covers — full vs. sample

| Tag | Full (553) | Sample (100) |
|---|---|---|
| position | 18.1% | 18.0% |
| color_attr | 18.1% | 18.0% |
| two_object | 17.9% | 18.0% |
| colors | 17.0% | 17.0% |
| counting | 14.5% | 15.0% |
| single_object | 14.5% | 14.0% |

Tag mix is preserved within ~1pp of the full set for every skill.

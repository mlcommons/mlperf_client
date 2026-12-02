# captions_source_500.tsv

A 500-row stratified subsample of `captions_source.tsv` (the MLCommons
COCO-2014 val captions, 5000 rows), for faster accuracy runs when the full
5000-prompt set is too slow to iterate on.

## How it was built

1. Each of the 5000 captions in `captions_source.tsv` was bucketed into a
   category by keyword match on the caption text: `person`, `animal`,
   `vehicle`, `sports`, `food`, `indoor`, `other` (anything not matched).
2. Each category's share of the sample was allocated proportionally to its
   share of the full 5000 (rounded, with drift corrected against the
   largest categories so the total is exactly 500).
3. Within each category, rows were shuffled and the
   allocated count was taken from the front — i.e. a random draw within
   each stratum, not the first N rows.
4. The 500 selected rows were re-sorted by `id` (ascending) to match the
   ordering convention of the source file.

Stratifying by category (rather than pure random sampling) guarantees the
topic mix is preserved even at n=500, where plain random sampling could
plausibly under/over-represent a rare category like `sports` (4% of the
full set = only ~20 rows at this size).

## What it covers — full vs. sample

| Metric | Full (5000) | Sample (500) |
|---|---|---|
| person | 36.4% | 36.4% |
| other | 19.9% | 20.0% |
| animal | 16.6% | 16.6% |
| vehicle | 9.7% | 9.8% |
| indoor | 7.4% | 7.4% |
| food | 5.8% | 5.8% |
| sports | 4.1% | 4.0% |
| Caption length (words) | mean 10.43, median 10.0, stdev 2.22 | mean 10.41, median 10.0, stdev 2.12 |
| Caption length (chars) | mean 51.79 | mean 51.43 |
| Word length range | 7–33 | 7–26 |

Category buckets are keyword-based, not the official COCO supercategories,
so treat percentages as directional (good enough to confirm the sample
isn't skewed), not a precise taxonomy.
# Same-answer speed checker — a reporting guard for local model runs

## What it is

A small, dependency-free Rust program that reads a table of measured
local-model runs and reports which pairs of runs may honestly be compared
on elapsed time. Two runs are comparable only when every condition that
could change the answer or the cost matches exactly: model family, prompt
set hash, output hash, context length, output token count, decoding
label, and machine. When all of those match, the checker reports the two
elapsed times as recorded, with each run's engine and version beside
them. When any one of them differs, the pair is not compared at all.

## What it does

- Reads a tab-separated run table with one exact header (see sample.tsv).
- Refuses malformed input plainly: duplicate run ids, hashes that are not
  lowercase SHA-256, zero, signed, decimal, or leading-zero numbers, blank
  rows, extra fields, and labels carrying stray spaces.
- Counts the runs read and the comparable pairs found, and prints each
  comparable pair with both elapsed times and which one is lower. A tie
  stays a tie.

## What it does not claim

- It is not a benchmark and produces no score, ranking, or pooled result.
- It does not judge answer quality. Two runs with the same output hash
  produced the same recorded bytes; whether those bytes are good is a
  separate question this tool never touches.
- It trusts the hashes as recorded. It proves that rows match, not that a
  hash was taken over the right bytes; hashes must be taken firsthand at
  measurement time.
- Decoding and machine are exact labels, so a renamed label splits a pair
  rather than joining one wrongly. That strictness is deliberate.

## Files

- same_answer_check.rs — the checker, one file, no dependencies.
- sample.tsv — a two-run sample: 2 runs read, 1 comparable pair found.
- TEST-PROOF.md — how the packet was built and tested, with hashes.

## Build and test

    rustc --edition 2021 --deny warnings --test same_answer_check.rs -o tests
    ./tests
    rustc --edition 2021 --deny warnings same_answer_check.rs -o checker
    ./checker sample.tsv

Licence: Apache License 2.0.

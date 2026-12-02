# Reduced IFEval dataset

This directory contains the original IFEval input and smaller deterministic
subsets for faster development runs.

| File | Prompts | Purpose |
| --- | ---: | --- |
| `input_data.jsonl` | 541 | Full IFEval dataset |
| `input_data_reduced_105.jsonl` | 105 | Reduced development dataset |

## Reduction method

The goal is a subset that looks like a scaled-down copy of the full dataset:

1. **Keep the difficulty mix.** Prompts carry 1, 2 or 3 instructions, and a
   prompt only passes when all of them are followed. The subset keeps the
   same share of each (about 56% / 33% / 11%).
2. **Match the distributions.** Within each group, prompts are added one at a
   time, each time picking the prompt that brings the subset closest to the
   full dataset's proportions of instruction IDs, instruction families,
   family combinations, and "at least" / "less than" length relations.
3. **Refine.** Selected prompts are swapped one-for-one with unselected prompts
   of the same group while that improves the match.

The 105 prompt subset was chosen as the default because it matched the full
dataset most closely of the sizes compared near 100. Its high-level coverage
is:

| Metric | Full | 105 subset | Coverage |
| --- | ---: | ---: | ---: |
| Prompts | 541 | 105 | 19.41% |
| Instruction families | 9 | 9 | 100% |
| Instruction IDs | 25 | 25 | 100% |
| Family combinations | 65 | 38 | 58.46% |
| Signatures | 191 | 66 | 34.55% |

The instruction-count mix is preserved as follows:

| Instructions per prompt | Full prompts | 105 subset | Full % | Subset % |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 305 | 59 | 56.38% | 56.19% |
| 2 | 179 | 35 | 33.09% | 33.33% |
| 3 | 57 | 11 | 10.54% | 10.48% |

The family distribution is also closely preserved:

| Family | Full prompts | 105 subset | Full % | Subset % |
| --- | ---: | ---: | ---: | ---: |
| `detectable_format` | 155 | 30 | 28.65% | 28.57% |
| `keywords` | 148 | 29 | 27.36% | 27.62% |
| `length_constraints` | 133 | 26 | 24.58% | 24.76% |
| `change_case` | 84 | 16 | 15.53% | 15.24% |
| `punctuation` | 66 | 13 | 12.20% | 12.38% |
| `startend` | 66 | 13 | 12.20% | 12.38% |
| `combination` | 65 | 13 | 12.01% | 12.38% |
| `detectable_content` | 52 | 10 | 9.61% | 9.52% |
| `language` | 31 | 6 | 5.73% | 5.71% |

The reduced dataset is therefore suitable for development runs while keeping
all instruction families and instruction IDs represented.

### Signatures

A signature is the combination of instruction IDs present in one prompt. For
example, a prompt containing `keywords:existence` and `punctuation:no_comma`
has the signature `keywords:existence + punctuation:no_comma`.

The full dataset contains 191 signatures, including 125 that occur only once.
A 105-prompt subset cannot represent every signature, so signatures are not a
coverage requirement. The subset instead preserves the distribution of the
individual instruction IDs and instruction families, while still representing
all 25 instruction IDs and all 9 families.

The category names come from the prefix of each `instruction_id`, for example
`keywords`, `length_constraints`, and `detectable_format`. A prompt can contain
several instruction IDs and can contribute to several families.

## Reproduce the file

Run this from the repository root:

```powershell
python .\tools\accuracy\ifeval\generate_reduced_subset.py
```

The generator reads the full `input_data.jsonl` and writes only
`input_data_reduced_105.jsonl`. The high-level coverage data is kept in this
README.

## Determinism

Generation is reproducible because the selector uses a fixed algorithm:

1. Prompts are sorted by `key`.
2. Each prompt is reduced to fixed feature counts for instruction IDs,
   instruction families, family combinations, and length relations.
3. The 105 prompts are divided into fixed proportional quotas for prompts with
   1, 2, or 3 instructions.
4. Within each quota, the selector greedily chooses the prompt with the lowest
   weighted distribution cost. Ties retain sorted key order.
5. Deterministic same-quota swaps are applied only when they strictly reduce
   that cost.

No random numbers, timestamps, hash ordering, or external data are used. The
same source file therefore produces the same selected keys and identical
JSONL output.

## Use it with the IFEval runner

Pass the reduced dataset through the existing config/path arguments and add
`-t tinyifeval`:

```powershell
python .\tools\accuracy\ifeval\ifeval_runner.py `
  -c .\path\to\tinyifeval-config.json `
  --canonical-data-path .\tools\accuracy\ifeval\instruction_following_eval\data\input_data_reduced_105.jsonl `
  -t tinyifeval
```

The config's `IFEvalDataPath` and `--canonical-data-path` must both point to
the reduced file. Accuracy is then scored against those 105 prompts. The
underlying benchmark script retains its existing path handling.

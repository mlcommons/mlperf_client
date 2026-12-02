# GenEval Accuracy Harness

Runs the GenEval compositional-accuracy benchmark through the MLPerf client binary `mlperf-windows.exe` and scores the
output with a Mask2Former object detector + CLIP color classification.

Scores 4 generated images per prompt and averages correctness across them.

## Setup

`mmcv`/`mmdet` only publish pre-built wheels for **Python 3.11**, pinned to specific
`torch`/`torchvision` versions — `requirements.txt` pins exactly those versions.

You do **not** need to install Python 3.11 or manage a venv yourself. `run_geneval_benchmark.py`
runs on any Python 3.9+ interpreter and, on first run, automatically:
1. installs [`uv`](https://github.com/astral-sh/uv) (via `pip install uv`) if not already present,
2. uses it to download an isolated Python 3.11 build and create a venv at `geneval/.venv311/`
   (no manual Python 3.11 install needed),
3. installs `requirements.txt` into that venv,
4. relaunches itself inside that venv to run the actual benchmark.

Subsequent runs reuse `.venv311/` directly, and it's rebuilt automatically if
`requirements.txt` changes.

Build `mlperf-windows.exe` and point `MLPerfProgramPath` at it.

The Mask2Former checkpoint, `evaluation_metadata.jsonl`, and `object_names.txt` are all
downloaded automatically to `geneval/data/` on first use.

By default the harness scores against a 100-prompt stratified subset of the full 553-prompt
set (`data/evaluation_metadata_subset.jsonl`), sampled proportionally across all 6 tags  — built automatically on first use.
To score the full set instead, point `MetadataPath` in `config.json` at
`data/evaluation_metadata.jsonl`.

## Usage

```bash
cd tools/accuracy/imagegen/geneval
python run_geneval_benchmark.py -c config.json
```

| Flag | Description |
|------|--------------|
| `-c, --config` | Config file (required) |
| `-r, --run-config` | Override `RunConfigPath` |
| `-p, --program` | Override `MLPerfProgramPath` |
| `-v, --verbose` | Debug logging |
| `-s, --skip-failed-prompts` | Skip failed prompts |
| `-x, --skip-generation` | Re-score images from a prior run instead of regenerating them. Set `RunID` to the run to re-score, or omit it to use the latest existing run. `MetadataPath`/`MaxPrompts`/`Seeds` etc. must match the original run. |

## Config

See `config.json`.

| Key | Description |
|-----|--------------|
| `MLPerfProgramPath`, `OutputDir`, `RunID` | Same as other accuracy harnesses. |
| `RunConfigPath` / `RunConfigTemplate` | Exactly one required. |
| `MetadataPath` | Optional; defaults to the 100-prompt stratified subset (see Setup above). |
| `MaxPrompts` | Optional cap on prompt count. |
| `PromptChunkSize` | Optional; splits the job into multiple mlperf-windows.exe jobs. |
| `ContinueOnJobFailure` | If a job fails, score whatever other jobs succeeded instead of aborting. |
| `Seed` | Base seed (default 42). Used for round-stepping when `Seeds` isn't set. |
| `Seeds` | Optional array of explicit seeds, e.g. `[42, 43, 44, 45]`. Any length is accepted but always adjusted to exactly 4 (GenEval's paper protocol): more than 4 are truncated to the first 4; fewer are padded up from the max, skipping any value already used (e.g. `[41, 42]` → `[41, 42, 43, 44]`).  |
| `Width`, `Height`, `NumInferenceSteps` | Generation params (default 1024, 1024, 4). |

Relative paths in the config are resolved against the config file's directory; `-r` / `-p` are resolved against the current directory.

## Output

`<OutputDir>/geneval/<run_id>/`: `input_file.json`, `mlperf_config.json`, `results.json` per
job, generated images, and `report.json`:

- `geneval.overall_accuracy`, `geneval.per_skill` (per-tag accuracy), or `{"status": "error", ...}` if scoring failed.

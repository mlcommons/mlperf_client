# CLIP Score Accuracy Harness

Runs an image-gen scenario through the MLPerf client `mlperf-windows.exe` and scores the output with CLIP score.

## Metrics

| Metric | Measures | Dataset |
|--------|----------|-------|
| CLIP | Text-image alignment (cosine similarity x100) | Coco2014 Subset|

## Setup

```bash
pip install -r requirements.txt
```

Build `mlperf-windows.exe` and point `MLPerfProgramPath` at it (or pass `-p`).

## Usage

```bash
cd tools/accuracy/imagegen/clip
python run_clip_benchmark.py -c config.json
```

| Flag | Description |
|------|--------------|
| `-c, --config` | Config file (required) |
| `-r, --run-config` | Override `RunConfigPath` |
| `-p, --program` | Override `MLPerfProgramPath` |
| `-v, --verbose` | Debug logging |
| `-s, --skip-failed-prompts` | Skip failed prompts |
| `-x, --skip-generation` | Re-score images from a prior run instead of regenerating them. Set `RunID` to the run to re-score, or omit it to use the latest existing run. |

## Config

See `config.json`.

| Key | Description |
|-----|--------------|
| `MLPerfProgramPath`, `OutputDir`, `RunID` | Same as other accuracy harnesses. |
| `RunConfigPath` / `RunConfigTemplate` | Exactly one required. |
| `PromptsPath` | MLCommons `captions_source.tsv` (`id`/`caption` columns); see `data/`. |
| `MaxPrompts` | Optional cap on prompt count. |
| `PromptChunkSize` | Optional; splits prompts into multiple mlperf-windows.exe jobs instead of one. |
| `ContinueOnJobFailure` | If a job fails, score whatever other jobs succeeded instead of aborting. |
| `Seed` | Base seed (default 42).|
| `Seeds` | Optional array of explicit seeds, e.g. `[42, 43]`. Any length ≥ 1 generates `len(Seeds)` images per prompt in one job. |
| `Width`, `Height`, `NumInferenceSteps` | Generation params (default 1024, 1024, 4). |

Relative paths in the config are resolved against the config file's directory; `-r` / `-p` are resolved against the current directory.

## Output

`<OutputDir>/clip/<run_id>/`: `input_file.json`, `mlperf_config.json`, `results.json` per job, generated images, and `report.json`:

- `clip.mean_clip_score`, or `{"status": "error", ...}` if CLIP scoring failed.

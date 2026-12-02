"""Run the GenEval compositional accuracy benchmark via mlperf-windows.exe."""

from __future__ import annotations

import sys
from pathlib import Path

_geneval_root = Path(__file__).resolve().parent
if str(_geneval_root) not in sys.path:
    sys.path.insert(0, str(_geneval_root))

from venv_bootstrap import ensure_and_relaunch

# GenEval's detector deps (mmdet/mmcv) only ship Python 3.11 wheels; if we're not already
# running inside the auto-managed 3.11 venv, bootstrap it and relaunch this script there.
ensure_and_relaunch(Path(__file__).resolve())

import os

from loguru import logger

_imagegen_root = _geneval_root.parent
_accuracy_root = _imagegen_root.parent
_REPO_ROOT = _accuracy_root.parent.parent

for _p in (_accuracy_root, _imagegen_root):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mlperf_common import find_latest_run_id, get_run_id

import imagegen_common as common
from geneval import compute_geneval, load_geneval_metadata

DEFAULT_IMAGES_PER_PROMPT = 4


def pad_seeds_to_four(seeds: list[int]) -> list[int]:
    """Cap at 4 seeds (GenEval's paper protocol), padding up from the max if fewer are given."""
    seeds = seeds[:4]
    next_val = max(seeds) + 1
    return seeds + list(range(next_val, next_val + 4 - len(seeds)))


def main(config: dict, skip_failed_prompts: bool, skip_generation: bool = False) -> dict:
    run_config_template = common.load_run_config_template(config, _REPO_ROOT)
    program_path = config["MLPerfProgramPath"]
    continue_on_job_failure = config.get("ContinueOnJobFailure", False)

    seeds = common.resolve_seeds(config)
    if seeds:
        padded = pad_seeds_to_four(seeds)
        if padded != seeds:
            logger.info(f"Adjusted Seeds {seeds} to {padded} (GenEval scores 4 images/prompt)")
        config = {**config, "Seeds": padded}

    output_dir = os.path.join(config["OutputDir"], "geneval")
    run_id_cfg = config.get("RunID")
    if skip_generation and run_id_cfg is None:
        run_id_cfg = find_latest_run_id(output_dir)
        if run_id_cfg is None:
            raise ValueError(f"--skip-generation requires an existing run under {output_dir}, but none was found")
        logger.info(f"--skip-generation: defaulting to latest existing RunID {run_id_cfg}")
    run_id = get_run_id(output_dir, run_id_cfg)
    working_dir = os.path.join(output_dir, str(run_id))
    os.makedirs(working_dir, exist_ok=True)
    logger.info(f"Working dir: {working_dir}")

    metadata_path = config.get("MetadataPath", _geneval_root / "data" / "evaluation_metadata_subset.jsonl")
    metadata = load_geneval_metadata(metadata_path=metadata_path, max_prompts=config.get("MaxPrompts"))
    prompts = [m["prompt"] for m in metadata]
    keys = list(range(len(metadata)))

    image_paths, ordered_keys, images_per_prompt, skipped_count = common.generate_images(
        program_path, run_config_template, config, working_dir,
        keys, prompts, DEFAULT_IMAGES_PER_PROMPT, skip_failed_prompts, continue_on_job_failure,
        skip_generation=skip_generation,
    )
    flat_metadata = [metadata[key] for key in ordered_keys]

    report = common.score_and_report(
        compute_geneval, "geneval", working_dir, ordered_keys, skipped_count,
        image_paths, flat_metadata,
        images_per_prompt=images_per_prompt,
        clip_model=config.get("ClipModel", "ViT-L-14"),
        device=common.device(),
        threshold=config.get("Threshold", 0.3),
        counting_threshold=config.get("CountingThreshold", 0.9),
        max_objects=config.get("MaxObjects", 16),
        nms_threshold=config.get("NmsThreshold", 1.0),
        position_threshold=config.get("PositionThreshold", 0.1),
        bgcolor=config.get("Bgcolor", "#999"),
    )
    if "overall_accuracy" in report["geneval"]:
        logger.info(f"GenEval overall accuracy: {report['geneval']['overall_accuracy']:.4f}")

    return report


if __name__ == "__main__":
    common.run_cli(
        main,
        description="Run the GenEval benchmark using mlperf",
        config_example="tools/accuracy/imagegen/geneval/config.json",
        log_path=_geneval_root / "geneval.log",
    )

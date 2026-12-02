"""Run image-gen accuracy benchmarks (CLIP score) via mlperf-windows.exe.

Generates image through mlperf-windows.exe, then scores it with CLIP.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

from loguru import logger

_clip_root = Path(__file__).resolve().parent
_imagegen_root = _clip_root.parent
_accuracy_root = _imagegen_root.parent
_REPO_ROOT = _accuracy_root.parent.parent

for _p in (_accuracy_root, _imagegen_root):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mlperf_common import find_latest_run_id, get_run_id

import imagegen_common as common
from clip_score import compute_clip_score

DEFAULT_IMAGES_PER_PROMPT = 1


def load_prompts(prompts_path: str, max_prompts: int | None = None) -> tuple[list, list[str]]:
    """Load (keys, prompts) from a .tsv (MLCommons captions_source.tsv id/caption columns)."""
    path = Path(prompts_path)
    if not path.exists():
        raise FileNotFoundError(f"Prompts file not found: {path}")

    if path.suffix == ".tsv":
        keys, prompts = [], []
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                keys.append(int(row["id"]))
                prompts.append(row["caption"])
    elif path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        prompts = data["prompts"] if isinstance(data, dict) else data
        keys = list(range(1, len(prompts) + 1))
    else:
        with open(path, encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
        keys = list(range(1, len(prompts) + 1))

    if max_prompts is not None:
        keys, prompts = keys[:max_prompts], prompts[:max_prompts]
    return keys, prompts


def main(config: dict, skip_failed_prompts: bool, skip_generation: bool = False) -> dict:
    run_config_template = common.load_run_config_template(config, _REPO_ROOT)
    program_path = config["MLPerfProgramPath"]
    continue_on_job_failure = config.get("ContinueOnJobFailure", False)

    output_dir = os.path.join(config["OutputDir"], "clip")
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

    keys, prompts = load_prompts(config["PromptsPath"], config.get("MaxPrompts"))
    prompt_by_key = dict(zip(keys, prompts))

    image_paths, ordered_keys, images_per_prompt, skipped_count = common.generate_images(
        program_path, run_config_template, config, working_dir,
        keys, prompts, DEFAULT_IMAGES_PER_PROMPT, skip_failed_prompts, continue_on_job_failure,
        skip_generation=skip_generation,
    )
    flat_prompts = [prompt_by_key[key] for key in ordered_keys for _ in range(images_per_prompt)]

    report = common.score_and_report(
        compute_clip_score, "clip", working_dir, ordered_keys, skipped_count,
        image_paths, flat_prompts,
        model_name=config.get("Model", "openai/clip-vit-base-patch16"),
        device=common.device(),
        images_per_prompt=images_per_prompt,
    )
    if "mean_clip_score" in report["clip"]:
        logger.info(f"Mean CLIP score: {report['clip']['mean_clip_score']:.4f}")

    return report


if __name__ == "__main__":
    common.run_cli(
        main,
        description="Run image-gen accuracy benchmarks (CLIP score) using mlperf",
        config_example="tools/accuracy/imagegen/clip/config.json",
        log_path=_clip_root / "clip.log",
    )

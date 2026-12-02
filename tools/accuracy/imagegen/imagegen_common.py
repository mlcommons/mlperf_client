"""Shared generation/CLI helpers for the imagegen benchmarks (CLIP score, GenEval)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import groupby
from pathlib import Path

from loguru import logger

from mlperf_common import (
    generate_mlperf_config_file,
    read_last_json_line,
    resolve_config_paths,
    run_mlperf,
    to_absolute_file_uri,
)


def build_arg_parser(description: str, config_example: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-c", "--config", type=str, required=True,
                         help=f"Path to the config file (e.g. {config_example})")
    parser.add_argument("-r", "--run-config", type=str,
                         help="Path to a vendor default run config (overrides RunConfigPath in the config file)")
    parser.add_argument("-p", "--program", type=str,
                         help="Path to mlperf-windows.exe (overrides MLPerfProgramPath in the config file)")
    parser.add_argument("-v", "--verbose", action="store_true", help="If enabled will run the script in verbose mode")
    parser.add_argument("-s", "--skip-failed-prompts", action="store_true",
                         help="If enabled will skip the failed prompts")
    parser.add_argument("-x", "--skip-generation", action="store_true",
                         help="Re-score images from a prior run instead of regenerating them "
                              "(requires RunID, or defaults to the latest existing run)")
    return parser


def device() -> str:
    return "cpu"


def load_run_config_template(config: dict, repo_root: Path) -> dict:
    if config.get("RunConfigPath"):
        with open(config["RunConfigPath"], "r", encoding="utf-8") as f:
            template = json.load(f)
    else:
        template = config.get("RunConfigTemplate")
        if template is None:
            raise ValueError("Either 'RunConfigTemplate' or 'RunConfigPath' must be provided in the config file.")

    # Resolve relative file:// model paths against the repo root when no BaseDir is set.
    for scenario in template.get("Scenarios", []):
        for model in scenario.get("Models", []):
            for key, value in model.items():
                if isinstance(value, str) and value.startswith("file:"):
                    model[key] = to_absolute_file_uri(value, base_dir=str(repo_root))

    return template


def resolve_seeds(config: dict) -> list[int] | None:
    """Read config["Seeds"]; any non-empty array (including a single value) is valid."""
    seeds = config.get("Seeds")
    return seeds if seeds else None


def preprocess(
    config: dict, run_config_template: dict, base_dir: str, keys: list, prompts: list[str], seed: int,
    images_per_prompt: int = 1, seeds: list[int] | None = None,
) -> tuple[list[tuple[str, bool]], dict]:
    """Build one or more mlperf-windows.exe jobs (chunked per PromptChunkSize) under base_dir."""
    chunk_size = config.get("PromptChunkSize")
    if not chunk_size:
        chunks = [(keys, prompts)]
    else:
        chunks = [
            (keys[i:i + chunk_size], prompts[i:i + chunk_size])
            for i in range(0, len(prompts), chunk_size)
        ]

    input_file_paths = []
    job_prompt_keys = {}
    for i, (chunk_keys, chunk_prompts) in enumerate(chunks):
        job_dir = base_dir if chunk_size is None else os.path.join(base_dir, f"job_{i}")
        os.makedirs(job_dir, exist_ok=True)
        input_file_path = os.path.join(job_dir, "input_file.json")
        image_generation = {
            "width": config.get("Width", 1024),
            "height": config.get("Height", 1024),
            "num_inference_steps": config.get("NumInferenceSteps", 4),
            "seed": seed,
        }
        if seeds:
            image_generation["seeds"] = seeds
            image_generation["num_images_per_prompt"] = len(seeds)
        else:
            image_generation["num_images_per_prompt"] = images_per_prompt
        payload = {
            "model_config": {"image_generation": image_generation},
            "prompts": chunk_prompts,
        }
        with open(input_file_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False, indent=4))
        input_file_paths.append(input_file_path)
        job_prompt_keys[os.path.abspath(job_dir)] = (chunk_keys, chunk_prompts)

    generated_configs = generate_mlperf_config_file(input_file_paths, run_config_template, base_dir_context=config)
    return generated_configs, job_prompt_keys


def keys_for_results(
    results_json: str, job_prompt_keys: dict, result_prompts: list[str], images_per_prompt: int = 1
) -> list:
    """Recover the original key for each prompt in result_prompts, matching up to
    images_per_prompt consecutive repeats per slot before advancing to the next one."""
    job_dir = os.path.dirname(results_json)
    if os.path.basename(job_dir) == "updated_files":
        job_dir = os.path.dirname(job_dir)
    job_dir = os.path.abspath(job_dir)

    chunk_keys, chunk_prompts = job_prompt_keys[job_dir]
    keys = []
    i = 0
    consumed = 0
    for prompt in result_prompts:
        if consumed == 0 or chunk_prompts[i] != prompt or consumed >= images_per_prompt:
            if consumed > 0:
                i += 1
            consumed = 0
            while i < len(chunk_prompts) and chunk_prompts[i] != prompt:
                i += 1
            if i >= len(chunk_prompts):
                raise ValueError(f"{results_json}: could not match returned prompt to its original key: {prompt!r}")
        keys.append(chunk_keys[i])
        consumed += 1
    return keys


def collect_existing_results_jsons(config_paths: list[tuple[str, bool]]) -> list[str]:
    """Locate each job's already-produced results.json (or its --skip-failed-prompts
    updated_files/ copy) without invoking mlperf-windows.exe. Raises if a job was never
    actually run, since there is nothing to re-score in that case."""
    results_jsons = []
    for config_path, _skip in config_paths:
        output_dir = os.path.dirname(config_path)
        updated_results_path = os.path.join(output_dir, "updated_files", "results.json")
        results_path = os.path.join(output_dir, "results.json")
        if os.path.isfile(updated_results_path):
            results_jsons.append(updated_results_path)
        elif os.path.isfile(results_path):
            results_jsons.append(results_path)
        else:
            raise FileNotFoundError(
                f"--skip-generation was set but no results.json exists at {output_dir}; "
                "run the benchmark normally first."
            )
    return results_jsons


def generate_and_collect(
    program_path: str,
    run_config_template: dict,
    config: dict,
    base_dir: str,
    keys: list,
    prompts: list[str],
    seed: int,
    skip_failed_prompts: bool,
    continue_on_job_failure: bool,
    images_per_prompt: int = 1,
    seeds: list[int] | None = None,
    skip_generation: bool = False,
) -> tuple[list[str], list]:
    """Run one generation pass and collect (image_paths, keys), each original key
    repeated images_per_prompt times consecutively.

    skip_generation=True re-scores a prior run's already-generated images instead of
    invoking mlperf-windows.exe again."""
    if seeds:
        images_per_prompt = len(seeds)
    generated_configs, job_prompt_keys = preprocess(
        config, run_config_template, base_dir, keys, prompts, seed, images_per_prompt, seeds
    )
    if skip_generation:
        results_jsons = collect_existing_results_jsons(generated_configs)
    else:
        results_jsons, mlperf_skipped = run_mlperf(program_path, generated_configs, skip_failed_prompts, continue_on_job_failure)
        if mlperf_skipped:
            logger.info(f"mlperf reported {mlperf_skipped} prompt(s) skipped via --skip-failed-prompts")

    out_image_paths, out_keys = [], []
    for results_json in results_jsons:
        result = read_last_json_line(results_json)
        if not result.get("Is Image Benchmark", False):
            logger.error(
                f"{results_json}: job failed (Benchmark Success={result.get('Benchmark Success')}), skipping"
            )
            continue

        job_image_paths = result.get("Output Image Paths", [])
        job_prompts = result.get("Input Prompts", [])
        if len(job_image_paths) != len(job_prompts):
            logger.error(
                f"{results_json}: mismatched Output Image Paths ({len(job_image_paths)}) and "
                f"Input Prompts ({len(job_prompts)}), skipping"
            )
            continue

        out_image_paths += job_image_paths
        out_keys += keys_for_results(results_json, job_prompt_keys, job_prompts, images_per_prompt)

    return out_image_paths, out_keys


def generate_rounds_and_collect(
    program_path: str,
    run_config_template: dict,
    config: dict,
    base_dir: str,
    keys: list,
    prompts: list[str],
    base_seed: int,
    rounds: int,
    skip_failed_prompts: bool,
    continue_on_job_failure: bool,
    skip_generation: bool = False,
) -> tuple[list[str], list]:
    """Fallback for backends with no seeds array: run `rounds` generation passes with
    seed = base_seed + round_index, keeping only keys present in every round."""
    round_maps = []
    for r in range(rounds):
        round_dir = base_dir if rounds == 1 else os.path.join(base_dir, f"round_{r}")
        if rounds > 1:
            logger.info(f"Generating images: round {r + 1}/{rounds} ...")
        image_paths, out_keys = generate_and_collect(
            program_path, run_config_template, config, round_dir,
            keys, prompts, base_seed + r, skip_failed_prompts, continue_on_job_failure,
            skip_generation=skip_generation,
        )
        round_maps.append(dict(zip(out_keys, image_paths)))

    common_keys = set(round_maps[0])
    for round_map in round_maps[1:]:
        common_keys &= set(round_map)
    ordered_keys = [k for k in keys if k in common_keys]

    out_image_paths, out_keys = [], []
    for k in ordered_keys:
        out_image_paths += [round_map[k] for round_map in round_maps]
        out_keys += [k] * rounds

    return out_image_paths, out_keys


def generate_images(
    program_path: str,
    run_config_template: dict,
    config: dict,
    working_dir: str,
    keys: list,
    prompts: list[str],
    default_images_per_prompt: int,
    skip_failed_prompts: bool,
    continue_on_job_failure: bool,
    skip_generation: bool = False,
) -> tuple[list[str], list, int, int]:
    """Resolve Seed/Seeds, generate images, and keep only keys with a full image set.

    skip_generation=True re-scores a prior run's already-generated images instead of
    invoking mlperf-windows.exe again (the run's config/prompts/seeds must be unchanged).

    Returns (image_paths, ordered_keys, images_per_prompt, skipped_count).
    """
    seeds = resolve_seeds(config)
    seed = config.get("Seed", 42)

    if seeds:
        images_per_prompt = len(seeds)
        logger.info(f"Using seed={seed} and seeds={seeds} from config")
        image_paths, out_keys = generate_and_collect(
            program_path, run_config_template, config, working_dir,
            keys, prompts, seed, skip_failed_prompts, continue_on_job_failure,
            seeds=seeds, skip_generation=skip_generation,
        )
    else:
        images_per_prompt = default_images_per_prompt
        image_paths, out_keys = generate_rounds_and_collect(
            program_path, run_config_template, config, working_dir,
            keys, prompts, seed, images_per_prompt,
            skip_failed_prompts, continue_on_job_failure,
            skip_generation=skip_generation,
        )

    ordered_keys, grouped_image_paths = [], []
    i = 0
    for key, group in groupby(out_keys):
        run_length = sum(1 for _ in group)
        if run_length == images_per_prompt:
            ordered_keys.append(key)
            grouped_image_paths += image_paths[i:i + run_length]
        i += run_length

    skipped_count = len(keys) - len(ordered_keys)
    if skipped_count > 0:
        logger.warning(f"{skipped_count}/{len(keys)} prompts did not produce a full set of images")
    if not ordered_keys:
        raise ValueError("No prompts produced a full set of images_per_prompt images")

    return grouped_image_paths, ordered_keys, images_per_prompt, skipped_count


def score_and_report(
    compute_fn, report_key: str, working_dir: str, keys: list, skipped_count: int, *args, **kwargs
) -> dict:
    """Run compute_fn, stamp timing/ids, write report.json, and re-raise on failure."""
    report = {}
    error = None

    logger.info(f"Running {report_key} ...")
    start = time.time()
    try:
        result = compute_fn(*args, **kwargs)
        result["_elapsed_seconds"] = time.time() - start
        for sample, key in zip(result["per_sample"], keys):
            sample["id"] = key
        report[report_key] = result
    except Exception as e:
        logger.error(f"{report_key} scoring failed: {e}")
        report[report_key] = {"status": "error", "error": str(e)}
        error = e

    if skipped_count > 0:
        report["SkippedPromptsCount"] = skipped_count

    report_path = os.path.join(working_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(report, ensure_ascii=False, indent=4))
    logger.info(f"Wrote report: {report_path}")

    if error is not None:
        raise RuntimeError(f"{report_key} scoring failed (see {report_path})") from error

    return report


def setup_logging(log_path: Path, verbose: bool) -> None:
    logger.remove()
    logger_format = "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | " \
                    "<level>{level: <8}</level> | " \
                    "<cyan>{module}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    level = "DEBUG" if verbose else "INFO"
    logger.add(str(log_path), format=logger_format, level=level, rotation="10 MB")
    logger.add(sys.stdout, format=logger_format, level=level)


def run_cli(main_fn, description: str, config_example: str, log_path: Path) -> None:
    """Shared __main__ entry point: parse args, set up logging, load config, run main_fn."""
    args = build_arg_parser(description, config_example).parse_args()
    setup_logging(log_path, args.verbose)

    with open(args.config) as f:
        config = json.load(f)
    resolve_config_paths(config, args.config,
                         ["MLPerfProgramPath", "OutputDir", "RunConfigPath", "PromptsPath", "MetadataPath"])

    if args.run_config:
        config["RunConfigPath"] = args.run_config
        config["RunConfigTemplate"] = None

    if args.program:
        config["MLPerfProgramPath"] = args.program

    try:
        if not os.path.exists(config["MLPerfProgramPath"]):
            raise ValueError(f"{config['MLPerfProgramPath']} does not exist")
        if config.get("RunConfigTemplate") is None and not config.get("RunConfigPath"):
            raise ValueError("Either 'RunConfigTemplate' or 'RunConfigPath' must be provided in the config file.")

        main_fn(config, args.skip_failed_prompts, args.skip_generation)
    except Exception as e:
        logger.error(e)
        raise e

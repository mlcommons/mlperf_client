"""Rebuild validated AMD computational model files from pinned public HF inputs."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_relative(root: Path, name: str) -> Path:
    path = root / Path(name)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Recipe path escapes its root: {name}")
    return path


def apply_changes(source: dict, changes: list[dict]) -> dict:
    result = copy.deepcopy(source)
    for change in changes:
        parent = result
        for key in change["path"][:-1]:
            parent = parent[key]
        key = change["path"][-1]
        if change["op"] == "remove":
            del parent[key]
        elif change["op"] == "replace":
            if key not in parent:
                raise KeyError(f"Metadata replacement target is missing: {change['path']}")
            parent[key] = copy.deepcopy(change["value"])
        elif change["op"] == "add":
            if key in parent:
                raise ValueError(f"Metadata addition already exists: {change['path']}")
            parent[key] = copy.deepcopy(change["value"])
        else:
            raise ValueError(f"Unsupported metadata operation: {change['op']}")
    return result


def render_json(value: dict, rendering: dict) -> bytes:
    if rendering.get("engine") == "windows-powershell-5.1":
        script = (
            "[Console]::InputEncoding=[Text.UTF8Encoding]::new($false);"
            "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);"
            "if($PSVersionTable.PSVersion.Major -ne 5){throw 'Exact validated serialization requires Windows PowerShell 5.1.'};"
            "$value=ConvertFrom-Json -InputObject ([Console]::In.ReadToEnd());"
            "[Console]::Out.Write(($value|ConvertTo-Json -Depth 100))"
        )
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            input=json.dumps(value, ensure_ascii=False).encode("utf-8"), capture_output=True, check=True,
        )
        return result.stdout.rstrip(b"\r\n") + b"\n"
    text = json.dumps(value, indent=rendering["indent"], ensure_ascii=rendering["ensure_ascii"])
    if rendering["trailing_newline"]:
        text += "\n"
    if rendering["newline"] == "CRLF":
        text = text.replace("\n", "\r\n")
    elif rendering["newline"] != "LF":
        raise ValueError("Unsupported metadata newline convention.")
    return text.encode("utf-8")


def derive_special_tokens(source: Path) -> dict:
    config, tokenizer = read(source / "tokenizer_config.json"), read(source / "tokenizer.json")
    eos, pad = config.get("eos_token"), config.get("pad_token")
    return {
        "additional_special_tokens": [
            item["content"] for item in tokenizer.get("added_tokens", [])
            if item.get("special") and item.get("content") not in {eos, pad}
        ],
        "eos_token": eos, "pad_token": pad,
    }


def download_source(recipe: dict, directory: Path, graphs_only: bool) -> None:
    from huggingface_hub import BucketFile, HfApi, hf_hub_download, download_bucket_files
    source = recipe["public_source"]
    files = [item for item in recipe["inputs"] if not (graphs_only and item["path"].endswith(".data"))]
    if source["kind"] == "model":
        info = HfApi(token=False).model_info(source["id"], revision=source["revision"])
        if info.private or info.sha != source["revision"]:
            raise ValueError("The source is not the pinned public HF revision.")
        for item in files:
            hf_hub_download(source["id"], item["path"], revision=source["revision"], local_dir=directory, token=False)
    elif source["kind"] == "bucket":
        selected = []
        for item in files:
            pinned = BucketFile(type="file", path=item["path"], size=item["bytes"], xetHash=item["xet_hash"])
            target = checked_relative(directory, item["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            selected.append((pinned, str(target)))
        download_bucket_files(source["id"], files=selected, token=False, raise_on_missing_files=True)
    else:
        raise ValueError("Unsupported public-source kind.")


def check_versions(recipe: dict) -> None:
    for name, expected in recipe["graph_tool_versions"].items():
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise ValueError(f"Exact graph reconstruction requires {name}=={expected}; found {actual}.")


def build_graph(source: Path, destination: Path, step: dict, work: Path) -> None:
    import onnx
    if step["operation"] == "copy":
        shutil.copyfile(source, destination)
        return
    model = onnx.load(str(source), load_external_data=False)
    if step["operation"] == "hip65-softplus":
        from hip65_compat import lower_softplus
        replacements = lower_softplus(model)
        if replacements != step["expected_replacements"]:
            raise ValueError(f"Unexpected FP32 Softplus count: {replacements}.")
    elif step["operation"] not in {"external-data-rename", "gemma-hip-decoder"}:
        raise ValueError(f"Unsupported graph transform: {step['operation']}")
    for tensor in model.graph.initializer:
        for entry in tensor.external_data:
            if entry.key == "location":
                entry.value = step.get("external_renames", {}).get(entry.value, entry.value)
    if step["operation"] == "gemma-hip-decoder":
        prepared = work / "gemma-decoder-relocated.onnx"
        onnx.save_model(model, str(prepared))
        subprocess.run([
            sys.executable, str(Path(__file__).parent / "gemma_hip_compat.py"),
            str(prepared), str(destination),
        ], check=True)
    else:
        onnx.save_model(model, str(destination))


def materialize(source: Path, destination: Path) -> None:
    if source.stat().st_dev == destination.parent.stat().st_dev:
        destination.hardlink_to(source)
    else:
        shutil.copyfile(source, destination)


def create_archives(recipe: dict, model: Path) -> list[dict]:
    archives = []
    for name, spec in recipe["archives"].items():
        target = model / name
        with zipfile.ZipFile(target, "w", allowZip64=True) as archive:
            for item in spec["entries"]:
                path = checked_relative(model, item["path"])
                info = zipfile.ZipInfo(item["path"], date_time=tuple(item["zip_date_time"]))
                for field in ("compress_type", "create_system", "external_attr", "internal_attr",
                              "create_version", "extract_version"):
                    setattr(info, field, item[field])
                info.extract_version = item.get("local_header_version", item["extract_version"])
                info.file_size = path.stat().st_size
                # ZipInfo has no public compression-level setter on the pinned Python 3.11 producer.
                if not hasattr(info, "_compresslevel"):
                    raise RuntimeError("The producer ZIP API does not support the recorded compression level.")
                setattr(info, "_compresslevel", spec["compression_level"])
                with path.open("rb") as incoming, archive.open(
                    info, "w", force_zip64=item.get("force_zip64", item["extract_version"] >= 45),
                ) as outgoing:
                    shutil.copyfileobj(incoming, outgoing, length=16 * 1024 * 1024)
        actual = sha256(target)
        archives.append({"path": name, "sha256": actual,
                         "matches_validated_container": actual == spec["validated_archive_sha256"]})
    return archives


def rebuild(args: argparse.Namespace) -> dict:
    recipe = read(args.recipe)
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a fresh rebuild directory: {args.output_dir}")
    if args.download:
        download_source(recipe, args.source_dir, args.graphs_only)
    check_versions(recipe)
    source_files = {item["path"]: item for item in recipe["inputs"]}
    used = {step["source"] for step in recipe["outputs"] if "source" in step
            and not (args.graphs_only and step["target"].endswith(".data"))}
    if any(step["operation"] == "derive-special-tokens-map" for step in recipe["outputs"]):
        used.update(("tokenizer.json", "tokenizer_config.json"))
    for name in sorted(used):
        expected = source_files[name]["sha256"]
        if not expected:
            raise ValueError(f"Source SHA-256 is not yet established: {name}. Do not certify a full rebuild.")
        path = checked_relative(args.source_dir, name)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Public input bytes do not match the pinned source: {name}.")
    model, work = args.output_dir / "model", args.output_dir / "work"
    model.mkdir(parents=True)
    work.mkdir()
    verified, skipped = [], []
    for step in recipe["outputs"]:
        if args.graphs_only and step["target"].endswith(".data"):
            skipped.append(step["target"])
            continue
        expected = step["validated_sha256"]
        if not expected:
            raise ValueError(f"Validated output identity is not yet established: {step['target']}.")
        target = checked_relative(model, step["target"])
        target.parent.mkdir(parents=True, exist_ok=True)
        source = checked_relative(args.source_dir, step["source"]) if "source" in step else None
        operation = step["operation"]
        if target.suffix == ".onnx":
            if source is None:
                raise ValueError(f"A graph transform must identify its public input: {step['target']}")
            build_graph(source, target, step, work)
        elif operation == "copy":
            if source is None:
                raise ValueError(f"A copy must identify its public input: {step['target']}")
            materialize(source, target)
        elif operation == "json-transform":
            if source is None:
                raise ValueError(f"A metadata transform must identify its public input: {step['target']}")
            target.write_bytes(render_json(apply_changes(read(source), step["changes"]), step["rendering"]))
        elif operation == "derive-special-tokens-map":
            target.write_bytes(render_json(derive_special_tokens(args.source_dir), step["rendering"]))
        else:
            raise ValueError(f"Unsupported rebuild operation: {operation}")
        actual = sha256(target)
        if actual != expected:
            raise ValueError(f"Reconstructed file does not match the validated model: {step['target']}; "
                             f"expected {expected}, got {actual}.")
        verified.append({"path": step["target"], "bytes": target.stat().st_size, "sha256": actual})
    archives = create_archives(recipe, model) if not args.graphs_only else []
    result = {
        "model": recipe["model"], "public_source": recipe["public_source"],
        "recipe_sha256": sha256(args.recipe), "complete_computational_model": not skipped,
        "graphs_only": args.graphs_only, "verified_output_files": verified,
        "skipped_large_weights": skipped, "archives": archives,
        "scope": "Every listed graph/config/tokenizer/output file is compared to the validated bytes. "
                 "Graphs-only is not a full model rebuild. Archive-container identity is reported separately.",
    }
    (args.output_dir / "rebuild-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--graphs-only", action="store_true")
    result = rebuild(parser.parse_args())
    print(json.dumps({"model": result["model"], "complete_computational_model": result["complete_computational_model"],
                      "verified_output_files": len(result["verified_output_files"]),
                      "graphs_only": result["graphs_only"]}, indent=2))

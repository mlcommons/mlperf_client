"""Reconstruct this submission's three runtime payloads from pinned public sources."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(model: Path, spec: dict) -> None:
    for item in spec["payloads"]:
        path = model / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError(f"Payload does not match this submission: {path}")
    print(json.dumps({"model": spec["name"], "verified_payloads": spec["payloads"]}, indent=2))


def run(script: str, *arguments) -> None:
    subprocess.run([sys.executable, str(HERE / script), *map(str, arguments)], check=True)


def rebuild(output: Path, spec: dict) -> None:
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source"
    if spec["kind"] == "public-onnx-transform":
        run("rebuild_public_hip_model.py", "--recipe", HERE / spec["base_recipe"],
            "--source-dir", source, "--output-dir", output / "base", "--download")
        result = read(output / "base/rebuild-result.json")
        if not result["complete_computational_model"] or not all(
            item["matches_validated_container"] for item in result["archives"]
        ):
            raise ValueError("Base reconstruction is not fully byte-identical")
        base = output / "base/model"
    else:
        source.mkdir()
        for item in read(HERE / spec["base_recipe"])["files"]:
            target = source / item["path"]
            if target.parent != source:
                raise ValueError("Unexpected payload path in public source lock")
            with urlopen(item["url"], timeout=300) as incoming, target.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing, length=16 * 1024 * 1024)
            if target.stat().st_size != item["bytes"] or digest(target) != item["sha256"].lower():
                raise ValueError(f"Public source identity mismatch: {target.name}")
        base = source
    model = output / "model"
    model.mkdir()
    for item in spec["payloads"]:
        shutil.copyfile(base / item["path"], model / item["path"])
    if spec.get("canonical_recipe"):
        repaired = output / "canonical-tokenizer.zip"
        run("repair_public_hip_tokenizer.py", "--recipe", HERE / spec["canonical_recipe"],
            "--base-tokenizer", base / "tokenizer.zip", "--canonical-dir", output / "canonical",
            "--output", repaired, "--download")
        shutil.copyfile(repaired, model / "tokenizer.zip")
    if spec.get("chunk_recipe"):
        recipe = read(HERE / spec["chunk_recipe"])
        configured = output / "chunk512.zip"
        run("configure_public_hip_search.py", "--recipe", HERE / spec["chunk_recipe"],
            "--base-archive", base / recipe["archive_name"], "--output", configured)
        shutil.copyfile(configured, model / recipe["archive_name"])
    verify(model, spec)
    (output / "verified-submission.json").write_text(
        json.dumps({"model": spec["name"], "payloads": spec["payloads"]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--output", type=Path, help="Fresh rebuild directory; never use the submission folder.")
    actions.add_argument("--verify-model", type=Path, help="Hash-check existing three-file model directory.")
    args = parser.parse_args()
    specification = read(HERE / "submission.json")
    if args.verify_model:
        verify(args.verify_model, specification)
    else:
        rebuild(args.output, specification)

"""Reproduce pinned GenAI search metadata in its model-data or tokenizer archive."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import zipfile


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(data)
        return digest.hexdigest()


def without_zip64(extra: bytes) -> bytes:
    result = bytearray()
    offset = 0
    while offset < len(extra):
        if offset + 4 > len(extra):
            raise ValueError("Malformed source ZIP extra-field header.")
        kind, length = struct.unpack_from("<HH", extra, offset)
        end = offset + 4 + length
        if end > len(extra):
            raise ValueError("Malformed source ZIP extra-field payload.")
        if kind != 1:
            result.extend(extra[offset:end])
        offset = end
    return bytes(result)


def rewrite_archive(
    source: Path, output: Path, chunk_size: int, source_sha256: str, config_sha256: str,
) -> dict:
    if output.exists() or output.with_name(output.name + ".partial").exists():
        raise FileExistsError("Use a fresh output; never overwrite a measured model or retained attempt.")
    if file_hash(source) != source_sha256:
        raise ValueError("The model-data archive does not match the pinned public base.")
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(set(names)) != len(names) or names.count("genai_config.json") != 1:
            raise ValueError("The source must contain exactly one unambiguous root GenAI configuration.")
        config_bytes = archive.read("genai_config.json")
        if hashlib.sha256(config_bytes).hexdigest() != config_sha256:
            raise ValueError("The original GenAI configuration differs from the verified baseline.")
        config = json.loads(config_bytes.decode("utf-8-sig"))
        if (type(chunk_size) is not int or chunk_size <= 0 or
                chunk_size > config["model"]["context_length"]):
            raise ValueError("Prefill chunk size must be a positive integer within the model context.")
        if "chunk_size" in config["search"]:
            raise ValueError("The pinned base unexpectedly already contains a prefill chunk setting.")
        patched = copy.deepcopy(config)
        patched["search"]["chunk_size"] = chunk_size
        # Match the validated Windows metadata bytes on every reconstruction host.
        replacement = (json.dumps(patched, indent=2) + "\n").replace("\n", "\r\n").encode("utf-8")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".partial")
        members = []
        with zipfile.ZipFile(temporary, "w") as target:
            target.comment = archive.comment
            for entry in entries:
                info = copy.copy(entry)
                info.extra = without_zip64(entry.extra)
                info.compress_type = zipfile.ZIP_STORED
                changed = entry.filename == "genai_config.json"
                if changed:
                    target.writestr(info, replacement)
                    size = len(replacement)
                    digest = hashlib.sha256(replacement)
                else:
                    size = entry.file_size
                    digest = hashlib.sha256()
                    with archive.open(entry) as incoming, target.open(
                        info, "w", force_zip64=entry.file_size >= zipfile.ZIP64_LIMIT,
                    ) as outgoing:
                        for data in iter(lambda: incoming.read(8 * 1024 * 1024), b""):
                            outgoing.write(data)
                            digest.update(data)
                members.append({
                    "path": entry.filename, "bytes": size, "sha256": digest.hexdigest(),
                    "replaced": changed,
                })
    with zipfile.ZipFile(temporary) as archive:
        if archive.namelist() != names:
            raise ValueError("Repacked model-data archive membership or order changed.")
        for member in members:
            with archive.open(member["path"]) as stream:
                digest = hashlib.sha256()
                for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(data)
            if digest.hexdigest() != member["sha256"]:
                raise ValueError(f"Repacked model-data member changed: {member['path']}")
    temporary.rename(output)
    return {
        "output": str(output), "output_sha256": file_hash(output), "members": members,
        "source_sha256": source_sha256, "original_genai_config_sha256": config_sha256,
        "genai_config_sha256": hashlib.sha256(replacement).hexdigest(),
        "only_semantic_change": {"search.chunk_size": chunk_size},
        "archive_format": "stored-preserved-metadata-zip64-v1",
        "weights_graphs_and_tokenizer_changed": False,
    }


def configure(recipe_path: Path, source: Path, output: Path) -> dict:
    recipe = json.loads(recipe_path.read_text(encoding="utf-8-sig"))
    base = recipe_path.parent / recipe["base_recipe"]
    if file_hash(base) != recipe["base_recipe_sha256"]:
        raise ValueError("The pinned base reconstruction recipe changed.")
    source_sha256 = recipe.get("base_archive_sha256") or recipe.get("base_model_data_zip_sha256")
    output_sha256 = recipe.get("expected_archive_sha256") or recipe.get("expected_model_data_zip_sha256")
    if not source_sha256 or not output_sha256:
        raise ValueError("The recipe must pin both source and output archive identities.")
    result = rewrite_archive(
        source, output, recipe["genai_search"]["chunk_size"],
        source_sha256, recipe["base_genai_config_sha256"],
    )
    if result["genai_config_sha256"] != recipe["expected_genai_config_sha256"]:
        raise ValueError("The GenAI metadata differs from the pinned search variant.")
    if result["output_sha256"] != output_sha256:
        raise ValueError("The reconstructed GenAI-containing ZIP differs from the pinned variant.")
    return {"model": recipe["model"], "recipe_sha256": file_hash(recipe_path), **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--base-archive", "--base-data-zip", dest="base_archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = configure(args.recipe, args.base_archive, args.output)
    receipt = args.output.with_name(args.output.name + ".rebuild-result.json")
    receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))

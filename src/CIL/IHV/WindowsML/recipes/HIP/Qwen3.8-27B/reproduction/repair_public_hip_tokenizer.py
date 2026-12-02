"""Reproduce the canonical Qwen tokenizer metadata correction without changing model weights."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import zipfile


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_token_identity(original: dict, canonical: dict) -> None:
    def merges(value):
        return [item.split(" ") if isinstance(item, str) else item for item in value]

    if (original["model"]["vocab"] != canonical["model"]["vocab"] or
            merges(original["model"]["merges"]) != merges(canonical["model"]["merges"])):
        raise ValueError("Canonical metadata changes vocabulary IDs or trained BPE merge rules.")
    tokens = lambda value: {item["content"]: item["id"] for item in value["added_tokens"]}
    if tokens(original) != tokens(canonical):
        raise ValueError("Canonical metadata changes special-token IDs.")
    if original.get("normalizer") != canonical.get("normalizer"):
        raise ValueError("Canonical metadata changes text normalization; this repair does not cover that change.")


def rewrite_archive(
    source: Path, canonical: dict[str, bytes], output: Path, *, replacement_scope: str = "canonical_pair",
) -> dict:
    if output.exists():
        raise FileExistsError("Use a fresh output path; never overwrite a measured tokenizer.")
    if set(canonical) != {"tokenizer.json", "tokenizer_config.json"}:
        raise ValueError("Exactly the canonical tokenizer and tokenizer configuration are required.")
    if replacement_scope not in {"canonical_pair", "pre_tokenizer_only"}:
        raise ValueError("Unsupported tokenizer replacement scope.")
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        if len({item.filename for item in entries}) != len(entries):
            raise ValueError("Duplicate entries in the source tokenizer archive.")
        if not set(canonical).issubset({item.filename for item in entries}):
            raise ValueError("The source tokenizer archive is missing a canonical replacement entry.")
        original = json.loads(archive.read("tokenizer.json").decode("utf-8-sig"))
        official = json.loads(canonical["tokenizer.json"].decode("utf-8-sig"))
        replacements = canonical
        preserved_export_tokens = {}
        if replacement_scope == "pre_tokenizer_only":
            original_tokens = {item["content"]: item["id"] for item in original["added_tokens"]}
            official_tokens = {item["content"]: item["id"] for item in official["added_tokens"]}
            if any(original_tokens.get(content) != token_id for content, token_id in official_tokens.items()):
                raise ValueError("The official tokenizer introduces or remaps a special token.")
            comparison = copy.deepcopy(official)
            comparison["added_tokens"] = original["added_tokens"]
            validate_token_identity(original, comparison)
            repaired = copy.deepcopy(original)
            repaired["pre_tokenizer"] = official["pre_tokenizer"]
            replacements = {
                "tokenizer.json": (json.dumps(repaired, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"),
            }
            preserved_export_tokens = {
                content: token_id for content, token_id in original_tokens.items() if content not in official_tokens
            }
        else:
            validate_token_identity(original, official)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".partial")
        members = []
        with zipfile.ZipFile(temporary, "w") as target:
            for item in entries:
                data = replacements[item.filename] if item.filename in replacements else archive.read(item)
                target.writestr(copy.copy(item), data)
                members.append({
                    "path": item.filename, "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(), "replaced": item.filename in replacements,
                })
    temporary.replace(output)
    return {
        "output": str(output), "output_sha256": file_hash(output), "members": members,
        "replacement_scope": replacement_scope, "preserved_export_special_tokens": preserved_export_tokens,
    }


def repair(recipe: dict, source: Path, canonical_dir: Path, output: Path, download: bool) -> dict:
    if file_hash(source) != recipe["base_tokenizer_sha256"]:
        raise ValueError("The starting tokenizer does not match the exact public base reconstruction.")
    public = recipe["canonical_source"]
    replacements = {}
    for item in public["files"]:
        name = item["path"]
        if name not in {"tokenizer.json", "tokenizer_config.json"}:
            raise ValueError("Unexpected canonical source filename.")
        path = canonical_dir / name
        if not path.exists() and download:
            canonical_dir.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{public['id']}/resolve/{public['revision']}/{name}"
            with urlopen(url, timeout=120) as response:
                path.write_bytes(response.read())
        if path.stat().st_size != item["bytes"] or file_hash(path) != item["sha256"]:
            raise ValueError(f"Pinned public canonical input changed: {name}")
        replacements[name] = path.read_bytes()
    result = rewrite_archive(source, replacements, output, replacement_scope=recipe.get("replacement_scope", "canonical_pair"))
    if result["output_sha256"] != recipe["expected_tokenizer_sha256"]:
        raise ValueError("The reconstructed canonical tokenizer ZIP differs from its recorded identity.")
    return {
        "model": recipe["model"], "base_recipe_sha256": recipe["base_recipe_sha256"],
        "base_tokenizer_sha256": recipe["base_tokenizer_sha256"], "canonical_source": public,
        "graphs_weights_vocabulary_and_merge_rules_changed": False, **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--base-tokenizer", type=Path, required=True)
    parser.add_argument("--canonical-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_text(encoding="utf-8-sig"))
    result = repair(recipe, args.base_tokenizer, args.canonical_dir, args.output, args.download)
    receipt = args.output.with_name(args.output.name + ".rebuild-result.json")
    receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))

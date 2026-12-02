"""Rebuild this native WinML model from its pinned public OpenVINO checkpoint."""

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED, ZipInfo


ROOT = Path(__file__).resolve().parent
VERSION = "0.0.5"
ROLES = ("embedding", "decoder", "vision")
METADATA = (
    "config.json", "generation_config.json", "preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
)
ARCHIVES = {
    "text.onnx.data.zip": ("decoder.xml", "decoder.bin", "embedding.xml", "embedding.bin"),
    "vision.onnx.data.zip": ("vision.xml", "vision.bin"),
}
PINS = {
    "openvino": "2026.4.1", "numpy": "2.5.4",
    "onnx": "1.23.2", "huggingface-hub": "2.2.0",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_environment() -> dict:
    versions = {name: importlib.metadata.version(name) for name in PINS}
    if versions != PINS:
        raise RuntimeError(f"Install requirements.txt exactly. Expected {PINS}, found {versions}")
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use CPython 3.12 for the validated build environment")
    return {"python": platform.python_version(), "packages": versions}


def verify_source(source: Path, manifest: dict) -> None:
    """Verify LFS SHA-256 or Git blob SHA-1 against the pinned public tree."""
    for entry in manifest["files"]:
        path = source / entry["path"]
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"Source size mismatch: {path}")
        if "sha256" in entry:
            actual = sha256(path)
            expected = entry["sha256"]
        else:
            digest = hashlib.sha1(usedforsecurity=False)
            digest.update(f"blob {entry['size']}\0".encode("ascii"))
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            actual, expected = digest.hexdigest(), entry["git_blob_sha1"]
        if actual != expected:
            raise ValueError(f"Pinned public source checksum mismatch: {path}")
        print("VERIFIED", entry["path"], flush=True)


def download_source(source: Path, manifest: dict) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=manifest["model_id"], revision=manifest["revision"],
        local_dir=str(source), allow_patterns=[f["path"] for f in manifest["files"]],
        max_workers=4,
    )


def download_license(output: Path, manifest: dict) -> None:
    with urlopen(manifest["license"]["url"], timeout=120) as response:
        contents = response.read()
    if hashlib.sha256(contents).hexdigest() != manifest["license"]["sha256"]:
        raise ValueError("Upstream license checksum mismatch")
    (output / "LICENSE.txt").write_bytes(contents)


def build_metadata(source: Path, output: Path, templates: Path) -> None:
    """Derive all tokenizer data from the public checkpoint, not another package."""
    for name in METADATA:
        shutil.copy2(source / name, output / name)
    config = read_json(source / "config.json")
    text = config["text_config"]
    native = read_json(templates / "genai_config.json")
    native["model"]["type"] = config["model_type"]
    native["model"]["eos_token_id"] = read_json(source / "generation_config.json")["eos_token_id"]
    decoder = native["model"]["decoder"]
    for key in ("hidden_size", "num_attention_heads", "num_key_value_heads", "num_hidden_layers"):
        decoder[key] = text[key]
    decoder["head_size"] = text["head_dim"]
    write_json(output / "genai_config.json", native)
    shutil.copy2(templates / "processor_config.json", output / "processor_config.json")
    tokenizer = read_json(source / "tokenizer_config.json")
    tokenizer["tokenizer_class"] = "PreTrainedTokenizerFast"
    tokenizer.pop("backend", None)
    full = read_json(source / "tokenizer.json")
    tokenizer["added_tokens_decoder"] = {
        str(item["id"]): {key: value for key, value in item.items() if key != "id"}
        for item in full["added_tokens"]
    }
    write_json(output / "tokenizer_config.json", tokenizer)
    raw = full["model"]
    (output / "vocab.json").write_text(
        json.dumps(raw["vocab"], ensure_ascii=False), encoding="utf-8"
    )
    (output / "merges.txt").write_text(
        "#version: 0.2\n"
        + "\n".join(" ".join(item) if isinstance(item, list) else item for item in raw["merges"])
        + "\n", encoding="utf-8",
    )


def archive(path: Path, source: Path, names: tuple, compression: int) -> None:
    """Fixed member order/timestamps make repeat recipe ZIP builds deterministic."""
    with ZipFile(path, "w", compression=compression, allowZip64=True) as bundle:
        for name in names:
            info = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = compression
            info.create_system = 0
            with (source / name).open("rb") as src:
                with bundle.open(info, "w", force_zip64=True) as dst:
                    shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)


def build_configs(output: Path, templates: Path) -> None:
    for template in sorted(templates.glob("Intel_WindowsML-OpenVINO_GPU*.json")):
        config = read_json(template)
        write_json(output / template.name, config)
        nested = deepcopy(config)
        nested["SystemConfig"]["BaseDir"] = "file://."
        write_json(output / "model" / template.name, nested)
    shutil.copy2(templates / "agentic_cases.json", output / "agentic_cases.json")


def verify_artifact(artifact: Path) -> dict:
    """Validate layout, CRCs, native role interfaces, and GPU-only metadata."""
    import onnx

    model = artifact / "model"
    config_names = {
        f"Intel_WindowsML-OpenVINO_GPU{suffix}.json"
        for suffix in ("", "_agentic", "_SWE", "_LegacyDA", "_DeepResearch",
                       "_DataAnalyst", "_SecurityCamera")
    }
    expected_root = config_names | {
        "model", "recipe", "README.md", "source_info.json", "VALIDATION.json", "agentic_cases.json",
    }
    actual_root = {path.name for path in artifact.iterdir()}
    if actual_root != expected_root:
        raise ValueError(f"Unexpected artifact root entries: {actual_root ^ expected_root}")
    expected = config_names | {f"{role}.onnx" for role in ROLES} | set(ARCHIVES) | {"tokenizer.zip"}
    actual = {path.name for path in model.iterdir()}
    if actual != expected:
        raise ValueError(f"Unexpected model layout. Missing={expected - actual}; extra={actual - expected}")
    for folder in (artifact, model):
        if {p.name for p in folder.glob("Intel_*.json")} != config_names:
            raise ValueError(f"Incorrect config names in {folder}")
        for name in config_names:
            config = read_json(folder / name)
            if len(config["Scenarios"]) != 1:
                raise ValueError(f"Expected one scenario: {name}")
            scenario = config["Scenarios"][0]
            if len(scenario["Models"]) != 1:
                raise ValueError(f"Expected one logical model: {name}")
            expected_paths = {
                "FilePath": "file://decoder.onnx",
                "DataFilePath": "file://text.onnx.data.zip",
                "TokenizerPath": "file://tokenizer.zip",
                "VisionFilePath": "file://vision.onnx",
                "VisionDataFilePath": "file://vision.onnx.data.zip",
                "EmbeddingFilePath": "file://embedding.onnx",
            }
            if any(scenario["Models"][0].get(k) != v for k, v in expected_paths.items()):
                raise ValueError(f"Invalid connected model paths: {name}")
            providers = scenario["ExecutionProviders"]
            if providers != [{
                "Name": "WindowsML",
                "Config": {"device_type": "GPU", "device_ep": "OpenVINO", "device_vendor": "Intel"},
            }]:
                raise ValueError(f"Not an explicit native WinML Intel GPU config: {name}")
            base = "file://model" if folder == artifact else "file://."
            if config["SystemConfig"]["BaseDir"] != base:
                raise ValueError(f"Invalid model-relative path: {folder / name}")
    for name, members in ARCHIVES.items():
        with ZipFile(model / name) as bundle:
            if sorted(bundle.namelist()) != sorted(members) or bundle.testzip() is not None:
                raise ValueError(f"Invalid IR archive: {name}")
    with ZipFile(model / "tokenizer.zip") as bundle:
        names = set(METADATA) | {
            "genai_config.json", "processor_config.json", "vocab.json", "merges.txt", "LICENSE.txt",
        }
        if set(bundle.namelist()) != names or len(bundle.namelist()) != len(names):
            raise ValueError("Incorrect canonical tokenizer archive contents")
        if bundle.testzip() is not None:
            raise ValueError("Tokenizer archive CRC mismatch")
        native = json.loads(bundle.read("genai_config.json"))
        if native["search"].get("chunk_size") != 1024:
            raise ValueError("This release requires 1024-token text-only prefill chunks")
        source_eos = json.loads(bundle.read("generation_config.json"))["eos_token_id"]
        if native["model"]["eos_token_id"] != source_eos:
            raise ValueError("Native termination rules differ from the source generation configuration")
        for role in ROLES:
            options = native["model"][role]["session_options"]
            provider_name = "OpenVINO" if role == "decoder" else "OpenVINOExecutionProvider"
            expected_provider = [{provider_name: {
                "device_type": "GPU", "enable_causallm": "True" if role == "decoder" else "False",
            }}]
            if options["provider_options"] != expected_provider:
                raise ValueError(f"Invalid OpenVINO role config: {role}")
            if options["session.disable_cpu_ep_fallback"] != "1":
                raise ValueError(f"CPU fallback enabled on {role}")
    for role in ROLES:
        wrapped = onnx.load(model / f"{role}.onnx")
        onnx.checker.check_model(wrapped)
        if len(wrapped.graph.node) != 1:
            raise ValueError(f"Expected one EPContext node: {role}")
        node = wrapped.graph.node[0]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if (node.op_type, node.domain) != ("EPContext", "com.microsoft"):
            raise ValueError(f"Not an EPContext wrapper: {role}")
        if attrs.get("ep_cache_context") != f"{role}.xml".encode():
            raise ValueError(f"Invalid IR reference: {role}")
    return {
        "model_entries": len(expected), "logical_models": 1,
        "model_file_sha256": {p.name: sha256(p) for p in sorted(model.iterdir())},
    }


def compare_release(artifact: Path) -> dict:
    """Compare uncompressed members, excluding ZIP container timestamps."""
    expected = read_json(ROOT / "RELEASE_MANIFEST.json")
    actual = {}
    for name in expected:
        if "::" in name:
            filename, member = name.split("::", 1)
            with ZipFile(artifact / "model" / filename) as bundle:
                with bundle.open(member) as stream:
                    actual[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            actual[name] = sha256(artifact / "model" / name)
    differences = [name for name in expected if actual[name] != expected[name]]
    if differences:
        raise ValueError(f"Rebuilt payload differs from released payload: {differences}")
    return {"all_released_payload_members_match": True, "member_count": len(actual)}


def build(args, manifest: dict) -> None:
    environment = check_environment()
    source, work, output = (p.resolve() for p in (args.source, args.work, args.output))
    protected = (source, work, output, ROOT)
    for i, first in enumerate(protected):
        for second in protected[i + 1:]:
            if first == second or first in second.parents or second in first.parents:
                raise ValueError("Source, work, output, and recipe must be separate non-nested directories")
    for path in (work, output):
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f"Refusing to overwrite nonempty directory: {path}")
    if not args.offline:
        download_source(source, manifest)
    verify_source(source, manifest)
    work.mkdir(parents=True, exist_ok=True)
    (output / "model").mkdir(parents=True, exist_ok=True)
    for role in ROLES:
        subprocess.run([
            sys.executable, str(ROOT / "graph_builder.py"),
            "--source", str(source), "--output", str(work), "--role", role,
        ], check=True)
    build_metadata(source, work, ROOT / "templates")
    if args.offline:
        license_file = ROOT / "MODEL_LICENSE.txt"
        if sha256(license_file) != manifest["license"]["sha256"]:
            raise ValueError("Bundled upstream license checksum mismatch")
        shutil.copy2(license_file, work / "LICENSE.txt")
    else:
        download_license(work, manifest)
    for name, members in ARCHIVES.items():
        archive(output / "model" / name, work, members, ZIP_STORED)
    archive(
        output / "model" / "tokenizer.zip", work,
        ("genai_config.json", "config.json", "generation_config.json",
         "processor_config.json", "preprocessor_config.json", "tokenizer.json",
         "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt", "LICENSE.txt"),
        ZIP_DEFLATED,
    )
    for role in ROLES:
        shutil.copy2(work / f"{role}.onnx", output / "model" / f"{role}.onnx")
    build_configs(output, ROOT / "templates")
    shutil.copytree(ROOT, output / "recipe", ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", ".venv", "REPRODUCTION.json", "BUILD_REPORT.json"
    ))
    readme = ROOT / "README.md"
    if not readme.is_file():
        readme = ROOT.parent / "README.md"
    shutil.copy2(readme, output / "recipe" / "README.md")
    write_json(output / "source_info.json", {
        "source": manifest["model_id"], "source_revision": manifest["revision"],
        "recipe_version": VERSION,
        "prefill_chunk_size": 1024, "entry_point": "decoder.onnx",
        "canonical_metadata": "tokenizer.zip", "native_mlperf_adapter": True,
        "recipe": "recipe/README.md", "genai_version": "0.17.0",
        "requires_client_patch": False,
        "runtime_qualification": "Not run by this build; validate on target hardware.",
    })
    write_json(output / "VALIDATION.json", {
        "State": "rebuilt_not_runtime_qualified", "AccuracyScoreClaimed": False,
        "ClientFixRequiredForAgenticVLM": False,
    })
    (output / "README.md").write_text(
        f"# {manifest['model_id']} - Windows ML OpenVINO GPU\n\n"
        "One connected native WindowsML OpenVINO GPU VLM. See `recipe/README.md` "
        "for public source pins and model-creation instructions. "
        "Default text-only prefill chunk size: 1024. "
        "This local rebuild is not automatically runtime-qualified.\n",
        encoding="utf-8",
    )
    report = {
        "state": "build_and_structural_validation_passed",
        "source": manifest["model_id"], "revision": manifest["revision"],
        "environment": environment,
        "roles": [read_json(work / f"{role}.build.json") for role in ROLES],
        "artifact": verify_artifact(output),
        "runtime_qualification_performed": False,
    }
    write_json(output / "recipe" / "BUILD_REPORT.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="Download and verify the pinned public checkpoint")
    fetch.add_argument("--source", type=Path, required=True)
    check = commands.add_parser("verify-source", help="Verify an existing/offline checkpoint")
    check.add_argument("--source", type=Path, required=True)
    rebuild = commands.add_parser("build", help="Download/verify, adapt, package, and validate")
    rebuild.add_argument("--source", type=Path, required=True)
    rebuild.add_argument("--work", type=Path, required=True)
    rebuild.add_argument("--output", type=Path, required=True)
    rebuild.add_argument("--offline", action="store_true", help="Use verified local source and bundled license")
    verify = commands.add_parser("verify", help="Validate an already-built native artifact")
    verify.add_argument("--artifact", type=Path, required=True)
    compare = commands.add_parser("compare-release", help="Compare rebuilt payload members to this release")
    compare.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    manifest = read_json(ROOT / "source.json")
    if args.command == "download":
        download_source(args.source, manifest)
        verify_source(args.source, manifest)
    elif args.command == "verify-source":
        verify_source(args.source, manifest)
    elif args.command == "build":
        build(args, manifest)
    elif args.command == "compare-release":
        print(json.dumps(compare_release(args.artifact), indent=2))
    else:
        print(json.dumps(verify_artifact(args.artifact), indent=2))


if __name__ == "__main__":
    main()

"""Reproduce the Phi4-mini OpenVINO NPU wrapper and packaging, not quantization."""

import argparse
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import shutil
from typing import BinaryIO, Iterator
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent


def digest(stream: BinaryIO) -> str:
    """Hash a file or ZIP member using bounded memory."""
    result = hashlib.sha256()
    while block := stream.read(8 * 1024 * 1024):
        result.update(block)
    return result.hexdigest()


def check_bytes(contents: bytes, expected: dict) -> None:
    """Reject an input or generated payload that differs from this submission."""
    if len(contents) != expected["bytes"] or hashlib.sha256(contents).hexdigest() != expected["sha256"]:
        raise ValueError(f"Payload identity mismatch: {expected.get('path', expected.get('filename'))}")


def genai_config(tokenizer: bytes) -> bytes:
    """Derive model dimensions and source generation IDs, preserving CRLF bytes."""
    with ZipFile(io.BytesIO(tokenizer)) as bundle:
        config = json.loads(bundle.read("config.json"))
        generation = json.loads(bundle.read("generation_config.json"))
    native = {
        "model": {
            "bos_token_id": generation["bos_token_id"],
            "context_length": config["max_position_embeddings"],
            "decoder": {
                "filename": "openvino_model.onnx",
                "head_size": config["hidden_size"] // config["num_attention_heads"],
                "hidden_size": config["hidden_size"],
                "inputs": {
                    "input_ids": "input_ids", "attention_mask": "attention_mask", "position_ids": "position_ids",
                },
                "outputs": {"logits": "logits"},
                "num_attention_heads": config["num_attention_heads"],
                "num_hidden_layers": config["num_hidden_layers"],
                "num_key_value_heads": config["num_key_value_heads"],
                "session_options": {
                    "log_id": "onnxruntime-genai", "graph_optimization_level": "ORT_DISABLE_ALL",
                    "provider_options": [{"OpenVINO": {"device_type": "NPU", "enable_causallm": "True"}}],
                },
            },
            "eos_token_id": generation["eos_token_id"],
            "pad_token_id": generation["pad_token_id"],
            "type": config["model_type"],
            "vocab_size": config["vocab_size"],
        },
        "search": {
            "do_sample": False, "early_stopping": True,
            "max_length": config["max_position_embeddings"], "min_length": 0,
            "num_beams": 1, "num_return_sequences": 1, "past_present_share_buffer": False,
            "repetition_penalty": 1.0, "temperature": 1.0, "top_k": 1, "top_p": 1.0,
        },
    }
    return (json.dumps(native, indent=2) + "\n").replace("\n", "\r\n").encode("utf-8")


def wrapper(vocab_size: int) -> bytes:
    """Generate the original single-node, non-embedded OpenVINO IR reference."""
    import onnx
    from onnx import TensorProto, helper

    node = helper.make_node(
        "EPContext", ["input_ids", "attention_mask", "position_ids", "beam_idx"], ["logits"],
        name="ContextNode", domain="com.microsoft", DeviceClass="NPU", embed_mode=0,
        ep_cache_context="openvino_model.xml", ep_sdk_version="2026.3",
        main_context=1, max_size=0, source="OpenVINOExecutionProvider",
    )
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.INT64, [-1, -1])
        for name in ("input_ids", "attention_mask", "position_ids")
    ]
    inputs.append(helper.make_tensor_value_info("beam_idx", TensorProto.INT32, [-1]))
    graph = helper.make_graph(
        [node], "EP_Context_Model", inputs,
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [-1, -1, vocab_size])],
    )
    model = helper.make_model(
        graph, ir_version=10,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
    )
    onnx.checker.check_model(model)
    return model.SerializeToString()


@contextmanager
def weights_stream(path: Path, expected: dict) -> Iterator[BinaryIO]:
    """Open the separately supplied BIN, or its sole matching ZIP member."""
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as bundle:
            matches = [
                member for member in bundle.infolist()
                if not member.is_dir() and Path(member.filename).name == expected["path"]
            ]
            if len(matches) != 1:
                raise ValueError("The weights ZIP must contain exactly one openvino_model.bin")
            if matches[0].file_size != expected["bytes"]:
                raise ValueError("Unexpected decoder BIN size")
            with bundle.open(matches[0]) as stream:
                yield stream
    else:
        if path.stat().st_size != expected["bytes"]:
            raise ValueError("Unexpected decoder BIN size")
        with path.open("rb") as stream:
            yield stream


def verify(model: Path, spec: dict) -> dict:
    """Require identical runtime content; report ZIP container equality separately."""
    if {path.name for path in model.iterdir()} != {item["path"] for item in spec["payloads"]}:
        raise ValueError("Expected exactly the five submitted model files")
    for item in spec["payloads"]:
        if item["path"] != "openvino_model.zip":
            check_bytes((model / item["path"]).read_bytes(), item)
    archive = model / "openvino_model.zip"
    with ZipFile(archive) as bundle:
        if bundle.namelist() != [item["path"] for item in spec["archive_members"]]:
            raise ValueError("Model ZIP member layout differs")
        for item in spec["archive_members"]:
            if bundle.getinfo(item["path"]).file_size != item["bytes"]:
                raise ValueError(f"Model member size differs: {item['path']}")
            with bundle.open(item["path"]) as stream:
                if digest(stream) != item["sha256"]:
                    raise ValueError(f"Model member hash differs: {item['path']}")
    expected = next(item for item in spec["payloads"] if item["path"] == archive.name)
    with archive.open("rb") as stream:
        container_match = archive.stat().st_size == expected["bytes"] and digest(stream) == expected["sha256"]
    return {
        "runtime_payload_content_identical": True,
        "model_zip_container_byte_identical": container_match,
        "original_weights_independently_recovered_from_supplied_source_zip": False,
        "runtime_inference_performed": False,
    }


def rebuild(source: Path, weights: Path, output: Path, spec: dict) -> dict:
    """Assemble a fresh model directory without changing the existing submission."""
    source, weights, output = source.resolve(), weights.resolve(), output.resolve()
    protected = HERE.parent
    if output == protected or protected in output.parents or output in protected.parents:
        raise ValueError("Output must be outside the submission tree")
    if output.exists():
        raise FileExistsError("Use a new output directory; existing directories are never overwritten")
    for path in (source, weights):
        if output == path or output in path.parents:
            raise ValueError("Output must not contain an input")
    with source.open("rb") as stream:
        if source.stat().st_size != spec["source_archive"]["bytes"] or digest(stream) != spec["source_archive"]["sha256"]:
            raise ValueError("Source ZIP differs from the supplied archive")
    members = {item["path"]: item for item in spec["archive_members"]}
    payloads = {item["path"]: item for item in spec["payloads"]}
    with ZipFile(source) as bundle:
        prefix = spec["source_archive"]["prefix"] + "/"
        xml = bundle.read(prefix + "openvino_model.xml")
        tokenizer = bundle.read(prefix + "IHV-OV-tokenizers.zip")
    check_bytes(xml, members["openvino_model.xml"])
    check_bytes(tokenizer, payloads["IHV-OV-tokenizers.zip"])
    native = genai_config(tokenizer)
    adapter = wrapper(json.loads(native)["model"]["vocab_size"])
    check_bytes(native, members["genai_config.json"])
    check_bytes(adapter, payloads["openvino_model.onnx"])
    for name in ("phi4_openvino_npu.json", "phi4_openvino_npu_agentic.json"):
        check_bytes((HERE / "package-configs" / name).read_bytes(), payloads[name])
    with weights_stream(weights, spec["weights"]) as incoming:
        output.mkdir(parents=True)
        model = output / "model"
        model.mkdir()
        with ZipFile(model / "openvino_model.zip", "w", ZIP_DEFLATED, compresslevel=6) as bundle:
            info = ZipInfo("openvino_model.bin", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            checksum = hashlib.sha256()
            with bundle.open(info, "w", force_zip64=True) as outgoing:
                while block := incoming.read(8 * 1024 * 1024):
                    checksum.update(block)
                    outgoing.write(block)
            if checksum.hexdigest() != spec["weights"]["sha256"]:
                raise ValueError("Decoder BIN checksum differs; partial output retained for inspection")
            for name, contents in (("openvino_model.xml", xml), ("genai_config.json", native)):
                info = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = ZIP_DEFLATED
                bundle.writestr(info, contents)
        (model / "IHV-OV-tokenizers.zip").write_bytes(tokenizer)
        (model / "openvino_model.onnx").write_bytes(adapter)
        for name in ("phi4_openvino_npu.json", "phi4_openvino_npu_agentic.json"):
            shutil.copyfile(HERE / "package-configs" / name, model / name)
    report = verify(model, spec)
    (output / "verified-submission.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verify-model", type=Path)
    action.add_argument("--output", type=Path, help="Fresh rebuild directory outside this submission.")
    parser.add_argument("--source-zip", type=Path)
    parser.add_argument("--weights", type=Path, help="Separate original BIN, or a ZIP containing it.")
    args = parser.parse_args()
    specification = json.loads((HERE / "submission.json").read_text(encoding="utf-8"))
    if args.verify_model:
        result = verify(args.verify_model, specification)
    else:
        if args.source_zip is None or args.weights is None:
            parser.error("--output requires both --source-zip and --weights; the source ZIP contains no BIN")
        result = rebuild(args.source_zip, args.weights, args.output, specification)
    print(json.dumps(result, indent=2))

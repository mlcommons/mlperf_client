"""Export and AWQ-quantize Qwen3-8B for Windows ML/OGA."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import site
import subprocess
import sys
import zipfile

import numpy as np
import onnx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import archive_files, clean_graph, read, source


def token_chunks(text, tokenizer):
    tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(tokens) < 32 * 512:
        raise ValueError("Calibration text contains fewer than 32 complete token sequences.")
    return [tokens[first * 512:(first + 1) * 512] for first in range(32)]


def feed(graph_inputs, chunk):
    types = {1: np.float32, 6: np.int32, 7: np.int64, 10: np.float16}
    values = {}
    length = len(chunk)
    for value in graph_inputs:
        name = value.name
        dtype = types[value.type.tensor_type.elem_type]
        if name == "input_ids":
            values[name] = np.asarray([chunk], dtype=dtype)
        elif name == "attention_mask":
            values[name] = np.ones((1, length), dtype=dtype)
        elif name == "position_ids":
            values[name] = np.arange(length, dtype=dtype)[None, :]
        elif name.startswith("past_key_values."):
            defaults = {0: 1, 2: 0, 3: 128}
            shape = [dim.dim_value if dim.HasField("dim_value") else defaults.get(index, 0)
                     for index, dim in enumerate(value.type.tensor_type.shape.dim)]
            values[name] = np.zeros(shape, dtype=dtype)
        else:
            raise ValueError(f"Unknown calibration graph input: {name}")
    return values


def quantize(export, snapshot, calibration, output):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    with ExitStack() as directories:
        if sys.platform == "win32":
            for root in site.getsitepackages():
                for path in Path(root).glob("nvidia/*/bin"):
                    directories.enter_context(os.add_dll_directory(str(path)))
        from modelopt.onnx.quantization.int4 import quantize as quantize_int4
        import cupy

        # Avoid retaining every calibration transfer buffer in the pinned-host pool.
        cupy.cuda.set_pinned_memory_allocator(None)

        rows = load_dataset("parquet", data_files=str(calibration), split="train")
        text = "\n\n".join(value for value in rows["text"] if value.strip())
        tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
        graph = onnx.load(export, load_external_data=False)
        inputs = [feed(graph.graph.input, chunk) for chunk in token_chunks(text, tokenizer)]
        del graph
        quantized = quantize_int4(
            str(export), calibration_method="awq_lite", calibration_data_reader=inputs,
            calibration_eps=["cuda:0"], use_zero_point=False, block_size=128, nodes_to_exclude=[],
        )
        onnx.save_model(
            quantized, str(output), save_as_external_data=True, all_tensors_to_one_file=True,
            location="model.onnx.data", size_threshold=1024,
        )


def runtime_files(export, snapshot, tokenizer, model, chunk):
    context = 16384
    if type(chunk) is not int or not 0 < chunk <= context:
        raise ValueError("GenAI chunk size must be a positive integer within the context limit.")
    names = ("merges.txt", "tokenizer.json", "vocab.json")
    for name in names:
        (model / name).write_bytes((tokenizer / name).read_bytes())
    (model / "chat_template.jinja").write_bytes((export / "chat_template.jinja").read_bytes())
    tokenizer_config = read(snapshot / "tokenizer_config.json")
    tokenizer_config["tokenizer_class"] = "PreTrainedTokenizerFast"
    config = read(export / "genai_config.json")
    config["model"]["context_length"] = context
    config["search"]["max_length"] = context
    config["search"]["chunk_size"] = chunk
    for name, value in (("tokenizer_config.json", tokenizer_config), ("genai_config.json", config)):
        (model / name).write_bytes((json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return [*names, "chat_template.jinja", "tokenizer_config.json", "genai_config.json"]


def build(args):
    inputs = read(HERE / "sources.json")
    snapshot = source(inputs["raw"], args.source_dir, args.cache_dir)
    calibration_dir = source(inputs["calibration"], None, args.cache_dir)
    calibration = calibration_dir / next(iter(inputs["calibration"]["files"]))
    model = args.output / "model"
    model.mkdir(parents=True, exist_ok=False)
    export = args.output / "export"
    environment = dict(os.environ, HF_HUB_OFFLINE="1")
    subprocess.run([
        str(args.export_python), "-m", "onnxruntime_genai.models.builder",
        "-m", inputs["raw"]["repo"], "-i", str(snapshot),
        "-e", "NvTensorRtRtx", "-p", "fp16", "-o", str(export),
        "-c", str(args.cache_dir or args.output / "cache"),
    ], env=environment, check=True)
    target = model / "model.onnx"
    quantize(export / "model.onnx", snapshot, calibration, target)
    graph = onnx.load(target, load_external_data=False)
    clean_graph(graph)
    onnx.save(graph, target)
    tokenizer = source(inputs["tokenizer"], args.tokenizer_dir, args.cache_dir)
    chunk = read(HERE / "source_info.json")["genai_chunk_size"]
    metadata = runtime_files(export, snapshot, tokenizer, model, chunk)
    archive_files(model / "model.onnx.data.zip", {"model.onnx.data": model / "model.onnx.data"},
                  zipfile.ZIP_STORED)
    archive_files(model / "tokenizer.zip", {name: model / name for name in metadata})
    print(f"Created {model}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New build directory.")
    parser.add_argument("--export-python", required=True, type=Path, help="Python from the GenAI export environment.")
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face cache directory.")
    parser.add_argument("--source-dir", type=Path, help="Existing pinned raw checkpoint; otherwise downloaded.")
    parser.add_argument("--tokenizer-dir", type=Path, help="Existing pinned public tokenizer directory.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output directory already exists; use a new directory.")
    build(args)

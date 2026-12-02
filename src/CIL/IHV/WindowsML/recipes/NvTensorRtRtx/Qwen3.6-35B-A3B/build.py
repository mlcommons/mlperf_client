"""Export Qwen3.6 and construct its connected multimodal Windows ML model."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import onnx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import archive_files, clean_graph, read, source
import customize
import runtime
import vision


def convert(export, vision_directory, config, output, chunk):
    directory = output / "model"
    directory.mkdir(parents=True, exist_ok=False)
    original = onnx.load(export / "model.onnx", load_external_data=False)
    graphs = {"embedding.onnx": customize.embedding(original, config)}
    graphs["model.onnx"] = customize.decoder(original)
    graphs["vision.onnx"] = vision.build(vision_directory / "vision.onnx")
    plan = read(HERE / "model.json")
    paths = {}
    for name, origin in (("model.onnx.data", export / "model.onnx.data"),
                         ("vision.onnx.data", vision_directory / "vision.onnx.data")):
        if origin.stat().st_size != plan["weights"][name]["bytes"]:
            raise ValueError(f"Unexpected generated parameter size: {name}")
        paths[name] = directory / name
        shutil.copyfile(origin, paths[name])
    for name, graph in graphs.items():
        clean_graph(graph)
        onnx.save(graph, directory / name)
    metadata = runtime.write(export, vision_directory, config, graphs["model.onnx"], directory, chunk)
    for name, path in paths.items():
        archive_files(directory / (name + ".zip"), {name: path}, zipfile.ZIP_STORED)
    archive_files(directory / "tokenizer.zip", {name: directory / name for name in metadata})
    print(f"Created {directory}", flush=True)


def build(args):
    inputs = read(HERE / "sources.json")
    snapshot = source(inputs["raw"], args.source_dir, args.cache_dir)
    vision_directory = source(inputs["vision"], args.vision_dir, args.cache_dir)
    export = args.output / "export"
    subprocess.run([
        str(args.export_python), "-m", "onnxruntime_genai.models.builder",
        "-m", inputs["raw"]["repo"], "-i", str(snapshot),
        "-e", "NvTensorRtRtx", "-p", "int4", "-o", str(export),
        "--extra_options", "int4_block_size=32", "int4_is_symmetric=true",
        "int4_algo_config=default", "exclude_embeds=false",
    ], check=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
    chunk = read(HERE / "source_info.json")["genai_chunk_size"]
    convert(export, vision_directory, read(snapshot / "config.json"), args.output, chunk)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New build directory.")
    parser.add_argument("--export-python", required=True, type=Path, help="Python from the GenAI export environment.")
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face cache directory.")
    parser.add_argument("--source-dir", type=Path, help="Existing pinned raw snapshot, including tokenizer files.")
    parser.add_argument("--vision-dir", type=Path, help="Existing complete pinned public Hugging Face vision input.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output directory already exists; use a new directory.")
    build(args)

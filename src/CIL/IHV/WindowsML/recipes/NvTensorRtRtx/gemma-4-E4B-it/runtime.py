"""Create the flat Windows ML/ORT GenAI package from public tokenizer metadata."""

import json
import shutil
import zipfile

import onnx

from common import archive_files, read, source


def session(profile=None):
    options = {"enable_cuda_graph": "0"}
    if profile:
        options.update(profile)
    return {
        "log_id": "onnxruntime-genai",
        "provider_options": [{"NvTensorRtRtx": options}],
        "session.disable_cpu_ep_fallback": "1",
    }


def configuration(config, tokenizer):
    text = config["text_config"]
    hidden = text["hidden_size"]
    packed = text["num_hidden_layers"] * text["hidden_size_per_layer_input"]
    cache_layers = text["num_hidden_layers"] - text["num_kv_shared_layers"]
    context = 16384
    profile = {}
    for kind, sequence, previous in (("max", context, context), ("min", 1, 0), ("opt", 1, 1024)):
        shapes = [f"attention_mask:1x{sequence + previous}"]
        for index in range(cache_layers):
            dimension = (text["global_head_dim"] if text["layer_types"][index] == "full_attention"
                         else text["head_dim"])
            shapes.extend(f"past_key_values.{index}.{value}:1x{text['num_key_value_heads']}x{previous}x{dimension}"
                          for value in ("key", "value"))
        shapes.extend((f"inputs_embeds:1x{sequence}x{hidden}", f"per_layer_inputs:1x{sequence}x{packed}"))
        profile[f"nv_profile_{kind}_shapes"] = ",".join(shapes)
    token_ids = {token["content"]: token["id"] for token in tokenizer["added_tokens"]}
    eos = list(config["eos_token_id"])
    tool_response = token_ids["<|tool_response>"]
    if tool_response not in eos:
        eos.append(tool_response)
    return {
        "model": {
            "audio_token_id": config["audio_token_id"],
            "boa_token_id": config["boa_token_id"],
            "bos_token_id": text["bos_token_id"],
            "context_length": context,
            "decoder": {
                "filename": "decoder.onnx",
                "head_size": text["head_dim"],
                "hidden_size": hidden,
                "inputs": {
                    "attention_mask": "attention_mask",
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                    "inputs_embeds": "inputs_embeds",
                    "per_layer_inputs": "per_layer_inputs",
                },
                "num_attention_heads": text["num_attention_heads"],
                "num_hidden_layers": cache_layers,
                "num_key_value_heads": text["num_key_value_heads"],
                "outputs": {
                    "logits": "logits",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
                "session_options": session(profile),
            },
            "eos_token_id": eos,
            "image_token_id": config["image_token_id"],
            "pad_token_id": text["pad_token_id"],
            "type": "gemma4",
            "video_token_id": config["video_token_id"],
            "vocab_size": text["vocab_size"],
            "embedding": {
                "filename": "embedding.onnx",
                "inputs": {"input_ids": "input_ids", "image_features": "image_features"},
                "outputs": {"inputs_embeds": "inputs_embeds", "per_layer_inputs": "per_layer_inputs"},
                "session_options": session(),
            },
            "vision": {
                "filename": "vision.onnx",
                "config_filename": "image_processor.json",
                "inputs": {"pixel_values": "pixel_values", "pixel_position_ids": "pixel_position_ids"},
                "outputs": {"image_features": "image_features"},
                "session_options": session(),
            },
            "speech": {"filename": "", "config_filename": ""},
        },
        "search": {
            "do_sample": True, "early_stopping": True, "max_length": context, "min_length": 0,
            "num_beams": 1, "num_return_sequences": 1, "past_present_share_buffer": False,
            "repetition_penalty": 1.0, "temperature": 1.0, "top_k": 1, "top_p": 1.0,
            "chunk_size": 2048,
        },
    }


def write_json(path, value, crlf=False, trailing=True):
    text = json.dumps(value, indent=2, ensure_ascii=False) + ("\n" if trailing else "")
    if crlf:
        text = text.replace("\n", "\r\n")
    path.write_bytes(text.encode("utf-8"))


def finish(recipe, output, graphs, paths, tokenizer_directory, cache, raw_config):
    model = output / "model"
    tokenizer_directory = source(read(recipe / "sources.json")["tokenizer"], tokenizer_directory, cache)
    for name, graph in graphs.items():
        onnx.save(graph, model / name)
    for name in ("tokenizer.json", "chat_template.jinja"):
        shutil.copyfile(tokenizer_directory / name, model / name)
    tokenizer_config = read(tokenizer_directory / "tokenizer_config.json")
    tokenizer_config["chat_template"] = (tokenizer_directory / "chat_template.jinja").read_text(encoding="utf-8")
    write_json(model / "tokenizer_config.json", tokenizer_config, crlf=True, trailing=False)
    processor = read(tokenizer_directory / "processor_config.json")
    processor["image_seq_length"] = 256
    processor["image_processor"].update(image_seq_length=256, max_soft_tokens=256)
    write_json(model / "processor_config.json", processor, crlf=True)
    vision = raw_config["vision_config"]
    image_processor = {"processor": {
        "name": "gemma_4_image_processing",
        "transforms": [
            {"operation": {"name": "decode_image", "type": "DecodeImage", "attrs": {"color_space": "RGB"}}},
            {"operation": {
                "name": "gemma4_image_transform", "type": "Gemma4ImageTransform",
                "attrs": {"patch_size": vision["patch_size"], "max_soft_tokens": 256,
                          "pooling_kernel_size": vision["pooling_kernel_size"]},
            }},
        ],
    }}
    write_json(model / "image_processor.json", image_processor, crlf=True)
    write_json(model / "genai_config.json", configuration(raw_config, read(model / "tokenizer.json")))
    for name, path in paths.items():
        archive_files(model / (name + ".zip"), {name: path}, zipfile.ZIP_STORED)
    archive_files(model / "tokenizer.zip", {name: model / name for name in read(recipe / "model.json")["metadata"]})
    print(f"Created {model}", flush=True)

"""Create Windows ML/OGA configuration from the public model and tokenizer."""

import json

from common import decoder_profiles as profiles


def configuration(config, tokenizer, decoder, chunk, context=16384):
    if type(chunk) is not int or not 0 < chunk <= context:
        raise ValueError("GenAI chunk size must be a positive integer within the context limit.")
    text = config["text_config"]
    tokens = {item["content"]: item["id"] for item in tokenizer["added_tokens"]}

    def session():
        return {
            "provider_options": [{"NvTensorRtRtx": {"enable_cuda_graph": "0"}}],
            "session.disable_cpu_ep_fallback": "1",
        }

    data = {
        "model": {
            "bor_token_id": tokens["<think>"],
            "bos_token_id": text["bos_token_id"],
            "bot_token_id": tokens["<tool_call>"],
            "context_length": context,
            "decoder": {
                "filename": "decoder.onnx",
                "head_size": text["head_dim"],
                "hidden_size": text["hidden_size"],
                "inputs": {
                    "attention_mask": "attention_mask", "inputs_embeds": "inputs_embeds",
                    "past_key_names": "past_key_values.%d.key", "past_value_names": "past_key_values.%d.value",
                    "position_ids": "position_ids",
                },
                "num_attention_heads": text["num_attention_heads"],
                "num_hidden_layers": text["num_hidden_layers"],
                "num_key_value_heads": text["num_key_value_heads"],
                "outputs": {
                    "logits": "logits", "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
                "session_options": {
                    "log_id": "onnxruntime-genai",
                    "provider_options": [{"NvTensorRtRtx": profiles(decoder, context)}],
                    "session.disable_cpu_ep_fallback": "1",
                },
            },
            "embedding": {
                "filename": "embedding.onnx",
                "inputs": {"image_features": "image_features", "input_ids": "input_ids"},
                "outputs": {"inputs_embeds": "inputs_embeds"},
                "session_options": session(),
            },
            "eor_token_id": tokens["</think>"],
            "eos_token_id": [tokens["<|im_end|>"], tokens["<|endoftext|>"]],
            "eot_token_id": tokens["</tool_call>"],
            "image_token_id": tokens["<|image_pad|>"],
            "pad_token_id": tokens["<|endoftext|>"],
            "type": "qwen3_5",
            "video_token_id": tokens["<|video_pad|>"],
            "vision": {
                "config_filename": "processor_config.json",
                "filename": "vision.onnx",
                "inputs": {"image_grid_thw": "image_grid_thw", "pixel_values": "pixel_values"},
                "outputs": {"image_features": "image_features"},
                "patch_size": config["vision_config"]["patch_size"],
                "session_options": session(),
                "spatial_merge_size": config["vision_config"]["spatial_merge_size"],
            },
            "vision_start_token_id": tokens["<|vision_start|>"],
            "vocab_size": text["vocab_size"],
        },
        "search": {
            "do_sample": True, "early_stopping": True, "max_length": context, "min_length": 0,
            "num_beams": 1, "num_return_sequences": 1, "past_present_share_buffer": False,
            "repetition_penalty": 1.0, "temperature": 1.0, "top_k": 1, "top_p": 1.0,
        },
    }
    data = json.loads(json.dumps(data, sort_keys=True))
    data["search"]["chunk_size"] = chunk
    return data


def processor(preprocessor, width=1376, height=768):
    patch = preprocessor["patch_size"]
    merge = preprocessor["merge_size"]
    return {
        "processor": {
            "name": "qwen3_vl_image_processor",
            "transforms": [
                {"operation": {"name": "decode_image", "type": "DecodeImage", "attrs": {"color_space": "RGB"}}},
                {"operation": {"name": "convert_to_rgb", "type": "ConvertRGB"}},
                {"operation": {
                    "name": "resize", "type": "Resize",
                    "attrs": {
                        "height": height, "width": width, "smart_resize": 1,
                        "min_pixels": preprocessor["size"]["shortest_edge"],
                        "max_pixels": preprocessor["size"]["longest_edge"],
                        "patch_size": patch, "merge_size": merge, "interpolation": "CUBIC",
                    },
                }},
                {"operation": {"name": "rescale", "type": "Rescale", "attrs": {"rescale_factor": 1.0 / 255}}},
                {"operation": {
                    "name": "normalize", "type": "Normalize",
                    "attrs": {"mean": preprocessor["image_mean"], "std": preprocessor["image_std"], "qwen3_vl": 1},
                }},
                {"operation": {
                    "name": "patch_image", "type": "PatchImage",
                    "attrs": {
                        "patch_size": patch,
                        "temporal_patch_size": preprocessor["temporal_patch_size"], "merge_size": merge,
                    },
                }},
            ],
        },
    }


def write(directory, config, tokenizer_directory, decoder, chunk):
    names = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
             "vocab.json", "merges.txt", "preprocessor_config.json")
    for name in names:
        (directory / name).write_bytes((tokenizer_directory / name).read_bytes())
    tokenizer = json.loads((directory / "tokenizer.json").read_text(encoding="utf-8"))
    preprocessor = json.loads((directory / "preprocessor_config.json").read_text(encoding="utf-8"))
    values = {
        "genai_config.json": configuration(config, tokenizer, decoder, chunk),
        "processor_config.json": processor(preprocessor),
    }
    for name, value in values.items():
        text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
        if name == "processor_config.json":
            text = text.replace("\n", "\r\n")
        (directory / name).write_bytes(text.encode("utf-8"))
    return [*names, *values]

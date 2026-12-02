"""Create multimodal Windows ML/OGA configuration from public exporter files."""

import json

from common import decoder_profiles, read


def write(export, vision, config, decoder, directory, chunk, context=16384):
    if type(chunk) is not int or not 0 < chunk <= context:
        raise ValueError("GenAI chunk size must be a positive integer within the context limit.")
    for name in ("tokenizer.json", "chat_template.jinja"):
        (directory / name).write_bytes((export / name).read_bytes())
    tokenizer = read(export / "tokenizer_config.json")
    tokenizer.pop("backend", None)
    tokenizer["tokenizer_class"] = "PreTrainedTokenizerFast"
    data = read(export / "genai_config.json")
    public = read(vision / "genai_config.json")
    model = data["model"]
    model.pop("mtp", None)
    model["type"] = config["model_type"]
    model["context_length"] = context
    settings = model["decoder"]
    settings.pop("shared_initializers", None)
    settings["inputs"].pop("input_ids")
    settings["inputs"]["inputs_embeds"] = "inputs_embeds"
    settings["outputs"].pop("hidden_states", None)
    settings["session_options"]["provider_options"] = [
        {"NvTensorRtRtx": decoder_profiles(decoder, context, settings["head_size"])}]
    settings["session_options"]["session.disable_cpu_ep_fallback"] = "1"
    for name in ("embedding", "vision"):
        component = public["model"][name]
        component.pop("tokens_per_second", None)
        component["session_options"] = {
            "provider_options": [{"NvTensorRtRtx": {"enable_cuda_graph": "0"}}],
            "session.disable_cpu_ep_fallback": "1",
        }
        model[name] = component
    for key in ("image_token_id", "video_token_id", "vision_start_token_id"):
        model[key] = config[key]
    data["search"]["max_length"] = context
    data["search"]["past_present_share_buffer"] = False
    data["search"].pop("chunk_size", None)
    data = json.loads(json.dumps(data, sort_keys=True))
    data["search"]["chunk_size"] = chunk
    processor = read(vision / "processor_config.json")
    processor["processor"]["name"] = "qwen3_vl_image_processor"
    for transform in processor["processor"]["transforms"]:
        operation = transform["operation"]
        if operation["type"] == "Resize":
            attrs = operation["attrs"]
            attrs.pop("height")
            attrs.pop("width")
            operation["attrs"] = {"height": 768, "width": 1376, **attrs, "interpolation": "CUBIC"}
        elif operation["type"] == "Normalize":
            operation["attrs"].pop("qwen2_5_vl")
            operation["attrs"]["qwen3_vl"] = 1
    for name, value in (("tokenizer_config.json", tokenizer), ("genai_config.json", data),
                        ("processor_config.json", processor)):
        text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
        if name == "processor_config.json":
            text = text.replace("\n", "\r\n")
        (directory / name).write_bytes(text.encode("utf-8"))
    return ["tokenizer.json", "chat_template.jinja", "tokenizer_config.json",
            "genai_config.json", "processor_config.json"]

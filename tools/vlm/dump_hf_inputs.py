"""Reference dump for the img2txt (VLM) scenario.

Renders one prompt of an img2txt input JSON through the model's Hugging Face
AutoProcessor and prints the resulting `input_ids`, so the harness DEBUG token
line can be compared against them token for token. Also prints the processor
values that determine the `model_config.vision` block, so that block is filled
from evidence.

Usage:
    python dump_hf_inputs.py --model <hf_id_or_dir> \
                             --prompt-json <input.json> \
                             --prompt-index 0
"""

import argparse
import json
from pathlib import Path


def collect_image_paths(prompt, base_dir):
    """Image or video-frame paths, resolved the way the executor resolves
    them: relative to the input JSON's own directory."""
    if "images" in prompt:
        return [str(base_dir / p) for p in prompt["images"]]
    return [str(base_dir / p) for p in prompt["video"]["frames"]]


def uses_video_recipe(prompt):
    """Mirrors the executor: the native video path only when the prompt asks
    for it."""
    return "video" in prompt and prompt["video"].get("recipe", "images") == "video"


def build_messages(prompt, image_paths):
    """The message shape Img2TxtExecutor builds: system/assistant stay strings,
    the user turn becomes an array of media parts plus one text part.

    With the "images" recipe every frame is its own image part; with the
    "video" recipe the frames become a single video part, which is what makes
    the model apply its own video preprocessing."""
    messages = []
    if "system" in prompt:
        messages.append({"role": "system", "content": prompt["system"]})

    if uses_video_recipe(prompt):
        import numpy as np
        from PIL import Image
        frames = np.stack([np.array(Image.open(p).convert("RGB"))
                           for p in image_paths])
        content = [{"type": "video", "video": frames}]
    else:
        content = [{"type": "image", "image": p} for p in image_paths]
    content.append({"type": "text", "text": prompt["user"]})
    messages.append({"role": "user", "content": content})

    if "assistant" in prompt:
        messages.append({"role": "assistant", "content": prompt["assistant"]})

    return messages


def find_runs(ids):
    """Maximal runs of one repeated id, the rule Img2TxtExecutor uses to locate
    the placeholder spans."""
    runs = []
    i = 0
    while i < len(ids):
        j = i
        while j < len(ids) and ids[j] == ids[i]:
            j += 1
        if j - i > 1:
            runs.append((i, j - i, ids[i]))
        i = j
    return runs


def dump_vision_evidence(processor):
    """Print the processor values that determine model_config.vision."""
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None:
        print("image_processor:", type(image_processor).__name__)
        for key in ("size", "patch_size", "merge_size", "pooling_kernel_size",
                    "image_seq_length", "max_soft_tokens", "do_resize"):
            if hasattr(image_processor, key):
                print(f"    {key} = {getattr(image_processor, key)}")

    for key in ("image_token", "boi_token", "eoi_token", "image_seq_length",
                "vision_start_token", "vision_end_token"):
        if hasattr(processor, key):
            print(f"processor.{key} = {getattr(processor, key)!r}")

    # The video processor drives the "video" recipe; the "images" recipe goes
    # through the image processor above. The two reserve different numbers of
    # tokens per frame, so the recipe has to match the dataset.
    video_processor = getattr(processor, "video_processor", None)
    if video_processor is not None:
        print("video_processor:", type(video_processor).__name__,
              "(drives model_config.vision.video)")
        for key in ("max_soft_tokens", "num_frames", "fps", "merge_size"):
            if hasattr(video_processor, key):
                print(f"    {key} = {getattr(video_processor, key)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        help="Hugging Face model id or local directory")
    parser.add_argument("--prompt-json", required=True, type=Path,
                        help="img2txt input file (Img2TxtInputSchema.json)")
    parser.add_argument("--prompt-index", type=int, default=0)
    args = parser.parse_args()

    from transformers import AutoProcessor

    input_json = json.loads(args.prompt_json.read_text(encoding="utf-8"))
    prompt = input_json["prompts"][args.prompt_index]
    image_paths = collect_image_paths(prompt, args.prompt_json.parent)

    processor = AutoProcessor.from_pretrained(args.model)
    dump_vision_evidence(processor)
    print(f"images = {image_paths}")
    print(f"recipe = {'video' if uses_video_recipe(prompt) else 'images'}")

    messages = build_messages(prompt, image_paths)
    add_generation_prompt = messages[-1]["role"] != "assistant"

    encoded = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_dict=True,
    )

    ids = encoded["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    while isinstance(ids[0], list):
        ids = ids[0]

    print(f"add_generation_prompt = {add_generation_prompt}")
    print(f"input_ids ({len(ids)}):")
    print(" ".join(str(i) for i in ids))

    print("image spans (offset, count, token_id):")
    for offset, count, token_id in find_runs(ids):
        print(f"  {offset} {count} {token_id}")


if __name__ == "__main__":
    main()

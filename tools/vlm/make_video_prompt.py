"""Turns a video file into an img2txt dataset entry: a zip of pre-extracted
PNG frames and an input file whose model_config.vision block is derived from
the model's Hugging Face processor and verified against its input_ids."""

import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from dump_hf_inputs import build_messages, find_runs


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise SystemExit("ffmpeg not found on PATH and imageio-ffmpeg is not "
                         f"installed: {exc}")


def extract_frames(video, frames_dir, fps, size, fit):
    """Extracts frames at a fixed rate, all exactly size x size."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    for stale in frames_dir.glob("frame_*.png"):
        stale.unlink()

    if fit == "stretch":
        scale = f"scale={size}:{size}"
    elif fit == "crop":
        scale = (f"scale={size}:{size}:force_original_aspect_ratio=increase,"
                 f"crop={size}:{size}")
    else:  # pad, preserves aspect ratio
        scale = (f"scale={size}:{size}:force_original_aspect_ratio=decrease,"
                 f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2:color=black")

    cmd = [find_ffmpeg(), "-nostdin", "-loglevel", "error", "-i", str(video),
           "-vf", f"fps={fps},{scale}", "-vsync", "0",
           str(frames_dir / "frame_%03d.png")]
    subprocess.run(cmd, check=True)

    frames = sorted(frames_dir.glob("frame_*.png"))
    if not frames:
        raise SystemExit(f"ffmpeg produced no frames from {video}")
    return frames


def flat_ids(encoded):
    ids = encoded["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    while isinstance(ids[0], list):
        ids = ids[0]
    return ids


def probe_vision(processor, messages, frame_count):
    """Derives the vision block from what the model's processor actually emits
    for these messages: the span size, and the text it wraps each span in."""

    ids = flat_ids(processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True))
    rendered = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)

    tok = getattr(processor, "tokenizer", processor)
    media_token = processor.image_token
    media_id = tok.convert_tokens_to_ids(media_token)
    spans = [(o, n) for o, n, t in find_runs(ids) if t == media_id]
    if len(spans) != frame_count:
        raise SystemExit(f"The processor emitted {len(spans)} {media_token!r} "
                         f"spans for {frame_count} frames.")

    counts = {n for _, n in spans}
    if len(counts) != 1:
        raise SystemExit(f"Frames produced differing span sizes {sorted(counts)}; "
                         "this generator only handles uniform spans.")

    # Whatever the processor adds before the first span and after the last
    # one, relative to the template's own placeholders, is prefix/suffix.
    raw = tok(rendered, add_special_tokens=False)["input_ids"]
    if media_id not in raw:
        raise SystemExit(f"The chat template does not emit {media_token!r}.")
    head = raw.index(media_id)
    tail = len(raw) - 1 - raw[::-1].index(media_id)
    first = spans[0][0]
    end = spans[-1][0] + spans[-1][1]
    resume = len(ids) - (len(raw) - tail - 1)
    if (ids[:head] != raw[:head] or ids[resume:] != raw[tail + 1:]
            or first < head or resume < end):
        raise SystemExit("Cannot align the processor output with the template.")

    def decode(part):
        return tok.decode(part, skip_special_tokens=False,
                          clean_up_tokenization_spaces=False)

    return {"ids": ids, "rendered": rendered, "media_token": media_token,
            "tokens_per_span": counts.pop(), "prefix": decode(ids[head:first]),
            "suffix": decode(ids[end:resume])}


def expand(text, placeholder, expansion):
    """The harness's expansion: one forward pass, so an expansion that repeats
    the placeholder is not re-expanded."""
    out, pos, count = "", 0, 0
    while True:
        hit = text.find(placeholder, pos)
        if hit < 0:
            break
        out += text[pos:hit] + expansion
        pos = hit + len(placeholder)
        count += 1
    return out + text[pos:], count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--name", default="clip_001")
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--size", type=int, default=768,
                        help="frames are written exactly size x size")
    parser.add_argument("--fit", choices=["pad", "crop", "stretch"],
                        default="pad")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--context-length", type=int, default=8192)
    args = parser.parse_args()

    from transformers import AutoProcessor

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = args.out_dir / args.name
    frames = extract_frames(args.video, frames_dir, args.fps, args.size,
                            args.fit)
    print(f"extracted {len(frames)} frames at {args.size}x{args.size}")

    prompt = {"user": args.prompt,
              "video": {"frames": [f"{args.name}/{p.name}" for p in frames],
                        "fps": args.fps}}
    messages = build_messages(prompt, [str(p) for p in frames])

    processor = AutoProcessor.from_pretrained(args.model)
    probe = probe_vision(processor, messages, len(frames))
    print(f"{len(frames)} span(s) of {probe['tokens_per_span']} tokens")

    vision = {
        "image_width": args.size,
        "image_height": args.size,
        "placeholder": probe["media_token"],
        "expansion": {"token": probe["media_token"]},
        "tokens_per_image": {"mode": "fixed", "count": probe["tokens_per_span"]},
    }
    if probe["prefix"]:
        vision["expansion"]["prefix"] = probe["prefix"]
    if probe["suffix"]:
        vision["expansion"]["suffix"] = probe["suffix"]

    input_json = {
        "category": "VLM",
        "model_config": {
            "context_length": args.context_length,
            "search": {"method": "greedy", "temperature": 0.0,
                       "stop_on_eos": True, "max_length": args.max_length},
            "vision": vision,
        },
        "prompts": [prompt],
    }

    # Replay the harness rule and refuse to emit a dataset that would not
    # reproduce the processor's own tokenization.
    expansion = (vision["expansion"].get("prefix", "")
                 + vision["expansion"]["token"] * probe["tokens_per_span"]
                 + vision["expansion"].get("suffix", ""))
    expanded, placeholders = expand(probe["rendered"], vision["placeholder"],
                                    expansion)
    tok = getattr(processor, "tokenizer", processor)
    replayed = tok(expanded, add_special_tokens=False)["input_ids"]

    if placeholders != len(frames):
        raise SystemExit(f"template emitted {placeholders} placeholders for "
                         f"{len(frames)} frames")
    if replayed != probe["ids"]:
        raise SystemExit("the harness expansion rule does not reproduce this "
                         "model's tokenization; do not use this dataset")
    print(f"verified: {len(replayed)} tokens match the processor exactly")

    json_path = args.out_dir / f"{args.name}.json"
    json_path.write_text(json.dumps(input_json, indent=2) + "\n",
                         encoding="utf-8")

    zip_path = args.out_dir / f"{args.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=9) as z:
        for frame in frames:
            z.write(frame, f"{args.name}/{frame.name}")

    print(f"wrote {json_path}")
    print(f"wrote {zip_path}")
    print(f'  InputFilePath: "file://{json_path.resolve().as_posix()}"')
    print(f'  AssetsPath   : "file://{zip_path.resolve().as_posix()}"')


if __name__ == "__main__":
    main()

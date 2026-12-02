"""CLIP score: cosine similarity (x100) between each image's CLIP embedding and its prompt's."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


def _as_tensor(feats) -> torch.Tensor:
    """Older transformers versions return the embedding tensor directly; newer ones
    (5.x) return a BaseModelOutputWithPooling with the embedding in .pooler_output."""
    return feats if isinstance(feats, torch.Tensor) else feats.pooler_output


def _encode_image(model, processor, device: str, path: Union[str, Path]) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    feats = model.get_image_features(**inputs)
    return F.normalize(_as_tensor(feats), dim=-1)


def _encode_text(model, processor, device: str, text: str) -> torch.Tensor:
    inputs = processor(text=text, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    feats = model.get_text_features(**inputs)
    return F.normalize(_as_tensor(feats), dim=-1)


@torch.no_grad()
def compute_clip_score(
    image_paths: list[Union[str, Path]],
    prompts: list[str],
    model_name: str = "openai/clip-vit-base-patch16",
    device: str = "cpu",
    images_per_prompt: int = 1,
) -> dict:
    """Score each (image, prompt) pair with CLIP cosine similarity (x100), averaging every
    images_per_prompt consecutive entries into one per-prompt score.

    Returns: {"mean_clip_score": float, "per_sample": [{"prompt", "image"|"images", "clip_score"}]}.
    """
    assert len(image_paths) == len(prompts), (
        f"{len(image_paths)} images vs {len(prompts)} prompts."
    )
    assert len(image_paths) % images_per_prompt == 0, (
        f"{len(image_paths)} images is not a multiple of images_per_prompt={images_per_prompt}."
    )

    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device).eval()

    raw_scores = []
    for img_path, prompt in tqdm(zip(image_paths, prompts), total=len(prompts), desc="CLIP scoring"):
        img_feat = _encode_image(model, processor, device, img_path)
        txt_feat = _encode_text(model, processor, device, prompt)
        score = max(100.0 * (img_feat @ txt_feat.T).item(), 0.0)
        raw_scores.append(score)

    per_sample = []
    for i in range(0, len(image_paths), images_per_prompt):
        group_paths = image_paths[i:i + images_per_prompt]
        group_scores = raw_scores[i:i + images_per_prompt]
        prompt = prompts[i]
        entry = {"prompt": prompt, "clip_score": round(sum(group_scores) / len(group_scores), 4)}
        if images_per_prompt > 1:
            entry["images"] = [str(p) for p in group_paths]
        else:
            entry["image"] = str(group_paths[0])
        per_sample.append(entry)

    return {
        "mean_clip_score": sum(s["clip_score"] for s in per_sample) / len(per_sample),
        "per_sample": per_sample,
    }

"""GenEval: object presence/count/color/relative-position accuracy via a Mask2Former detector."""

from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional, Union

import numpy as np
import requests
import torch
import truststore
from loguru import logger
from PIL import Image, ImageOps
from tqdm import tqdm

truststore.inject_into_ssl()

COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]

_DETECTOR_WEIGHTS_URL = (
    "https://download.openmmlab.com/mmdetection/v3.0/mask2former/"
    "mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco/"
    "mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco_20220504_001756-c9d0c4f2.pth"
)
_METADATA_URL = "https://raw.githubusercontent.com/djghosh13/geneval/main/prompts/evaluation_metadata.jsonl"
_OBJECT_NAMES_URL = "https://raw.githubusercontent.com/djghosh13/geneval/main/evaluation/object_names.txt"
# evaluation_metadata.jsonl / object_names.txt fetched from djghosh13/geneval (MIT License)

_models = {}  # lazy singleton cache: detector, clip_model, clip_transform, tokenizer, classnames, zsc, inference_detector


def _download_if_missing(path: Path, url: str) -> None:
    if path.exists():
        return
    logger.info(f"Downloading {path.name} to {path} ...")
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    path.write_bytes(response.content)


class _ImageCrops(torch.utils.data.Dataset):
    """Crops/masks detected objects out of an image for CLIP color classification."""

    def __init__(self, image: Image.Image, objects, transform, bgcolor: str = "#999"):
        self._image = image.convert("RGB")
        if bgcolor == "original":
            self._blank = self._image.copy()
        else:
            self._blank = Image.new("RGB", image.size, color=bgcolor)
        self._objects = objects
        self._transform = transform

    def __len__(self):
        return len(self._objects)

    def __getitem__(self, index):
        box, mask = self._objects[index]
        if mask is not None:
            image = Image.composite(self._image, self._blank, Image.fromarray(mask))
        else:
            image = self._image
        image = image.crop(box[:4])
        return (self._transform(image), 0)


_SUBSET_SIZE = 100
_SUBSET_SEED = 42


def _build_stratified_subset(full_path: Path, subset_path: Path, target: int, seed: int) -> None:
    """Proportionally sample `target` rows per tag - the full set blocks prompts by tag
    rather than interleaving them, so a plain prefix cut would badly skew tag coverage."""
    # 1. Load every row from the full 553-prompt file.
    rows = []
    with open(full_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    # 2. Group rows by their "tag" (skill category): position, color_attr, two_object, ...
    by_tag = defaultdict(list)
    for r in rows:
        by_tag[r["tag"]].append(r)

    # 3. Decide how many of the `target` output rows each tag gets, proportional to its
    # share of the full set.
    tags_sorted = sorted(by_tag.items(), key=lambda kv: -len(kv[1]))
    alloc = {}
    remaining = target
    for i, (tag, items) in enumerate(tags_sorted):
        n = remaining if i == len(tags_sorted) - 1 else round(len(items) / len(rows) * target)
        alloc[tag] = n
        remaining -= n

    # 4. One seeded RNG so the whole sample is
    # reproducible and unaffected by any other code calling random.* elsewhere.
    rng = random.Random(seed)
    sample = []
    for tag, items in by_tag.items():
        # Shuffle each tag's rows, then take the allocated count off the front -
        # a random draw of `alloc[tag]` rows from that tag, not the first N in the file.
        shuffled = items[:]
        rng.shuffle(shuffled)
        sample.extend(shuffled[: alloc[tag]])
    # 5. Shuffle the combined sample so tags are interleaved in the output file
    # instead of appearing as separate blocks.
    rng.shuffle(sample)

    subset_path.parent.mkdir(parents=True, exist_ok=True)
    with open(subset_path, "w", encoding="utf-8") as f:
        for r in sample:
            f.write(json.dumps(r) + "\n")
    logger.info(f"Built stratified {len(sample)}-prompt subset: {subset_path}")


def load_geneval_metadata(
    metadata_path: Union[str, Path] = "data/evaluation_metadata_subset.jsonl", max_prompts: Optional[int] = None
) -> list[dict]:
    """Load a GenEval metadata file (one JSON object per line: tag/include/exclude/prompt).
    The full set and default subset filenames are auto-downloaded/built if missing."""
    path = Path(metadata_path)
    if path.name == "evaluation_metadata.jsonl":
        _download_if_missing(path, _METADATA_URL)
    elif path.name == "evaluation_metadata_subset.jsonl":
        if not path.exists():
            full_path = path.with_name("evaluation_metadata.jsonl")
            _download_if_missing(full_path, _METADATA_URL)
            _build_stratified_subset(full_path, path, _SUBSET_SIZE, _SUBSET_SEED)
    elif not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    metadata = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                metadata.append(json.loads(line))
    if max_prompts is not None:
        metadata = metadata[:max_prompts]
    return metadata


def _remap_mask2former_keys(state_dict: dict) -> dict:
    """Remap Mask2Former checkpoint keys from mmdet 2.x naming to mmdet 3.x naming."""
    remapped = {}
    for k, v in state_dict.items():
        new_k = k
        new_k = re.sub(r"(pixel_decoder\.encoder\.layers\.\d+)\.attentions\.0\.", r"\1.self_attn.", new_k)
        new_k = re.sub(r"(pixel_decoder\.encoder\.layers\.\d+)\.ffns\.0\.layers\.", r"\1.ffn.layers.", new_k)
        new_k = re.sub(r"(transformer_decoder\.layers\.\d+)\.attentions\.0\.", r"\1.self_attn.", new_k)
        new_k = re.sub(r"(transformer_decoder\.layers\.\d+)\.attentions\.1\.", r"\1.cross_attn.", new_k)
        new_k = re.sub(r"(transformer_decoder\.layers\.\d+)\.ffns\.0\.layers\.", r"\1.ffn.layers.", new_k)
        remapped[new_k] = v
    return remapped


def _load_models(
    detector_weights: str,
    detector_config: Optional[str],
    object_names_path: str,
    clip_model_name: str,
    device: str,
) -> None:
    try:
        import mmdet
        from mmdet.apis import init_detector, inference_detector
        import open_clip
        from clip_benchmark.metrics import zeroshot_classification as zsc

        zsc.tqdm = lambda it, *args, **kwargs: it
    except ImportError as e:
        raise ImportError(
            "Install dependencies:\n"
            "  pip install -r requirements.txt\n"
            "  # Mask2Former weights are downloaded automatically on first use"
        ) from e

    config = detector_config
    if config is None:
        mim_dir = os.path.join(os.path.dirname(mmdet.__file__), ".mim/configs/mask2former")
        for name in (
            "mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco.py",  # mmdet 3.x
            "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py",  # mmdet 2.x
        ):
            candidate = os.path.join(mim_dir, name)
            if os.path.exists(candidate):
                config = candidate
                break
        if config is None:
            raise FileNotFoundError(f"Mask2Former config not found in {mim_dir}. Pass detector_config explicitly.")

    weights_path = Path(detector_weights)
    if not weights_path.exists():
        logger.info(f"Downloading Mask2Former weights to {detector_weights} ...")
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(_DETECTOR_WEIGHTS_URL, str(weights_path))
    logger.info(f"Loading Mask2Former: {detector_weights}")

    # Load ourselves so mmdet-3.x-native keys are tried before falling back to a v2.x remap.
    detector = init_detector(config, checkpoint=None, device=device)
    ckpt = torch.load(detector_weights, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)

    missing, unexpected = detector.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        remapped = _remap_mask2former_keys(state_dict)
        detector.load_state_dict(remapped, strict=False)

    clip_model, _, clip_transform = open_clip.create_model_and_transforms(
        clip_model_name, pretrained="openai", device=device
    )
    tokenizer = open_clip.get_tokenizer(clip_model_name)

    _download_if_missing(Path(object_names_path), _OBJECT_NAMES_URL)
    with open(object_names_path, encoding="utf-8") as f:
        classnames = [line.strip() for line in f]

    _models.update(
        detector=detector,
        clip_model=clip_model,
        clip_transform=clip_transform,
        tokenizer=tokenizer,
        classnames=classnames,
        zsc=zsc,
        inference_detector=inference_detector,
        color_classifiers={},
        device=device,
    )
    logger.info("GenEval models loaded.")


def _color_classification(image: Image.Image, bboxes, classname: str, bgcolor: str) -> list[str]:
    classifiers = _models["color_classifiers"]
    if classname not in classifiers:
        classifiers[classname] = _models["zsc"].zero_shot_classifier(
            _models["clip_model"],
            _models["tokenizer"],
            COLORS,
            [
                f"a photo of a {{c}} {classname}",
                f"a photo of a {{c}}-colored {classname}",
                f"a photo of a {{c}} object",
            ],
            _models["device"],
        )
    clf = classifiers[classname]
    dataloader = torch.utils.data.DataLoader(
        _ImageCrops(image, bboxes, _models["clip_transform"], bgcolor),
        batch_size=16,
        num_workers=0,
    )
    with torch.no_grad():
        pred, _ = _models["zsc"].run_classification(_models["clip_model"], clf, dataloader, _models["device"])
    return [COLORS[idx.item()] for idx in pred.argmax(1)]


def _compute_iou(box_a, box_b) -> float:
    def area(b):
        return max(b[2] - b[0] + 1, 0) * max(b[3] - b[1] + 1, 0)

    i = area([max(box_a[0], box_b[0]), max(box_a[1], box_b[1]), min(box_a[2], box_b[2]), min(box_a[3], box_b[3])])
    u = area(box_a) + area(box_b) - i
    return i / u if u else 0.0


def _relative_position(obj_a, obj_b, position_threshold: float) -> set:
    boxes = np.array([obj_a[0], obj_b[0]])[:, :4].reshape(2, 2, 2)
    center_a, center_b = boxes.mean(axis=-2)
    dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
    offset = center_a - center_b
    revised = np.maximum(np.abs(offset) - position_threshold * (dim_a + dim_b), 0) * np.sign(offset)
    if np.all(np.abs(revised) < 1e-3):
        return set()
    dx, dy = revised / np.linalg.norm(offset)
    relations = set()
    if dx < -0.5:
        relations.add("left of")
    if dx > 0.5:
        relations.add("right of")
    if dy < -0.5:
        relations.add("above")
    if dy > 0.5:
        relations.add("below")
    return relations


def _evaluate(image: Image.Image, objects: dict, metadata: dict, bgcolor: str, position_threshold: float) -> tuple[bool, str]:
    correct = True
    reason = []
    matched_groups = []

    for req in metadata.get("include", []):
        classname = req["class"]
        matched = True
        found_objects = objects.get(classname, [])[: req["count"]]
        if len(found_objects) < req["count"]:
            correct = matched = False
            reason.append(f"expected {classname}>={req['count']}, found {len(found_objects)}")
        else:
            if "color" in req:
                colors = _color_classification(image, found_objects, classname, bgcolor)
                if colors.count(req["color"]) < req["count"]:
                    correct = matched = False
                    reason.append(
                        f"expected {req['color']} {classname}>={req['count']}, found "
                        + f"{colors.count(req['color'])} {req['color']}; and "
                        + ", ".join(f"{colors.count(c)} {c}" for c in COLORS if c in colors)
                    )
            if "position" in req and matched:
                expected_rel, target_group = req["position"]
                if matched_groups[target_group] is None:
                    correct = matched = False
                    reason.append(f"no target for {classname} to be {expected_rel}")
                else:
                    for obj in found_objects:
                        for target_obj in matched_groups[target_group]:
                            true_rels = _relative_position(obj, target_obj, position_threshold)
                            if expected_rel not in true_rels:
                                correct = matched = False
                                reason.append(
                                    f"expected {classname} {expected_rel} target, "
                                    f"found {' and '.join(true_rels)} target"
                                )
                                break
                        if not matched:
                            break

        matched_groups.append(found_objects if matched else None)

    for req in metadata.get("exclude", []):
        classname = req["class"]
        if len(objects.get(classname, [])) >= req["count"]:
            correct = False
            reason.append(f"expected {classname}<{req['count']}, found {len(objects[classname])}")

    return correct, "\n".join(reason)


def _evaluate_image(
    filepath: Union[str, Path],
    metadata: dict,
    threshold: float,
    counting_threshold: float,
    max_objects: int,
    nms_threshold: float,
    bgcolor: str,
    position_threshold: float,
) -> dict:
    result = _models["inference_detector"](_models["detector"], str(filepath))
    classnames = _models["classnames"]

    if hasattr(result, "pred_instances"):
        pred = result.pred_instances
        bboxes = pred.bboxes.cpu().numpy()
        scores = pred.scores.cpu().numpy()
        labels = pred.labels.cpu().numpy()
        num_classes = len(classnames)
        masks_arr = None
        if hasattr(pred, "masks") and pred.masks is not None:
            masks_arr = pred.masks.cpu().numpy()
        bbox = []
        segm = [[] for _ in range(num_classes)] if masks_arr is not None else None
        for cls_idx in range(num_classes):
            mask = labels == cls_idx
            if mask.any():
                cls_boxes = np.concatenate([bboxes[mask], scores[mask, None]], axis=1)
                if masks_arr is not None:
                    for inst_idx in np.where(mask)[0]:
                        segm[cls_idx].append(masks_arr[inst_idx])
            else:
                cls_boxes = np.zeros((0, 5), dtype=np.float32)
            bbox.append(cls_boxes)
    else:
        bbox = result[0] if isinstance(result, tuple) else result
        segm = result[1] if isinstance(result, tuple) and len(result) > 1 else None

    image = ImageOps.exif_transpose(Image.open(filepath))

    conf_threshold = counting_threshold if metadata.get("tag") == "counting" else threshold
    detected = {}
    for index, classname in enumerate(classnames):
        ordering = np.argsort(bbox[index][:, 4])[::-1]
        ordering = ordering[bbox[index][ordering, 4] > conf_threshold]
        ordering = ordering[:max_objects].tolist()
        detected[classname] = []
        while ordering:
            best = ordering.pop(0)
            detected[classname].append((bbox[index][best], None if segm is None else segm[index][best]))
            ordering = [
                o for o in ordering
                if nms_threshold == 1 or _compute_iou(bbox[index][best], bbox[index][o]) < nms_threshold
            ]
        if not detected[classname]:
            del detected[classname]

    is_correct, reason = _evaluate(image, detected, metadata, bgcolor, position_threshold)
    return {"tag": metadata.get("tag", "unknown"), "correct": is_correct, "reason": reason}


def compute_geneval(
    image_paths: list[Union[str, Path]],
    metadata: list[dict],
    images_per_prompt: int = 1,
    detector_weights: str = "data/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco.pth",
    detector_config: Optional[str] = None,
    object_names_path: str = "data/object_names.txt",
    clip_model: str = "ViT-L-14",
    device: str = "cpu",
    threshold: float = 0.3,
    counting_threshold: float = 0.9,
    max_objects: int = 16,
    nms_threshold: float = 1.0,
    position_threshold: float = 0.1,
    bgcolor: str = "#999",
) -> dict:
    """Score GenEval accuracy. image_paths is flat, grouped by prompt:
    [p0_img0, ..., p0_img{images_per_prompt-1}, p1_img0, ...].
    Returns: {"overall_accuracy", "per_skill": {tag: float}, "per_sample": [...]}."""
    n_prompts = len(metadata)
    assert len(image_paths) == n_prompts * images_per_prompt, (
        f"Got {len(image_paths)} images for {n_prompts} prompts at "
        f"images_per_prompt={images_per_prompt} (expected {n_prompts * images_per_prompt})."
    )

    if "detector" not in _models:
        _load_models(detector_weights, detector_config, object_names_path, clip_model, device)

    skill_scores = defaultdict(list)
    per_sample = []

    for i, meta in enumerate(tqdm(metadata, total=n_prompts, desc="GenEval")):
        imgs = image_paths[i * images_per_prompt : (i + 1) * images_per_prompt]
        img_results = [
            _evaluate_image(img, meta, threshold, counting_threshold, max_objects, nms_threshold, bgcolor, position_threshold)
            for img in imgs
        ]

        prompt_score = sum(int(r["correct"]) for r in img_results) / len(img_results)
        skill = img_results[0]["tag"]
        skill_scores[skill].append(prompt_score)

        per_sample.append({
            "prompt": meta.get("prompt", ""),
            "tag": skill,
            "images": [str(img) for img in imgs],
            "correct": prompt_score,
            "reason": [r["reason"] for r in img_results],
        })

    per_skill = {sk: sum(v) / len(v) for sk, v in skill_scores.items()}
    all_scores = [s["correct"] for s in per_sample]

    return {
        "overall_accuracy": sum(all_scores) / len(all_scores),
        "per_skill": per_skill,
        "per_sample": per_sample,
    }

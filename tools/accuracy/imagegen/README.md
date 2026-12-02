# Image-generation accuracy

Image quality is evaluated with two complementary metrics. **CLIP Score** measures whether an
image is semantically aligned with its prompt. **GenEval** measures whether the image satisfies
the prompt's explicit compositional requirements. Both metrics must pass.

| Metric | What it evaluates | Reported score | Pass threshold |
| --- | --- | --- | --- |
| CLIP Score | Overall text-to-image semantic alignment | `clip.mean_clip_score` | **>= 30.0** |
| GenEval | Requested objects, counts, colors, and relative positions | `geneval.overall_accuracy` | **>= 0.78** (78%) |

## CLIP Score

CLIP Score is a continuous similarity measure. A pre-trained CLIP model independently encodes
the generated image and its caption into normalized feature vectors. The score for one image is:

`max(0, 100 x cosine_similarity(image_embedding, caption_embedding))`

The harness averages images belonging to the same prompt, if applicable, then averages all
per-prompt scores. It uses `openai/clip-vit-base-patch16` and the COCO 2014 caption subset
(`captions_source_500.tsv` by default). Higher scores mean stronger overall agreement with the
caption. CLIP Score is useful for broad semantic alignment, but it does not reliably confirm every
individual detail in a complex prompt. To overcome this, we propose using GenEval.

## GenEval

GenEval is a compositional correctness measure. It tests six skills: single object, two objects,
counting, colors, color attributes, and relative position. For each prompt, the harness generates
and evaluates four images. Each image receives a binary result: **1** when all requirements are
met or **0** otherwise.

Object presence, count, and position are checked with a Mask2Former detector. Color requirements
are checked with CLIP-based color classification. The four image results are averaged to obtain a
prompt score; all prompt scores are then averaged to produce `geneval.overall_accuracy`:

`overall_accuracy = average_prompt(average_of_4_image_results)`

The default evaluation set is a stratified 100-prompt subset of GenEval's 553 prompts, preserving
the mix of all six skills. Per-skill scores are included in `geneval.per_skill` for diagnosis, but
only `geneval.overall_accuracy` determines the GenEval pass/fail result.

## Passing criteria and reporting

| Requirement | Rule |
| --- | --- |
| CLIP Score | `clip.mean_clip_score >= 30.0` |
| GenEval | `geneval.overall_accuracy >= 0.78` |

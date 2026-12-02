# Gemma security-camera image profile

The source frames are 1376 x 768, identical to the Qwen3.8 security-camera
frames. Use the existing prepared Qwen images directly; do not upscale the
previous 1056 x 576 Gemma images. The prepared dimensions in `provenance.json`
apply to these files. Dataset provenance, privacy blurring, frame selection,
and license remain unchanged.

For the Gemma4 E4B projector and llama.cpp implementation used in validation,
the source dimensions align internally to 1392 x 768. With 16-pixel patches
and a merge factor of 3, the resulting 48-pixel grid has 29 x 16 = 464 visual
tokens per image. The fixed expansion count in `securitycam-dropoff.json`
must match this value. Qwen uses a different encoder, so equal source image
dimensions do not imply equal visual-token counts.

This restores the profile used in local Gemma camera performance testing.
The prompts, frame order, tool calls, and output limits are unchanged.

## Publishing the assets

The vendor configuration downloads the prompt and `frames.zip` from the
MLPerf public asset bucket. When publishing this change, update both assets
under `scenario_files/llm/gemma4/e4b-it/prompts/agentic/securitycam_dropoff/`:

- Publish the updated `securitycam-dropoff.json`.
- Repackage the corrected `frames/` directory as `frames.zip`, preserving
  its existing archive layout.

The prompt and archive must be published together. Refresh cached copies
before testing; an old archive paired with the new prompt has incompatible
image dimensions. No bucket upload is performed by this source change.

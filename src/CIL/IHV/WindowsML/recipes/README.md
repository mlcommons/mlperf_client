# Windows ML model recipes

Recipes describe the final model-creation process, public inputs and build
dependencies. Model weights are not included. Missing inputs or scripts are
explicitly identified; a source model name alone is not an executable recipe.

## Reference document list

Paths below are relative to this directory. Model documents refer to support
files by name. Public source repository identifiers and revisions are given in
the corresponding model document or source JSON; executable download URLs remain
in machine-readable source locks.

| Ref | Model / provider | Primary document |
|---|---|---|
| H1 | Gemma 4 E4B / HIP | `HIP/gemma-4-E4B-it/RECIPE.md` |
| H2 | Phi-4 Mini / HIP | `HIP/Phi-4-mini-instruct/RECIPE.md` |
| H3 | Qwen3-8B / HIP | `HIP/Qwen3-8B/RECIPE.md` |
| H4 | Qwen3.6-35B-A3B / HIP | `HIP/Qwen3.6-35B-A3B/RECIPE.md` |
| H5 | Qwen3.8-27B / HIP | `HIP/Qwen3.8-27B/RECIPE.md` |
| R1 | Qwen3-8B / RyzenAI | `RyzenAI/Qwen3-8B/README.md` |
| O1 | Phi-4 Mini / OpenVINO NPU | `OpenVINO/Phi-4-mini-instruct/NPU/reproduction/README.md` |
| O2 | Qwen3.6-35B-A3B / OpenVINO GPU | `OpenVINO/Qwen3.6-35B-A3B/GPU/README.md` |
| O3 | Qwen3.8-27B / OpenVINO GPU | `OpenVINO/Qwen3.8-27B/GPU/recipe/README.md` |
| N1 | Gemma 4 E4B / NvTensorRtRtx | `NvTensorRtRtx/gemma-4-E4B-it/RECIPE.md` |
| N2 | Qwen3-8B / NvTensorRtRtx | `NvTensorRtRtx/Qwen3-8B/RECIPE.md` |
| N3 | Qwen3.6-35B-A3B / NvTensorRtRtx | `NvTensorRtRtx/Qwen3.6-35B-A3B/RECIPE.md` |
| N4 | Qwen3.8-27B / NvTensorRtRtx | `NvTensorRtRtx/Qwen3.8-27B/RECIPE.md` |
| N5 | Phi-4 Mini / NvTensorRtRtx | `NvTensorRtRtx/Phi-4-mini-instruct/RECIPE.md` |
| Q1 | Phi-4 Mini / QNN | `QNN/Phi-4-mini-instruct/README.md` |
| Q2 | Qwen3-8B / QNN | `QNN/Qwen3-8B/README.md` |

### Included support files

- **H1-H5:** each document's `reproduction` directory contains `rebuild.py`,
  `requirements.txt` and `submission.json` (output identities).
- **H1:** `gemma4.json`, `rebuild_public_hip_model.py`, `gemma_hip_compat.py`,
  `hip65_compat.py`, `requirements-public-model-build.txt`; model-level
  `LICENSE` and `NOTICE`.
- **H2:** `public-sources.json`.
- **H3:** `qwen3-public-payload-sources.json`, `qwen3-8b-chunk512.json`,
  `configure_public_hip_search.py`.
- **H4:** `qwen36.json`, `qwen36-canonical-tokenizer.json`,
  `qwen3.6-35b-a3b-chunk512.json`.
- **H5:** `qwen38.json`, `qwen38-canonical-tokenizer.json`,
  `qwen3.8-27b-chunk512.json`.
- **H4-H5:** `rebuild_public_hip_model.py`, `hip65_compat.py`,
  `repair_public_hip_tokenizer.py`, `configure_public_hip_search.py`.
- **O1:** beside its document, `rebuild.py`, `requirements.txt`,
  `submission.json` and `package-configs/phi4_openvino_npu.json` /
  `package-configs/phi4_openvino_npu_agentic.json`. Template bytes and filenames
  are hash-pinned build inputs, not artifact-feed identifiers.
- **O2:** `source_info.json` beside its document; build files in `recipe`.
- **O3:** build files beside its document; `source_info.json` in the parent directory.
- **N1-N5:** `source_info.json` beside each document records public inputs,
  conversion settings and output filenames. These NVIDIA entries are simplified
  build descriptions; model-generation programs are not included in their
  directories.
- **Q1:** `htp_sc8380xp.json` beside its document.

### OpenVINO build-file references (O2-O3)

Both models include the following build files in their `GPU/recipe` directories.
The model documents describe the creation procedure and build commands.

| Filename | Build role |
|---|---|
| `source.json` | Public source revision, selected files, sizes and hashes. |
| `requirements.txt`, `requirements-lock.txt` | Direct and full build dependency pins. |
| `recipe.py` | Source download, model creation and packaging entry point. |
| `graph_builder.py` | Decoder, embedding and vision IR transformations. |
| `templates/genai_config.json` | Native model dimensions, role settings and generation configuration. |
| `templates/processor_config.json` | Native image-processing configuration. |
| `templates/Intel_WindowsML-OpenVINO_GPU*.json`, `templates/agentic_cases.json` | Generated model configurations and workload index. |
| `RELEASE_MANIFEST.json` | Expected runtime-file and uncompressed archive-member hashes. |
| `test_recipe.py` | Offline regression tests for the build helpers. |
| `MODEL_LICENSE.txt`, `LICENSE.md` | Model and build-script license texts. |

### Public upstream references

- H1-H5, R1, O2-O3 and N1-N4 identify public Hugging Face sources and pins
  in their model documents/source locks.
- N5 starts from the public MLPerf Client NVIDIA ONNX distribution, identified
  by its three file hashes.
- Q1: GitHub `microsoft/olive-recipes`,
  `microsoft-Phi-4-mini-instruct/QAIRT/htp_sc8380xp.json`.
- Q2: GitHub `microsoft/olive-recipes`,
  `Qwen-Qwen3-8B/QAIRT/htp_sc8380xp.json`.
  Neither QNN reference has a supplied commit pin.

## Configuration placement

Defaults are in `data/configs/vendors_default` at the repository root, named
`<Vendor>_WindowsML-<EP>_<Device>.json` under the appropriate `llm`, `agentic`
or `image-gen` model directory. Gemma 4, Qwen3.6 and Qwen3.8 retain the
`experimental` classification. NVIDIA FLUX variants retain `_FP8` / `_NVFP4`.

Model asset paths are `file://<filename>` placeholders until public server URLs
are assigned. For local use, select the model directory with `BaseDir`.
Do not substitute a different build for an incomplete recipe.

# llama.cpp batching and speculative decoding

The shared llama.cpp execution provider supports optional speculative decoding:
DFlash with a separate draft model, or integrated MTP. It is not a
CUDA-specific implementation. The same settings are available to
all llama.cpp backends; actual support depends on the selected backend, target
model, draft model, and upstream rollback/feature-extraction support.

## Scope and upstream dependency

The adapter pins llama.cpp to
[`d80619397c2ba5cf1366c29f7d43699ca3a159b9`](https://github.com/ggml-org/llama.cpp/tree/d80619397c2ba5cf1366c29f7d43699ca3a159b9) (release b11756).
It links `llama-common` and uses upstream DFlash initialization, drafting,
feature extraction, and acceptance helpers. It also uses the internal
`llama-ext.h` API: keep the dependency pin and adapter changes together when
updating llama.cpp. No separate fork or patch to llama.cpp is required.

## Configuration ownership

Existing shared fields stay in the prompt input's `model_config`: context
length and search settings (method, output limit, sampling, etc.) are not
duplicated in the llama.cpp EP config. Chat-template and thinking controls
also remain in their existing input fields. Other EPs, including WindowsML,
are unchanged.

The following belong in `Scenarios[].ExecutionProviders[].Config` for
`Name: "llama-cpp"`:

| Setting | Default / meaning |
| --- | --- |
| `batch_size` | Optional positive logical batch limit; omitted retains the existing derived value. |
| `ubatch_size` | Optional positive physical batch limit; omitted uses the upstream default. |
| `spec_type` | `"none"` (default), `"draft-dflash"`, or `"draft-mtp"` (integrated MTP). |
| `spec_draft_model` | Required for DFlash: a local GGUF path or filename. Existing absolute/CWD-relative paths retain their behavior; otherwise a relative path is resolved beside the target model. Not a URL or config-file-relative path. |
| `spec_draft_n_max` | Maximum draft proposals, default 7 for DFlash or 2 for MTP, supported range 1–64. |
| `spec_draft_backend_sampling` | Boolean, default true; controls draft-side backend sampling, not target sampling. |

`gpu_layers`, `device_type`, `device_id`, `fa`, and `no_mmap` remain existing
EP settings; `no_mmap` applies to model loading. Set `no_mmap: 0`
to permit upstream automatic loading, or `1` to disable mmap. The draft
receives the corresponding device/offload, flash-attention and load settings.
Target automatic offload fallback does not establish a joint target+draft
memory budget; leave sufficient memory for both.

Example backend-neutral EP fragment (select a backend supported by your build):

```json
{
  "spec_type": "draft-dflash",
  "spec_draft_model": "models/compatible-draft.gguf",
  "spec_draft_n_max": 7,
  "spec_draft_backend_sampling": true,
  "batch_size": 4096,
  "ubatch_size": 512
}
```

For automatic staging, add `DraftModelPath` containing the pinned GGUF URL to
the target's `Models` object, alongside `FilePath` and `TokenizerPath`. Existing
generic model-companion handling downloads it beside the target; no CLI change
is needed. Set `spec_draft_model` to the draft's filename, not the URL. The
llama.cpp backend resolves the file at initialization for both text and nested
VLM calls. An existing CWD-relative file takes precedence for compatibility;
use an absolute path to disambiguate local overrides. Missing files fail
explicitly. For offline runs, use the populated cache or an explicit local
path and remove the remote `DraftModelPath` declaration to skip downloading.
The EP itself does not download models or expand
environment variables. The target and draft must be compatible; an
arbitrary small language model cannot substitute for a DFlash draft.
Both effective batch limits must fit `spec_draft_n_max + 1` tokens. DFlash
requires shared `search.method: "greedy"`; non-greedy requests are rejected rather than silently changing their sampling.
Set `spec_type: "none"` to use the normal path and avoid loading the draft.

A scenario with any other `spec_type` must declare
`"Optimizations": ["speculative-decoding"]`, or the harness rejects the
config; see [OPTIMIZATIONS_CONFIG.md](../../../../../docs/OPTIMIZATIONS_CONFIG.md).

## Integrated MTP with the existing Qwen3.6 Q4_0 model

The MLCommons-hosted `Qwen_Qwen3.6-35B-A3B-Q4_0.gguf` already contains one
`nextn`/MTP layer. No alternate quantization, separate draft file, or new
download is required. In a copy of its normal llama.cpp config, add:

```json
"spec_type": "draft-mtp",
"spec_draft_n_max": 2
```

Omit `spec_draft_model`: this integration uses only the target's embedded MTP
head and rejects an external draft path for MTP. The adapter explicitly loads
the MTP tensors and creates a draft context borrowing the target model. A
target without MTP layers is rejected. The existing greedy verification loop,
context-boundary guard and image-prefill callbacks are shared with DFlash.
Greedy search and batch/ubatch capacity of at least `spec_draft_n_max + 1`
remain required.

Compare MTP off/on with identical target weights, prompts, batch sizes and
loading settings. Text and vision need separate runtime validation; the
presence of an MTP head does not establish accuracy or a performance gain.

## Decode flow

1. Load the target and optional vision projector, then initialize the draft.
   Check that the target supports partial sequence rollback.
2. Prefill the target in physical batches and transfer extracted features to
   the draft after each batch. For image inputs, the existing multimodal decode
   callback transfers features after image-embedding batches too.
3. Propose a block, remove provisional draft state, verify the block with the
   target's greedy sampler, accept the matching prefix and the target's next
   token, and roll back rejected target/draft positions.
4. Emit only target-verified tokens through the existing callback. Respect the
   output/context limits and target end-of-generation tokens. Clear sequence
   memory between independent requests and free speculative state on teardown.

Image encoding is not speculated. A compatible text/VLM target can reuse the
same trained draft when upstream supports its feature flow. This does not imply
that every multimodal architecture or backend supports DFlash. Prompts ending
inside an image span are rejected. A one-token output has no draft proposals.
Logs expose effective context/batch sizes and generated/proposed/accepted counts.

## Validation and limitations

The shared implementation was built for Windows x64 CUDA and CPU, and
cross-built for Windows ARM64 CUDA. Runtime comparisons were performed on
Windows x64 / RTX 5090 using Qwen3.8-27B Q4_0 and a DFlash2 Q4_K_M draft.
Text and image-input flows completed, including the security-camera trace.
CPU runtime, AMD, and Apple Metal runtime validation are not claimed here.
Cross-vendor configuration availability is not a promise of equal performance
or validation on every backend.

Full IFEval, 541 prompts, greedy with reasoning disabled:

| Prompt-level metric | Spec off | Spec on |
| --- | ---: | ---: |
| Strict | 444/541 (82.07%) | 447/541 (82.62%) |
| Loose | 466/541 (86.14%) | 471/541 (87.06%) |
| End-to-end wall time | 63.6 min | 48.1 min |

All responses were present, with no failed jobs. These are development results,
not an official MLPerf submission. Strict rescoring showed one-answer variation;
do not interpret the small increase as an accuracy improvement. Floating-point
differences from batched verification can change greedy outputs near ties:
exact string identity is not claimed. The observations show no aggregate
accuracy loss on this test, not a universal equivalence guarantee.

Full verbal-answer MMLU (five-shot, reasoning off) spec-off scored 11,735/14,042
(83.57%). TinyMMLU spec-on scored 82/100 with
valid textual answers. These verbal-answer runs are distinct from the raw
single-token MMLU protocol; neither alone establishes full accuracy parity.

## Configuration tests

Draft path resolution has a dependency-free C++17 regression test:

```sh
cmake -S tests/draft_path -B build-draft-path-tests
cmake --build build-draft-path-tests --config Release
ctest --test-dir build-draft-path-tests -C Release --output-on-failure
```

Initialize `deps/JSON`, then run the small standalone test target (no GPU or
model weights needed):

```sh
git submodule update --init deps/JSON
cmake -S tests/ggml_config -B build-ggml-config-tests
cmake --build build-ggml-config-tests --config Release
ctest --test-dir build-ggml-config-tests -C Release --output-on-failure
```

For runtime validation, use identical prompts, target weights, tokenizer,
context/output limits and greedy settings with only `spec_type` changed.
Check response coverage, scores and per-question changes in both directions,
not just speed or completion status. Test text and VLM paths separately.

## Context boundary

DFlash can internally evaluate its configured draft block before truncating
the returned tokens to the requested proposal count. Merely limiting `dp.n_max`
to the remaining context is therefore insufficient near the context boundary.
The adapter skips drafting when the remaining context cannot hold both the
pending token and the full block, and uses the existing target verification
path for the pending token. Away from this boundary, behavior is unchanged.

The boundary predicate has a dependency-free C++17 regression test:

```sh
cmake -S tests/speculative_limits -B build-speculative-limits
cmake --build build-speculative-limits --config Release
ctest --test-dir build-speculative-limits -C Release --output-on-failure
```

This unit test checks the guard, not end-to-end GPU inference.

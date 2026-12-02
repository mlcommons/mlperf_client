# VLM (img2txt) Configuration Reference

This document describes the scenario config and the input file used by the
`img2txt` scenario, where a vision-language model answers prompts that pair
text with images or video frames. The harness renders the chat template,
expands every image placeholder to its final token count and tokenizes; the
execution provider runs the vision encoder and must produce exactly the
reserved number of embeddings per image.

## Scenario config

```json
{
  "SystemConfig": {
    "Comment": "<EP> <backend>, <device>",
    "TempPath": "",
    "EPDependenciesConfigPath": ""
  },
  "Scenarios": [
    {
      "Name": "img2txt",
      "Models": [
        {
          "ModelName": "<Display Name>",
          "ModelBaseName": "<model_base_name>",
          "FilePath": "<url>/model.gguf",
          "MMProjPath": "<url>/mmproj-model.gguf",
          "TokenizerPath": "<url>/tokenizer.zip"
        }
      ],
      "InputFilePath": {
        "base": ["<url>/prompts/still_001.json", "<url>/prompts/frames_001.json"]
      },
      "AssetsPath": [
        "<url>/prompts/still_001.png",
        "<url>/prompts/frames_001.zip"
      ],
      "ResultsVerificationFile": "<url>/greedy-results.json",
      "DataVerificationFile": "",
      "Iterations": 1,
      "Delay": 0,
      "ExecutionProviders": [
        {
          "Name": "llama-cpp",
          "Config": {
            "backend": "CUDA",
            "device_type": "GPU",
            "gpu_layers": 999,
            "fa": 0,
            "no_mmap": 1
          }
        }
      ]
    }
  ]
}
```

`ModelBaseName` is required with `"Name": "img2txt"`. A model alias as the
scenario name sets it instead:

| Alias | ModelBaseName | Model |
|---|---|---|
| `gemma4-e4b` | `gemma_4_e4b_it` | Gemma 4 E4B-it |
| `qwen3.8-27b` | `qwen_3_8_27b` | Qwen3.8 27B |
| `qwen3.6-35b-a3b` | `qwen_3_6_35b_a3b` | Qwen3.6 35B-A3B (MoE; not on MLX) |

Images are optional: a prompt without `images` or `video` is plain text and
needs no `model_config.vision`, so the same aliases run text and agentic
prompt sets (`"prompt_files": true` loads prompt texts from files next to the
input JSON, as in txt2txt).

The optional scenario field `IsVision` makes the workload explicit:

| Name | `IsVision` absent | `true` | `false` |
|---|---|---|---|
| model alias above | img2txt | img2txt | txt2txt with the alias's `ModelBaseName` |
| `img2txt` | img2txt | img2txt | config error |
| `txt2txt`, `txt2img` or their aliases | unchanged | config error | unchanged |

All three are in the supported-models table as Experimental. Extra model files
(the GGML projector above) are ordinary extra `Models[]` keys and download
into the same directory as the main model file. A `.zip` in `AssetsPath` is
extracted in place, so one clip's frames ship as a single zip and the input
JSON references the extracted frame paths.

TTFT covers the decode of the dataset image to the format the EP requested,
the vision encoder and the prefill.

## Input file

Validated against `data/Img2TxtInputSchema.json`. Image and frame paths are
relative to the input JSON's own directory.

```json
{
  "category": "<Category>",
  "model_config": {
    "context_length": 8192,
    "search": { "method": "greedy", "max_length": 256, "stop_on_eos": true },
    "vision": {
      "image_width": 896,
      "image_height": 896,
      "placeholder": "<placeholder emitted by the chat template>",
      "expansion": {
        "prefix": "<optional>",
        "token": "<repeated image token>",
        "suffix": "<optional>"
      },
      "tokens_per_image": { "mode": "fixed", "count": 256 }
    }
  },
  "prompts": [
    { "user": "Describe this image.", "images": ["still_001.png"] },
    {
      "user": "What happens in this clip?",
      "video": { "frames": ["frames_001/000.png", "frames_001/001.png"], "fps": 1.0 }
    }
  ]
}
```

`tokens_per_image` also accepts the grid form for models whose image token
count follows the patch grid:

```json
"tokens_per_image": { "mode": "grid", "patch_size": 14, "merge_size": 2 }
```

Fill the `vision` block from `tools/vlm/dump_hf_inputs.py` output. Images and
frames must already be exactly `image_width` x `image_height`; the harness
does not resample and fails naming the file.

### Prompt style

Most modern templates take `content` as an array of parts and emit the image
placeholder themselves; that is `prompt_style: "content_parts"`, the default.

Some templates take `content` as a plain string and never emit a placeholder:
the tag is expected inline in the user text. Those need
`prompt_style: "inline"`, where the harness writes the tags into the user text
itself. `placeholder` may then carry `{index}`, replaced with the 1-based image
number, and `inline_separator` (default `"\n"`) follows each tag.

```json
"prompt_style": "inline",
"placeholder": "<tag with {index}>",
"expansion": { "token": "<repeated image token>" }
```

`placeholder` and `expansion.token` differ here: the placeholder is the marker
the model's processor recognises in the prompt, while `expansion.token` is the
token the model sees at every image position.

### Video: two recipes

A clip can be fed either way, chosen per prompt with `video.recipe`:

- `"images"` (the default) treats every frame as an independent image part.
- `"video"` uses the model's own video path, which usually reserves a
  different number of tokens per frame and interleaves timestamp text.

`"video"` is reserved: no execution provider encodes frame groups yet, so
datasets use `"images"` until the working group picks a recipe.

The `"video"` recipe needs a `model_config.vision.video` block. Each group of
`frames_per_span` frames contributes `frame_text` followed by
`prefix + token x tokens_per_frame + suffix`; `frame_text` accepts `{mmss}`
and `{seconds}` (or `{seconds:.N}`). Frames sharing a span carry that span
verbatim, so a runtime encoding a group jointly sees one offset and one count.

```json
"video": {
  "placeholder": "<video placeholder>",
  "expansion": { "prefix": "<optional>", "token": "<repeated video token>",
                 "suffix": "<optional>" },
  "tokens_per_frame": { "mode": "grid", "patch_size": 16, "merge_size": 2 },
  "frames_per_span": 2,
  "frame_text": "<{seconds:.1f} seconds>"
}
```

Execution providers must encode frames the way the chosen recipe reserves
tokens for them. A runtime that only encodes frames as independent images
fails the span check under the `"video"` recipe. With `"recipe": "video"` in
the input file, `dump_hf_inputs.py` uses the model's video path.

## Agentic img2txt

With `"IsAgentic": true` in the scenario config and `"agentic": true` in the
input file, the prompts are a replayed agent trace, as in the agentic txt2txt
scenarios: a warm-up entry, then turns of `system` / `user` / `assistant` /
`agent` text. An `assistant` turn may carry a `vlm_tool` (`system`, `user`,
`images` or `video`, `enable_thinking`, `preserve_thinking`): after that turn
the harness runs one img2txt inference, reports its duration as
`Avg VLM Calls Duration` and stores its text in `results.json` as
`VLM Tool Outputs`. The trace replays a fixed observation afterwards, so runs
stay deterministic. A `tool_use` block in an assistant turn runs the usual
`execute` tool, whose time stays in `Avg Tools Duration`. Both count toward
`Avg Expected Duration`.

Text-only agent turns and the warm-up are also run through the VLM provider.
The harness supplies their rendered prompt history even when there are no
images; `vlm_tool` is optional unless the trace needs image observations.

Each agent inference renders and tokenizes the full recorded conversation.
Templates may change earlier turns when later messages are added, for example
by removing historical thinking blocks. Generation-only prefixes are not
replayed as recorded assistant text. Conventional tools execute only the current
recorded assistant reply, not tool calls from earlier conversation history.
Recorded replies are also tokenized for expected-output accounting:
`Avg Expected Duration` is the average expected reply token count multiplied by
the average second-and-later token latency, plus average TTFT, conventional tool
time and nested VLM call time.
The tokenizer's chat template must match the model; this does not make a
Qwen3 tokenizer interchangeable with a Qwen3.6 tokenizer.

## Checking the tokens

Run the harness at DEBUG level and compare its `input_ids:` line for each
prompt against `tools/vlm/dump_hf_inputs.py --model <hf_id> --prompt-json
<input.json> --prompt-index <i>`. They must match exactly, including the
expanded placeholder spans.

# VLM (img2txt) tools

| Script | Purpose |
|---|---|
| `dump_hf_inputs.py` | Prints a model's Hugging Face processor tokens for a prompt, to fill and check the `vision` block |
| `make_video_prompt.py` | Turns a clip into a frames zip plus an input file |

The config and input file format is in `docs/VLM_CONFIG.md`.

## Checking tokens

At DEBUG level, `Logs/img2txt/<ModelBaseName>.log` contains the token array
(`input_ids:`), the image spans and each `Output:`. Compare the tokens with
`tools/vlm/dump_hf_inputs.py --model <HF repo> --prompt-json <prompt file>
--prompt-index <i>`.

## Video

`make_video_prompt.py` turns a clip into a frames zip plus input file; add
both to `InputFilePath` / `AssetsPath`.

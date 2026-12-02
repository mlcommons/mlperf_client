"""Download the Gemma4 E4B QAT checkpoint used by the model-generation flow."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


DEFAULT_REPOSITORY = "google/gemma-4-E4B-it-qat-mobile-transformers"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPOSITORY)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo_id} to {output_dir}")
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(output_dir),
        token=os.environ.get("HF_TOKEN"),
    )


if __name__ == "__main__":
    main()

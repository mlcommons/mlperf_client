#!/usr/bin/env python3
"""Apply a raw unified diff with patch-ng (see requirements.txt).

Run from the repo root: the diff's a/ and b/ paths resolve against the
current directory.
"""
import argparse
import io
import logging
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import NoReturn

import patch_ng  # pyright: ignore[reportMissingTypeStubs]


def fail(message: str) -> NoReturn:
    """Print the error, record it in error.txt, and exit(1)."""
    print(f"ERROR: {message}", file=sys.stderr)
    timestamp = datetime.now(timezone.utc).isoformat()
    Path("error.txt").write_text(f"[{timestamp}] {message}\n", encoding="utf-8")
    sys.exit(1)


def run(args: argparse.Namespace) -> None:
    patch_file = Path(args.patch_text_file)
    if not patch_file.is_file():
        fail(f"patch file not found: {patch_file}")
    diff = patch_file.read_bytes()

    print("=== patch apply (raw) summary ===")
    print(f"diff_bytes: {len(diff)}")

    if args.restore_from:
        shutil.copyfile(args.restore_from, args.target)
        print(f"restored_from: {args.restore_from}")
        print(f"restored_target: {args.target}")

    # Collect patch-ng's warnings so a failure can say why it failed.
    log = io.StringIO()
    logging.basicConfig(stream=log, format="%(message)s")
    patchset = patch_ng.fromstring(diff)
    ok = bool(patchset) and patchset.apply()
    messages = log.getvalue().strip()
    # patch-ng reports an already-applied patch as success; `git apply` does not.
    if not ok or "already patched" in messages:
        fail(f"patch apply failed: {messages or 'could not parse diff'}")
    print("result: patch applied cleanly")

    if args.copy_to:
        Path(args.copy_to).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.target, args.copy_to)
        print(f"copied_to: {args.copy_to}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply a raw unified diff with patch-ng.")
    parser.add_argument("--patch-text-file", required=True, help="File containing a raw unified diff")
    parser.add_argument(
        "--restore-from",
        help="Ground-truth file copied over --target before applying, so the patch always applies cleanly",
    )
    parser.add_argument("--target", help="Working-copy file the patch modifies")
    parser.add_argument(
        "--copy-to", help="After applying, also copy --target here (e.g. tools_sandbox/temp/<file>)"
    )
    args = parser.parse_args()
    if (args.restore_from or args.copy_to) and not args.target:
        parser.error("--restore-from and --copy-to require --target")

    try:
        run(args)
    except Exception as error:  # record unexpected failures in error.txt too
        fail(f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
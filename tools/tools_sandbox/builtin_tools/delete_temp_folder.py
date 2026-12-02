#!/usr/bin/env python3
"""Safely delete a specifically named temp folder."""
import argparse
import shutil
import sys
from pathlib import Path

CONFIRMATION_TOKEN = "DELETE"


def validate_temp_folder(path: Path) -> Path | None:
    """Return the folder to delete, or None if it does not exist."""
    resolved = path.resolve()
    if path.name.lower() != "temp":
        raise ValueError(f"refusing to delete directory not named 'temp': {path}")
    if not path.exists() and not path.is_symlink():
        return None
    if not resolved.is_dir():
        raise ValueError(f"not a directory: {path}")
    if path.is_symlink():
        raise ValueError(f"refusing to recursively delete a symbolic link: {path}")
    if resolved == Path(resolved.anchor):
        raise ValueError(f"refusing to delete filesystem root: {resolved}")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely delete a temp folder.")
    parser.add_argument("--input", required=True, help="Path to a folder named temp")
    parser.add_argument("--confirm", help=f"Use --confirm {CONFIRMATION_TOKEN} to perform the deletion")
    args = parser.parse_args()

    try:
        temp_path = validate_temp_folder(Path(args.input))
        if temp_path is None:
            print("=== Temp folder cleanup ===")
            print(f"target: {Path(args.input).resolve()}")
            print("exists: False")
            print("deleted: False (nothing to delete)")
            return
        children = list(temp_path.rglob("*"))
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
    directory_count = sum(child.is_dir() for child in children)

    print("=== Temp folder cleanup ===")
    print(f"target: {temp_path}")
    print(f"files: {len(children) - directory_count}")
    print(f"subdirectories: {directory_count}")

    if args.confirm != CONFIRMATION_TOKEN:
        print("dry_run: True")
        print(f"To delete, rerun with --confirm {CONFIRMATION_TOKEN}")
        return

    try:
        shutil.rmtree(temp_path)
    except OSError as error:
        print(f"ERROR: failed to delete {temp_path}: {error}", file=sys.stderr)
        sys.exit(1)

    print("dry_run: False")
    print("deleted: True")


if __name__ == "__main__":
    main()
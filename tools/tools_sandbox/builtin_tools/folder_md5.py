#!/usr/bin/env python3
"""Compute MD5 checksums for every file in a folder and verify them against an md5sum manifest."""
import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAX_LISTED = 20


def md5_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()


def hash_folder(folder: Path, skip: Path | None = None) -> dict[str, str]:
    """Return {relative/posix/path: md5} for every file under `folder`, sorted by path."""
    files = [p for p in folder.rglob("*") if p.is_file() and (skip is None or p.resolve() != skip.resolve())]
    # hashlib releases the GIL while hashing, so threads hash several files in parallel.
    with ThreadPoolExecutor() as pool:
        digests = pool.map(md5_file, files)
    return dict(sorted((p.relative_to(folder).as_posix(), d) for p, d in zip(files, digests)))


def manifest_text(digests: dict[str, str]) -> str:
    return "".join(f"{digest}  {name}\n" for name, digest in digests.items())


def read_manifest(path: Path) -> dict[str, str]:
    expected = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[name.removeprefix("*")] = digest.lower()
    return expected


def print_names(label: str, names: list[str]) -> None:
    print(f"{label}: {len(names)}")
    for name in names[:MAX_LISTED]:
        print(f"  {name}")
    if len(names) > MAX_LISTED:
        print(f"  ... {len(names) - MAX_LISTED} more")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute or verify MD5 checksums of every file in a folder.")
    parser.add_argument("--input", required=True, type=Path, help="Folder to checksum")
    parser.add_argument("--manifest", type=Path, help="md5sum-format manifest to verify against (or to create with --write)")
    parser.add_argument("--write", action="store_true", help="Write the manifest instead of verifying it")
    args = parser.parse_args()
    if args.write and not args.manifest:
        parser.error("--write requires --manifest")

    print("=== Folder MD5 summary ===")
    print(f"input: {args.input}")
    print(f"manifest: {args.manifest}")
    print(f"mode: {'write' if args.write else 'verify' if args.manifest else 'compute'}")

    try:
        if not args.input.is_dir():
            raise ValueError(f"input folder not found: {args.input}")
        actual = hash_folder(args.input, skip=args.manifest)
        if args.write:
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text(manifest_text(actual), encoding="utf-8", newline="\n")
        expected = read_manifest(args.manifest) if args.manifest and not args.write else None
    except (OSError, UnicodeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"files_hashed: {len(actual)}")
    print(f"folder_md5: {hashlib.md5(manifest_text(actual).encode(), usedforsecurity=False).hexdigest()}")
    if expected is None:
        return

    mismatched = [name for name in expected if name in actual and actual[name] != expected[name]]
    missing = [name for name in expected if name not in actual]
    extra = [name for name in actual if name not in expected]
    print(f"matched: {len(expected) - len(mismatched) - len(missing)}")
    print_names("mismatched", mismatched)
    print_names("missing", missing)
    print_names("extra", extra)
    if mismatched or missing or extra:
        print(f"ERROR: {args.input} does not match {args.manifest}", file=sys.stderr)
        sys.exit(1)
    print("status: OK")


if __name__ == "__main__":
    main()

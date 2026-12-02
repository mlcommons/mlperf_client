#!/usr/bin/env python3
"""Zip a folder into a .zip archive, or unzip an archive into a folder (stdlib zipfile)."""
import argparse
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile


def zip_folder(folder: Path, archive: Path, level: int) -> tuple[int, int]:
    if not folder.is_dir():
        raise ValueError(f"input folder not found: {folder}")
    folder = folder.resolve()
    # Collect entries before creating the archive so it never includes itself.
    paths = sorted(p for p in folder.rglob("*") if p.resolve() != archive.resolve())
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=level) as zf:
        # Store paths relative to the folder's parent so the archive keeps a top-level folder.
        zf.write(folder, folder.name)
        for path in paths:
            zf.write(path, path.relative_to(folder.parent))
    files = [p for p in paths if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def unzip_archive(archive: Path, folder: Path) -> tuple[int, int, list[str]]:
    if not archive.is_file():
        raise ValueError(f"input archive not found: {archive}")
    folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zf:
        # extractall rejects absolute paths and ".." components; CRCs are checked while reading.
        zf.extractall(folder)
        files = [info for info in zf.infolist() if not info.is_dir()]
        top_level = sorted({info.filename.split("/", 1)[0] for info in zf.infolist()})
    return len(files), sum(info.file_size for info in files), top_level


def main() -> None:
    parser = argparse.ArgumentParser(description="Zip a folder or unzip a .zip archive.")
    parser.add_argument("--mode", required=True, choices=["zip", "unzip"], help="zip a folder or unzip an archive")
    parser.add_argument("--input", required=True, type=Path, help="Folder to zip, or .zip archive to unzip")
    parser.add_argument("--output", required=True, type=Path, help="Output .zip path, or destination folder")
    parser.add_argument("--level", type=int, default=6, choices=range(10), metavar="0-9",
                        help="Deflate compression level for --mode zip (default: 6)")
    args = parser.parse_args()
    archive = args.output if args.mode == "zip" else args.input
    if archive.suffix.lower() != ".zip":
        parser.error(f"--{'output' if args.mode == 'zip' else 'input'} must use the .zip extension")

    print("=== Zip folder summary ===")
    print(f"mode: {args.mode}")
    print(f"input: {args.input}")
    print(f"output: {args.output}")

    try:
        if args.mode == "zip":
            file_count, total_bytes = zip_folder(args.input, args.output, args.level)
        else:
            file_count, total_bytes, top_level = unzip_archive(args.input, args.output)
            print(f"top_level_entries: {', '.join(top_level)}")
    except (OSError, ValueError, BadZipFile) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    print(f"files: {file_count}")
    print(f"uncompressed_bytes: {total_bytes}")
    if args.mode == "zip":
        print(f"archive_bytes: {args.output.stat().st_size}")


if __name__ == "__main__":
    main()

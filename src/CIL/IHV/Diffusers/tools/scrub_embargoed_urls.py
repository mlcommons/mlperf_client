"""Remove links to embargoed-country domains from a bundled Python env.

App Store review rejects binaries that contain such links (Guideline 5).
Text files are rewritten in place; a hit in a binary file is an error.
With --check nothing is modified and any hit is an error.

Usage: python scrub_embargoed_urls.py [--check] <root> [<root> ...]
"""

import os
import re
import sys

_URL = re.compile(
    rb"(?:https?|ftp)://[A-Za-z0-9.-]*\.(?:ir|kp|sy|cu)"
    rb"(?![A-Za-z0-9-])(?!\.[A-Za-z0-9])"
    rb"(?::\d+)?(?:[/?#][^\s\"'<>)\]\\\x00]*)?",
    re.IGNORECASE,
)
_REPLACEMENT = b"(link removed)"


def scrub(root: str, check: bool) -> int:
    failures = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            path = os.path.join(dirpath, name)
            # .pyc is regenerated from the scrubbed source by compile_env.py.
            if os.path.islink(path) or (not check and name.endswith(".pyc")):
                continue
            with open(path, "rb") as f:
                data = f.read()
            hits = sorted({m.group(0) for m in _URL.finditer(data)})
            if not hits:
                continue
            shown = ", ".join(h.decode("latin-1") for h in hits)
            if check or b"\0" in data:
                print(f"[scrub_embargoed_urls] FOUND {path}: {shown}",
                      file=sys.stderr)
                failures += 1
                continue
            with open(path, "wb") as f:
                f.write(_URL.sub(_REPLACEMENT, data))
            print(f"[scrub_embargoed_urls] scrubbed {path}: {shown}",
                  flush=True)
    return failures


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    check = "--check" in args
    roots = [a for a in args if a != "--check"]
    if not roots:
        print("usage: scrub_embargoed_urls.py [--check] <root> [<root> ...]",
              file=sys.stderr)
        return 2
    return 1 if sum(scrub(root, check) for root in roots) else 0


if __name__ == "__main__":
    raise SystemExit(main())

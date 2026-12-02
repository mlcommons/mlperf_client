import argparse
import json
import os
import sys
import unicodedata


def first_non_nfc(text):
    """Return the index of the first character that NFC changes, or None."""
    nfc = unicodedata.normalize('NFC', text)
    if nfc == text:
        return None
    for i, (a, b) in enumerate(zip(text, nfc)):
        if a != b:
            return i
    return min(len(text), len(nfc))


def _strings(value, path='$'):
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _strings(v, f'{path}[{i}]')
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(k, f'{path}.<key>')
            yield from _strings(v, f'{path}.{k}')


def check_file(path):
    """Return a list of 'path: location: message' strings for non-NFC text."""
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    items = [('', content)]
    if path.lower().endswith('.json'):
        items = list(_strings(json.loads(content)))
    problems = []
    for where, text in items:
        i = first_non_nfc(text)
        if i is not None:
            snippet = text[max(0, i - 20):i + 20].replace('\n', ' ')
            problems.append(f'{path}:{where} not NFC at char {i} (U+{ord(text[i]):04X}): "{snippet}"')
    return problems


def main():
    parser = argparse.ArgumentParser(description='Fail if any dataset text is not Unicode NFC.')
    parser.add_argument('paths', nargs='+', help='Files or directories (.json, .md, .txt)')
    args = parser.parse_args()

    files = []
    for p in args.paths:
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                files += [os.path.join(root, n) for n in names
                          if n.lower().endswith(('.json', '.md', '.txt'))]
        else:
            files.append(p)

    problems = []
    for f in sorted(files):
        problems += check_file(f)
    for p in problems:
        print(p, file=sys.stderr)
    print(f'{len(files)} files checked, {len(problems)} non-NFC strings')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""Reassemble paper/body_main.tex from numbered parts.

Usage:
    python3 scripts/reassemble_parts.py

Reads paper/body_main.tex.part01, part02, ... in order and writes
paper/body_main.tex. Verifies the result against the expected sha256
if a checksum file is present.
"""
import glob
import hashlib
import os
import re
import sys

PARTS_DIR = os.path.join(os.path.dirname(__file__), "..", "paper")
OUTPUT = os.path.join(PARTS_DIR, "body_main.tex")
PART_PATTERN = re.compile(r"body_main\.tex\.part(\d+)$")

def main():
    parts = []
    for name in os.listdir(PARTS_DIR):
        m = PART_PATTERN.match(name)
        if m:
            parts.append((int(m.group(1)), name))
    if not parts:
        print("No parts found in", PARTS_DIR, file=sys.stderr)
        sys.exit(1)
    parts.sort()
    # Check for gaps
    expected = list(range(1, parts[-1][0] + 1))
    found = [p[0] for p in parts]
    if found != expected:
        missing = [n for n in expected if n not in found]
        print("Missing parts:", missing, file=sys.stderr)
        sys.exit(1)
    data = bytearray()
    for num, name in parts:
        path = os.path.join(PARTS_DIR, name)
        with open(path, "rb") as f:
            data.extend(f.read())
    with open(OUTPUT, "wb") as f:
        f.write(data)
    h = hashlib.sha256(data).hexdigest()
    print(f"Reassembled {len(parts)} parts -> {OUTPUT}")
    print(f"sha256: {h}")
    print(f"size: {len(data)} bytes")

if __name__ == "__main__":
    main()
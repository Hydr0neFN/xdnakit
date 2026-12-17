#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""prepare_ocr.py OUT_DIR: get the public PP-OCRv6 small detection and recognition models and check them.

Downloads PP-OCRv6_det_small.onnx and PP-OCRv6_rec_small.onnx (the ONNX export of the PaddleOCR PP-OCRv6 models, as published by
the RapidOCR project, release v3.10.0, ModelScope) into OUT_DIR and verifies the SHA-256 of both files (stdlib only). Files that
are already there and match are not downloaded again. `python -m server --ocr-dir OUT_DIR` serves them. The recognition model also
holds the character table, so there is no separate dictionary file.
The weights are not part of this repository: they are Apache-2.0 (see NOTICE) but stay local.
"""
import hashlib
import os
import sys
import urllib.request

BASE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6"
FILES = {   # name -> (path below BASE, sha256)
    "PP-OCRv6_det_small.onnx": ("det", "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f"),
    "PP-OCRv6_rec_small.onnx": ("rec", "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(out):
    os.makedirs(out, exist_ok=True)
    for name, (sub, want) in FILES.items():
        p = os.path.join(out, name)
        if os.path.exists(p) and sha256(p) == want:
            print(f"ok      {name}")
            continue
        print(f"get     {name}")
        with urllib.request.urlopen(f"{BASE}/{sub}/{name}", timeout=60) as r, open(p + ".part", "wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
        got = sha256(p + ".part")
        if got != want:
            sys.exit(f"{name}: sha256 {got}, expected {want}; the partial file stays as {p}.part")
        os.replace(p + ".part", p)
        print(f"ok      {name}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    fetch(os.path.abspath(sys.argv[1]))

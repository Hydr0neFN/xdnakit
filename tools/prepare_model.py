#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""prepare_model.py OUT_DIR [--convert]: get the public docling-layout-heron model and check it.

  1. Downloads config.json, preprocessor_config.json and model.safetensors of docling-project/docling-layout-heron at the
     pinned revision from huggingface.co into OUT_DIR/model/ and verifies the SHA-256 of every file (stdlib only).
     Files that are already there and match are not downloaded again.
  2. --convert (needs torch + transformers): runs tools/import_heron.py, which folds BatchNorm into the convolutions and
     writes the NPU weight file OUT_DIR/engine/{folded.npz, bb640.json, bb640_weights.bin}.
The weights are not part of this repository: the model is Apache-2.0 (see NOTICE) but its derived files stay local.
"""
import hashlib
import os
import subprocess
import sys
import urllib.request

REPO, REV = "docling-project/docling-layout-heron", "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
FILES = {   # name -> sha256 of the file at REV
    "config.json": "fdea30805ce2f5666b147fca941dcdd27ad468e27d6ed21902207d3da056a97d",
    "preprocessor_config.json": "cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1",
    "model.safetensors": "00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(out):
    os.makedirs(out, exist_ok=True)
    for name, want in FILES.items():
        p = os.path.join(out, name)
        if os.path.exists(p) and sha256(p) == want:
            print(f"ok      {name}")
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"
        print(f"get     {name}")
        with urllib.request.urlopen(url, timeout=60) as r, open(p + ".part", "wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
        got = sha256(p + ".part")
        if got != want:
            sys.exit(f"{name}: sha256 {got}, expected {want}; the partial file stays as {p}.part")
        os.replace(p + ".part", p)
        print(f"ok      {name}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1 or set(sys.argv[1:]) - set(args) - {"--convert"}:
        sys.exit(__doc__)
    out = os.path.abspath(args[0])
    fetch(os.path.join(out, "model"))
    if "--convert" in sys.argv:
        here = os.path.dirname(os.path.abspath(__file__))
        os.makedirs(os.path.join(out, "engine"), exist_ok=True)
        subprocess.run([sys.executable, os.path.join(here, "import_heron.py"), os.path.join(out, "model"),
                        os.path.join(out, "engine")], check=True)
        w = os.path.join(out, "engine", "bb640_weights.bin")
        print(f"weights {w} sha256 {sha256(w)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pack the built programs and the converted weights into the artifact directory that whisper_encoder.py reads.

    python3 examples/whisper-encoder/make_artifact.py --build build --weights work/whisper/weights --out work/whisper/artifact

Inputs: $BUILD/whisper_encoder/{lnq,ln,rqo,qkv,fc1,fc2x,e3f}/ (build.py) and WEIGHTS/{x1.bin,x2.bin,frontend.npz} (prepare_weights.py).
Output: manifest.json (sizes, offsets, file names, sha256), the xclbins and instruction streams, the weights.
The xclbins and weights are build outputs and are not in git.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(os.path.dirname(HERE)), os.path.join(HERE, "programs")]
import t0f_two_prog as TP                # noqa: E402
from design.tile import W_BYTES          # noqa: E402

N_LAYER = 32
FILES = {    # manifest key -> (source: <build name>/<file>, name in the artifact)
    "lnq_xclbin": ("lnq/final.xclbin", "lnq.xclbin"),
    "ln_insts": ("ln/insts.bin", "ln_insts.bin"),
    "rqo_insts": ("rqo/insts.bin", "rqo_insts.bin"),
    "x_xclbin": ("qkv/final.xclbin", "x.xclbin"),
    "qkv_insts": ("qkv/insts.bin", "qkv_insts.bin"),
    "fc1_insts": ("fc1/insts.bin", "fc1_insts.bin"),
    "fc2_insts": ("fc2x/insts.bin", "fc2_insts.bin"),         # FC2 inside context X (fc2_in_x.py); the xclbin of the fc2 build is not part of the artifact
    "e3f_xclbin": ("e3f/final.xclbin", "e3f.xclbin"),
    "e3f_insts": ("e3f/insts.bin", "e3f_insts.bin"),
}
WEIGHT_FILES = {"x1": "x1.bin", "x2": "x2.bin", "frontend": "frontend.npz"}


def make_manifest():
    """sizes and offsets of the host buffers; they come from the program generators (no files needed)"""
    l1, l2 = TP.Lay1(), TP.Lay2(20)
    return {
        "L": 1536, "NV": 1500, "D": 1280, "NH": 20, "DH": 64, "QROW": TP.QROW, "MAT": TP.MAT, "W_BYTES": W_BYTES, "n_layer": N_LAYER,
        "l1": dict(xsz=l1.xsz, dsz=l1.dsz, X=l1.X, Q=l1.Q, XN=l1.XN),
        "l2": dict(xsz=l2.xsz, dsz=l2.dsz, X=l2.X, O=l2.O, X2=l2.X2, xrq=l2.xrq),
        "null_off": 0, "null_tiles": 3,        # 3 zeroed weight tiles at x2 bytes [0, 3 * W_BYTES): no-op steps of the FC2 program
        # layout of the buffers of the earlier E3d attention (K/V and Q in, O out per column); used only by chk_layout.py
        "e3d_ref": {"heads": [5, 5, 5, 5], "sz": {"x": 7925760, "w": 3932160, "y": 3932160}, "QT": 4096,
                    "off": [[0, 0, 0], [1981440, 983040, 983040], [3962880, 1966080, 1966080], [5944320, 2949120, 2949120]]},
    }


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default="build", help="build directory of build.py (default build)")
    ap.add_argument("--weights", required=True, help="output directory of prepare_weights.py")
    ap.add_argument("--out", required=True, help="artifact directory to write")
    a = ap.parse_args()
    m = make_manifest()
    bdir = os.path.join(a.build, "whisper_encoder")
    need = [os.path.join(bdir, s) for s, _ in FILES.values()] + [os.path.join(a.weights, n) for n in WEIGHT_FILES.values()]
    miss = [p for p in need if not os.path.isfile(p)]
    if miss:
        sys.exit("missing: " + ", ".join(miss) + "\nrun build.py (all names) and prepare_weights.py first")
    for key, nlay in (("x1", m["l1"]["xsz"]), ("x2", m["l2"]["xsz"] - m["l2"]["xrq"])):
        got, want = os.path.getsize(os.path.join(a.weights, WEIGHT_FILES[key])), N_LAYER * nlay
        if got != want:
            sys.exit(f"{WEIGHT_FILES[key]}: {got} bytes, expected {want} (the weights do not match the programs)")
    os.makedirs(a.out, exist_ok=True)
    files = {}
    for key, (src, name) in FILES.items():
        shutil.copyfile(os.path.join(bdir, src), os.path.join(a.out, name))
        files[key] = name
    for key, name in WEIGHT_FILES.items():
        if os.path.abspath(a.weights) != os.path.abspath(a.out):
            shutil.copyfile(os.path.join(a.weights, name), os.path.join(a.out, name))
        files[key] = name
    m["files"] = files
    m["sha256"] = {n: sha256(os.path.join(a.out, n)) for n in sorted(files.values())}
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(m, f, indent=1)
    print("artifact", a.out, "contexts 3 (A, X, E)")


if __name__ == "__main__":
    main()

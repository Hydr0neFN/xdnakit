#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""build_ocr.py MODEL_DIR OUT_DIR [--build BUILD] [--no-designs]: build the NPU recognition artifacts of the PP-OCRv6 small rec model.

  MODEL_DIR  from tools/prepare_ocr.py (PP-OCRv6_rec_small.onnx; its sha256 is checked)
  OUT_DIR    result: manifest.json, SHA256SUMS, final.xclbin, insts/, weights.bin, parts/*.onnx, ocr_pack.so (+ .c)   (model-derived: never commit)
Use it with:  python -m server --ocr-dir MODEL_DIR --ocr-artifacts OUT_DIR

Needs: python3 + numpy + onnx (pip install onnx), cc with AVX-512 (the pack library), docker and the toolchain image (docker/Dockerfile,
IMG=npucnn:pub; docs/toolchain.md). Steps (re-run safe: built designs are kept, delete build/<name> to rebuild one):
  1. host:      split the rec model into the host parts (stem, D1..D13, tail), take the weights of the 13 flat 1x1 segments, build ocr_pack.so
  2. container: write the 25 design graphs, build the 25 designs (kernel + xclbin + instruction stream), about 25 builds of 1-3 minutes each
  3. container: pack weights.bin (one weight block per design and segment), copy the instruction streams, write manifest + SHA256SUMS

The 25 designs (5 segment shapes x 5 bucket sizes K = 92, 130, 182, 256, 358 rows) run on ONE xclbin: the xclbin holds the array program
(the core ELFs and the static routing, the same for every design); the design only changes the instruction stream (DMA descriptors,
tile loops, buffer offsets), which the runtime sends per run. The 25 final.xclbin files differ only in the UUIDs (about 70 of 157823 bytes
in the lab build). Step 3 checks this on your own builds (same size, at most 128 different bytes) and stops if it is not true.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
LADDER = [92, 130, 182, 256, 358]
SHAPES = ["s96", "a96", "b192", "c384", "s384"]
MAX_XCLBIN_DIFF = 128


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def names():
    from ocr.o3d import dname
    return [dname(sh, K) for K in LADDER for sh in SHAPES]


def host_step(model_dir, out):
    import numpy as np
    from prepare_ocr import FILES
    from ocr import rec_import
    rec = os.path.join(model_dir, "PP-OCRv6_rec_small.onnx")
    if sha(rec) != FILES["PP-OCRv6_rec_small.onnx"][1]:
        sys.exit(f"{rec}: sha256 differs from the pinned model (tools/prepare_ocr.py)")
    os.makedirs(out, exist_ok=True)
    print("parts:", " ".join(rec_import.split_parts(rec, os.path.join(out, "parts"))))
    wt = rec_import.seg_weights(rec)
    np.savez(os.path.join(out, "weights.npz"), **{f"{k}{j}.{x}": a for j, s in enumerate(wt) for k in ("up", "dn") for x, a in zip("wb", s[k])})
    shutil.copyfile(os.path.join(ROOT, "runtime", "ocr_pack.c"), os.path.join(out, "ocr_pack.c"))
    subprocess.run(["cc", "-O3", "-mavx512f", "-mavx512bw", "-mavx512vl", "-shared", "-fPIC", "-pthread", "-o", os.path.join(out, "ocr_pack.so"),
                    os.path.join(out, "ocr_pack.c")], check=True)


def dk(out, build, *cmd):
    env = dict(os.environ, BUILD=build, IMG=os.environ.get("IMG", "npucnn:pub"), CAP="6g", NICE="10", DKX=f"-v {os.path.abspath(out)}:/art")
    return subprocess.run([os.path.join(HERE, "dk.sh"), *cmd], env=env).returncode


def design_step(out, build):
    todo = [n for n in names() if not os.path.exists(os.path.join(ROOT, build, n, "final.xclbin")) or not os.path.exists(os.path.join(ROOT, build, n, "insts.bin"))]
    print(f"designs: {len(names()) - len(todo)} built, {len(todo)} to build")
    for n in todo:
        if dk(out, build, "python3", "ocr/o3d.py", "write", n) or dk(out, build, "python3", "ocr/ocrx.py", n):
            sys.exit(f"design {n} failed (log above)")
        print("built", n, flush=True)
    if dk(out, build, "python3", "tools/build_ocr.py", "--pack", "/art", build):
        sys.exit("pack failed (log above)")


def pack(art, build):
    """runs in the container (numpy + the engine): weights.bin, insts/, final.xclbin, manifest.json, SHA256SUMS"""
    import numpy as np
    from ocr import ocrx, o3d
    ocrx.install()
    from design import graph as G
    os.makedirs(art + "/insts", exist_ok=True)
    z = np.load(art + "/weights.npz"); o3d.fast_bits()
    designs, off, amax, ymax, ref = [], 0, 0, 0, None
    wf = open(art + "/weights.bin", "wb")
    for K in LADDER:
        for sh in SHAPES:
            name = o3d.dname(sh, K); sh_, H, pcx, pct, cols = o3d.parse(name); cx, px_, ct, pt_, cy, py_ = o3d.dims(sh, pcx, pct)
            g = G.load(name); tens, passes, sizes = G.plan(g); xt, yt = tens["x"], tens["y"]
            assert xt.halo == 0 and yt.halo == 0 and xt.cp == px_ and yt.cp == py_ and xt.off % 64 == 0 and yt.off % 64 == 0
            amax, ymax = max(amax, sizes["a"]), max(ymax, sizes["y"])
            xb = f"{ROOT}/{build}/{name}/final.xclbin"
            if ref is None:
                ref = (name, open(xb, "rb").read())
            else:                                    # the one-xclbin claim, checked on every design
                b = open(xb, "rb").read()
                if len(b) != len(ref[1]) or sum(p != q for p, q in zip(b, ref[1])) > MAX_XCLBIN_DIFF:
                    sys.exit(f"{name}: final.xclbin is not the same array program as {ref[0]}: the designs cannot share one xclbin")
            shutil.copyfile(f"{ROOT}/{build}/{name}/insts.bin", f"{art}/insts/{name}.bin")
            segs = {}
            for j in [j for j in range(13) if o3d.SEGSHAPE[j] == sh]:
                wt = {k: (z[f"{k}{j}.w"], z[f"{k}{j}.b"]) for k in ("up", "dn")}
                P = o3d.params(g, wt); w = np.concatenate([G.pass_weights(p, P[p.layer]) for p in passes]).view(np.int8)
                assert w.size == sizes["w"], (name, w.size, sizes["w"])
                wf.write(w.tobytes()); segs[str(j)] = off; off += w.size
            designs.append(dict(name=name, shape=sh, K=K, H=H, px=px_, py=py_, cap=H * 256, x=dict(off=xt.off, bytes=xt.bytes), y=dict(off=yt.off, bytes=yt.bytes),
                                w_size=int(sizes["w"]), insts=f"insts/{name}.bin", seg_w=segs))
            print("design", name, flush=True)
    wf.close()
    first = o3d.dname("b192", LADDER[0])           # the lab flow ships the xclbin of the smallest b192 design; any one of them works (see the docstring)
    shutil.copyfile(f"{ROOT}/{build}/{first}/final.xclbin", art + "/final.xclbin")
    m = dict(version=1, model="PP-OCRv6_rec_small", ladder=LADDER, segshape=o3d.SEGSHAPE, xclbin="final.xclbin", weights="weights.bin", conv="ocr_pack.so",
             arena=dict(a=int(amax), y=int(ymax)), designs=designs)
    json.dump(m, open(art + "/manifest.json", "w"), indent=1)
    skip = ("manifest.json", "SHA256SUMS", "weights.npz")
    files = sorted(os.path.relpath(os.path.join(d, f), art) for d, _, fs in os.walk(art) for f in fs if f not in skip)
    m["files"] = {f: sha(f"{art}/{f}") for f in files}; json.dump(m, open(art + "/manifest.json", "w"), indent=1)
    open(art + "/SHA256SUMS", "w").write("".join(f"{h}  {f}\n" for f, h in m["files"].items()) + f"{sha(art + '/manifest.json')}  manifest.json\n")
    print("ARTIFACT", len(designs), "designs", len(files), "files, weights", off, "B, arena", amax, ymax, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--pack"]:
        pack(a[1], a[2])
    else:
        build = "build"
        if "--build" in a:
            i = a.index("--build"); build = a[i + 1]; del a[i:i + 2]
        steps = "--no-designs" not in a; a = [x for x in a if not x.startswith("--")]
        if len(a) != 2:
            sys.exit(__doc__)
        host_step(*a)
        if steps:
            design_step(a[1], build)

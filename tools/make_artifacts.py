#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""make_artifacts.py --build BUILD_DIR --weights bb640_weights.bin --out DIR [--graph bb640__dl] [--runs 1]

Collects what runtime/npu_backbone.py loads: manifest.json, final.xclbin, insts_g<i>of<runs>.bin, the weight file and
SHA256SUMS. BUILD_DIR = the output of build.sh (design/build.py): BUILD_DIR/<graph>_g<i>of<runs>/{final.xclbin,insts.bin}
(build the designs first: `tools/dk.sh python3 design/build.py bb640__dl_g0of1`). The weight file comes from
tools/prepare_model.py --convert. Needs numpy only; the graph is planned here to get the tensor offsets."""
import argparse
import hashlib
import json
import os
import shutil
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from design import graph as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--graph", default="bb640__dl")
    ap.add_argument("--runs", type=int, default=1)
    a = ap.parse_args()
    gn, runs = a.graph, a.runs
    base = gn.split("__")[0]
    nm = lambda i: f"{gn}_g{i}of{runs}" if "__" in gn else f"{gn}__g{i}of{runs}"
    g = G.load(nm(0))
    t, passes, sizes = G.plan(g)
    keep = {n: {k: (getattr(t[n], k) if isinstance(getattr(t[n], k), str) else int(getattr(t[n], k)))
                for k in ("off", "bytes", "sh", "sw", "c", "cp", "planes", "halo", "h", "w", "bo")}
            for n in ("img", "s3", "s4", "s5")}
    wsize = os.path.getsize(a.weights)
    if wsize != int(sizes["w"]):
        sys.exit(f"{a.weights} is {wsize} bytes, the graph {nm(0)} wants {sizes['w']}: weights and engine version differ")
    m = {"graph": nm(0), "runs": runs, "passes": len(passes), "sizes": {k: int(v) for k, v in sizes.items()},
         "tensors": keep, "insts": [f"insts_g{i}of{runs}.bin" for i in range(runs)], "xclbin": "final.xclbin",
         "weights": f"{base}_weights.bin", "input": [1, 3, 640, 640],
         "outputs": {"s3": [1, 512, 80, 80], "s4": [1, 1024, 40, 40], "s5": [1, 2048, 20, 20]}}
    os.makedirs(a.out, exist_ok=True)
    shutil.copy(os.path.join(a.build, nm(0), "final.xclbin"), os.path.join(a.out, "final.xclbin"))
    for i in range(runs):
        shutil.copy(os.path.join(a.build, nm(i), "insts.bin"), os.path.join(a.out, f"insts_g{i}of{runs}.bin"))
    shutil.copy(a.weights, os.path.join(a.out, m["weights"]))
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(m, f, indent=1)
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as f:
        for n in sorted(os.listdir(a.out)):
            if n != "SHA256SUMS":
                f.write(hashlib.sha256(open(os.path.join(a.out, n), "rb").read()).hexdigest() + "  " + n + "\n")
    print(json.dumps({k: m[k] for k in ("graph", "runs", "passes", "sizes")}))


if __name__ == "__main__":
    main()

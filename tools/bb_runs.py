#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""bb_runs.py N [--eng DIR] [--graph bb640|bb640x4]: the whole backbone as N runs (bb640__g<i>of<N>): median ms of 20 sequences, and a hash of
the output BO and the kept tensors (equal for every N: the same passes). Zero arena + weights: NPU only, no torch."""
import hashlib, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT]
from design import graph as G             # noqa: E402
from runtime.xrt_runner import Runner     # noqa: E402
n = int(sys.argv[1]); eng = sys.argv[sys.argv.index("--eng") + 1] if "--eng" in sys.argv else "models/heron"
gn = sys.argv[sys.argv.index("--graph") + 1] if "--graph" in sys.argv else "bb640"            # Ph2c
BD = f"{ROOT}/{os.environ.get('BUILD', 'build150')}"
nm = lambda i: f"{gn}_g{i}of{n}" if "__" in gn else f"{gn}__g{i}of{n}"                   # Ph2c: gn may carry variants
g = G.load(nm(0)); t, p, sz = G.plan(g)
r = Runner(f"{BD}/{nm(0)}/final.xclbin", timeout_ms=20000)
ins = [r.insts(f"{BD}/{nm(i)}/insts.bin") for i in range(n)]
ba, bw, by = r.bo(sz["a"], 0), r.bo(sz["w"], 1), r.bo(sz["y"], 2)
r.write(bw, np.fromfile(f"{eng}/{gn.split('__')[0]}_weights.bin", np.uint8)); r.write(ba, np.zeros(sz["a"], np.uint8)); r.write(by, np.zeros(sz["y"], np.uint8))
ts = []
for k in range(23):
    d = sum(r.run(q, ba, bw, by) for q in ins)
    if k >= 3: ts.append(d)
a = r.read(ba, sz["a"]); y = r.read(by, sz["y"]); h = hashlib.sha256(y.tobytes())
for m in g["keep"]: h.update(a[t[m].off:t[m].off + t[m].bytes].tobytes())
print(json.dumps(dict(graph=gn, passes=len(p), runs=n, insts_bytes=[os.path.getsize(f"{BD}/{nm(i)}/insts.bin") for i in range(n)],
                      ms=round(1e3 * float(np.median(ts)), 2), ms_min=round(1e3 * min(ts), 2), out_sha=h.hexdigest()[:16])))
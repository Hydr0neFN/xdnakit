#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""mk_weights.py GRAPH MODEL_DIR [OUT]: the weight BO of an engine graph (e.g. bb640) from MODEL_DIR/folded.npz
(tools/import_heron.py), no torch needed (Ph2c: the planner changed, the folded weights did not). OUT default
MODEL_DIR/<graph>_weights.bin."""
import json, os, sys
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from design import backbone as B, graph as G   # noqa: E402

name, mdir = sys.argv[1], sys.argv[2]; out = sys.argv[3] if len(sys.argv) > 3 else f"{mdir}/{name}_weights.bin"
z = np.load(f"{mdir}/folded.npz"); conv = {k[:-2]: (z[k], z[k[:-2] + "_b"]) for k in z.files if k.endswith("_w")}
g = G.load(name); t, passes, sizes = G.plan(g)
P = B.layer_params(g, conv)
w = np.concatenate([G.pass_weights(s, P[s.layer]) for s in passes]).view(np.uint8)
assert w.size == sizes["w"]
w.tofile(out)
print(json.dumps(dict(graph=name, passes=len(passes), weight_bo=int(w.size), arena=int(sizes["a"]), out=int(sizes["y"]), file=out)))

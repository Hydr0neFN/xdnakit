#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""One run at a time of a layer design, with the state, time and wrong values of each run. Usage: diag_runs.py NAME [runs]

For a design that may hang (docs/dma-rules.md): it stops at the first run that does not complete.
"""
import json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT]
from design import pack, tile as T                                       # noqa: E402
from design.conv import PROBES                                           # noqa: E402
from runtime.xrt_runner import Hang, Runner                              # noqa: E402

name, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
s = PROBES[name]; d = f"{ROOT}/build/{name}"; r = Runner(d + "/final.xclbin"); ins = r.insts(d + "/insts.bin")
bx, bw, by = r.bo(s.x_bytes, 0), r.bo(s.w_bytes, 1), r.bo(s.y_bytes, 2)
x, w, y, _ = pack.test_layer(s, T.RQ_MUL16, "random", False, 0); r.write(bx, x); r.write(bw, w)
tile = s.th * s.v * s.co                                                 # bytes of one row of tiles (tx = 1 here)
for i in range(n):
    r.write(by, np.full(s.y_bytes, 85, np.int8)); t = time.perf_counter()
    try: dt = r.run(ins, bx, bw, by)
    except Hang as e:
        print(json.dumps(dict(run=i, hang=str(e), s=round(time.perf_counter() - t, 3))), flush=True); sys.exit(3)
    row = dict(run=i, ms=round(dt * 1e3, 4))
    for when in ("at_end", "after_50ms"):                                # late DMA writes after the run ended show up later
        if when != "at_end": time.sleep(0.05)
        got = r.read(by, s.y_bytes); bad = (got != y.reshape(-1)).reshape(-1, tile)
        row[when] = dict(wrong=int(bad.sum()), wrong_per_tile_row=bad.sum(1).tolist(), untouched=int((got == 85).sum()))
    print(json.dumps(row), flush=True)

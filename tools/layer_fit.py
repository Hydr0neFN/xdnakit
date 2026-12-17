#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Layer timing table from tests/npu.py results. Usage: layer_fit.py RESULT_DIR [...]

Per layer: median of the run medians over all result dirs for the real layer (13 rounds per column) and its _v16 form
(3 rounds). slope = (t13 - t3) / 10 = time of one round in steady state; empty4 = fixed cost of a run.
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT]
from design.conv import LAYERS, PROBES, small   # noqa: E402
from devices import npu1 as hw                  # noqa: E402

def ms(name):
    v = [json.load(open(p))["ms"] for d in sys.argv[1:] if os.path.exists(p := f"{d}/{name}.json")]
    return float(np.median(v)), len(v)

e4, n4 = ms("empty4"); e1, n1 = ms("empty1")
print(f"fixed cost: empty4 {e4:.4f} ms ({n4} sets), empty1 {e1:.4f} ms ({n1} sets)\n")
print("| Layer | run ms | GOPS run | GOPS minus empty4 | % of 5100 (minus empty4) | round ms measured | round ms predicted | gap | GOPS steady | fill ms |")
print("|---|---|---|---|---|---|---|---|---|---|")
pred = json.load(open(f"{ROOT}/build/kstatic.json"))
for s in LAYERS.values():
    t, n = ms(s.name); t3, _ = ms(s.name + "_v16"); v = PROBES[s.name + "_v16"]
    k = pred; per = (k["k1_first"]["cycles"] + (len(s.steps) - 1) * k["k1_add"]["cycles"] + k["k2_mul16"]["cycles"]) * s.groups
    pr = per / (hw.H_CLOCK_MHZ * 1e3)                                   # ms per round, compute only
    a, w, y = s.ddr(); pr = max(pr, (a + w) / s.rounds / (hw.DDR_READ_1CH_GBS * 1e6), y / s.rounds / (hw.DDR_WRITE_1CH_GBS * 1e6))
    sl = (t - t3) / (s.rounds - v.rounds); g = lambda x: 2 * s.macs / x / 1e6
    fill = t - e4 - s.rounds * sl
    print(f"| {s.name} | {t:.3f} ({n}) | {g(t):.0f} | {g(t - e4):.0f} | {100 * g(t - e4) / hw.INT8_L1_GOPS:.0f} | {sl:.4f} | {pr:.4f} | "
          f"{100 * (sl / pr - 1):+.0f} % | {g(s.rounds * sl):.0f} | {fill:.3f} |")
print("\n| 1 column (3 tiles, 2 rounds) | run ms | minus empty1 |")
print("|---|---|---|")
for s in LAYERS.values():
    t, n = ms(s.name + "_small"); print(f"| {s.name}_small | {t:.4f} ({n}) | {t - e1:.4f} |")

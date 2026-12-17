#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Roofline prediction per layer from the static kernel cycles (build/kstatic.json) and the measured DDR rates.

Compute: per round and core, groups x (k1_first + (steps - 1) k1_add + k2). DDR: each stream on its own shim
channel (one per column), so the 1-channel rates of devices/npu1.py apply. Usage: predict.py [k2 mode]
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT]
from design.conv import LAYERS          # noqa: E402
from devices import npu1 as hw          # noqa: E402

k = json.load(open(f"{ROOT}/build/kstatic.json")); modes = sys.argv[1:] or ["k2_mul16", "k2_fast16"]
print("| layer | GMAC | k2 | compute ms | act read GB/s needed | write GB/s needed | bound | ms | GOPS | % of 5100 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for s in LAYERS.values():
    for m in modes:
        cyc = s.rounds * s.groups * (k["k1_first"]["cycles"] + (len(s.steps) - 1) * k["k1_add"]["cycles"] + k[m]["cycles"])
        tc = cyc / (hw.H_CLOCK_MHZ * 1e6); a, w, y = s.ddr()
        ta, ty = (a + w) / (hw.DDR_READ_1CH_GBS * 1e9), y / (hw.DDR_WRITE_1CH_GBS * 1e9)
        t = max(tc, ta, ty); b = "compute" if t == tc else ("DDR read" if t == ta else "DDR write")
        g = 2 * s.macs / t / 1e9
        print(f"| {s.name} | {s.macs / 1e9:.3f} | {m[3:]} | {tc * 1e3:.3f} | {(a + w) / tc / 1e9:.1f} | {y / tc / 1e9:.1f} | {b} | "
              f"{t * 1e3:.3f} | {g:.0f} | {100 * g / hw.INT8_L1_GOPS:.0f} |")

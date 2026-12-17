#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Kernel cycles from host wall times of the one-core streams (out/core.json, core_t3.json, core_t9.json).

Per run: wall = fixed + groups x group time. Per group of g steps (one output tile), with f = K1 first step,
a = K1 add step (each with its lock and call overhead) and k = K2 with its output lock:
  core (12 groups of 3) and core_t3 (96 groups of 3), variant mac:  slope = f + 2a + k, intercept = fixed
  core_t3 first (3 x first):  3f + k        core_t9 mac (1 first + 8 add):  f + 8a + k
K2 modes: k + (mac_<mode> - mac_mul16) / 96 per output tile. Usage: core_fit.py [out dir] (default out).
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT]
from devices import npu1 as hw          # noqa: E402
from design import tile as T            # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/out"; STAT = sys.argv[2] if len(sys.argv) > 2 else "ms"   # ms = median, p10_ms
J = {n: json.load(open(f"{out}/{n}.json")) for n in ("core", "core_t3", "core_t9")}
ms = lambda n, v: J[n]["timing"][v][STAT]
grp = lambda n: J[n]["outs"]
cyc = lambda t_ms: t_ms * 1e-3 * hw.H_CLOCK_MHZ * 1e6
res = {}
for v in ("mac_mul16", "nomac_mul16"):
    s = (ms("core_t3", v) - ms("core", v)) / (grp("core_t3") - grp("core"))
    res[f"fixed_ms_{v}"] = ms("core", v) - grp("core") * s
fixed = res["fixed_ms_mac_mul16"]
G3 = (ms("core_t3", "mac_mul16") - fixed) / grp("core_t3")
F3 = (ms("core_t3", "first_mul16") - fixed) / grp("core_t3")
G9 = (ms("core_t9", "mac_mul16") - fixed) / grp("core_t9")
a = (G9 - G3) / 6; f = a + (F3 - G3) / 2; k = G3 - f - 2 * a
macs = T.M * T.K * T.N
res.update(fixed_ms=fixed, group3_cycles=cyc(G3), group9_cycles=cyc(G9), k1_add_cycles=cyc(a), k1_first_cycles=cyc(f),
           k2_mul16_cycles=cyc(k), k1_add_mac_per_cycle=macs / cyc(a), k1_tap9_mean_cycles=cyc((f + 8 * a) / 9))
res["k1_add_pct_of_l1_int8"] = 100 * 2 * macs / cyc(a) * hw.CORES * hw.H_CLOCK_MHZ / 1e3 / hw.INT8_L1_GOPS
res["k1_tap9_pct_of_l1_int8"] = 100 * 2 * macs / res["k1_tap9_mean_cycles"] * hw.CORES * hw.H_CLOCK_MHZ / 1e3 / hw.INT8_L1_GOPS
for v in J["core_t3"]["timing"]:
    if v.startswith("mac_") and v != "mac_mul16":
        res[f"k2_{v[4:]}_cycles"] = cyc(k + (ms("core_t3", v) - ms("core_t3", "mac_mul16")) / grp("core_t3"))
for n in ("core_t3", "core_t9"):   # steps without MAC: the DMA + lock time of a step (a MAC step is compute-bound if longer)
    res[f"{n}_nomac_step_cycles"] = cyc((ms(n, "nomac_mul16") - fixed) / J[n]["steps"])
res["spread_pct"] = {f"{n}/{v}": round(100 * (max(t["rep_ms"]) - min(t["rep_ms"])) / t["ms"], 2)
                     for n in J for v, t in J[n]["timing"].items()}
res = {n: (round(x, 4) if isinstance(x, float) else x) for n, x in res.items()}
json.dump(res, open(f"{out}/core_fit{"" if STAT == "ms" else "_" + STAT}.json", "w"), indent=1); print(json.dumps(res, indent=1))

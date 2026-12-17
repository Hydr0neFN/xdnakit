#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""bb_units.py build | time OUT.json [--eng DIR] [--runs N]: per-layer timing of the whole backbone (SPEC M1 roofline).

build: one design per model layer (bb640__u<i>: the passes of that conv or pool, all chunks, planes and bands; same
       arena, weights and xclbin as the full plan), into $BUILD.
time:  NPU only (no torch): weights from DIR/bb640_weights.bin, a zero arena; each unit run REPS times (median), then
       the N-run whole backbone (bb640__g<i>of<N>) the same way. Writes per-layer ms, MACs (real and as computed),
       modelled DDR bytes, GFLOPS, % of the bf16 L1 rate (1612) and the bound by the model.
"""
import json, os, re, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT]
from design import backbone as B, graph as G   # noqa: E402
from devices import npu1 as hw                 # noqa: E402
from design.tile import M                      # noqa: E402

BD = f"{ROOT}/{os.environ.get('BUILD', 'build150')}"
src = lambda layer: re.sub(r"_k\d+$", "", layer)


GN = sys.argv[sys.argv.index("--graph") + 1] if "--graph" in sys.argv else "bb640"   # Ph2c


def units():
    g = G.load(GN); t, p, sz = G.plan(g); u = {}
    for s in p: u.setdefault(src(s.layer), []).append(s)
    return g, t, p, sz, list(u.items())


def ddr(s):
    return s.cols * (s.rounds * 2 * s.rp * s.patch + s.w_bytes + s.tiles * M * (s.co + (s.res.cpb if s.res else 0)))


def main():
    cmd = sys.argv[1]; g, t, p, sz, U = units()
    if cmd == "build":
        from design import build as Bu
        from design.rt import block_design
        for i, (n, ps) in enumerate(U):
            name = f"{GN}__u{i:02d}"; Bu.VARIANT_DESIGNS[name] = lambda ps=ps, name=name: block_design(ps, sz, name)
            Bu.build(name)
        return
    out, nr = sys.argv[2], int(sys.argv[sys.argv.index("--runs") + 1]) if "--runs" in sys.argv else 8
    eng = sys.argv[sys.argv.index("--eng") + 1] if "--eng" in sys.argv else "models/heron"
    from runtime.xrt_runner import Runner
    r = Runner(f"{BD}/{GN}__u00/final.xclbin", timeout_ms=10000)
    ba, bw, by = r.bo(sz["a"], 0), r.bo(sz["w"], 1), r.bo(sz["y"], 2)
    r.write(bw, np.fromfile(f"{eng}/{GN}_weights.bin", np.uint8)); r.write(ba, np.zeros(sz["a"], np.uint8))
    L, _ = B.model(640, sumpool={"v": False, "h": "hilo"}.get(GN[-1], True)); real = {}
    for l in L:
        h = (640 // 2 if l["inp"] == "img" else t[l["inp"]].h); ho = (h + 2 * l["pad"] - l["k"]) // l["s"] + 1
        k, ci = (3, 3) if l["kind"] == "im2col" else (l["k"], l["cin"])
        if l["kind"] == "im2col": ho = 320
        real[l["name"]] = 0 if l["kind"] in B.POOLS else ho * ho * k * k * ci * l["cout"]
    REPS = 30; rows = []
    for i, (n, ps) in enumerate(U):
        ins = r.insts(f"{BD}/{GN}__u{i:02d}/insts.bin")
        for _ in range(3): r.run(ins, ba, bw, by)
        ms = 1e3 * float(np.median([r.run(ins, ba, bw, by) for _ in range(REPS)]))
        cm, db = sum(s.macs for s in ps), sum(ddr(s) for s in ps)
        comp = sum(s.rounds * s.groups * s.nsteps for s in ps) * B.T_STEP * 0.9 * 1e3       # ms at the L1 rate
        rows.append(dict(layer=n, passes=len(ps), ms=round(ms, 3), real_gmac=round(real[n] / 1e9, 3), computed_gmac=round(cm / 1e9, 3),
                         ddr_mb=round(db / 1e6, 2), gflops_real=round(2 * real[n] / ms / 1e6, 1),
                         pct_l1=round(100 * 2 * real[n] / ms / 1e6 / hw.BF16_L1_GFLOPS, 1), l1_ms=round(comp, 3),
                         ddr_ms=round(db / (hw.DDR_READ_GBS * 1e9) * 1e3, 3), fixed_ms=round(len(ps) * B.T_PASS * 1e3, 2)))
        x = rows[-1]; x["bound"] = max((("compute", x["l1_ms"]), ("DDR", x["ddr_ms"]), ("dispatch", x["fixed_ms"])), key=lambda a: a[1])[0]
        print(json.dumps(x), flush=True)
    ins = [r.insts(f"{BD}/{GN}__g{i}of{nr}/insts.bin") for i in range(nr)]
    for _ in range(3): [r.run(q, ba, bw, by) for q in ins]
    tot = [[r.run(q, ba, bw, by) for q in ins] for _ in range(REPS)]
    res = dict(units=rows, whole_ms=round(1e3 * float(np.median([sum(x) for x in tot])), 2),
               group_ms=[round(1e3 * float(np.median([x[i] for x in tot])), 3) for i in range(nr)],
               sum_units_ms=round(sum(x["ms"] for x in rows), 2), real_gmac=round(sum(real.values()) / 1e9, 3),
               computed_gmac=round(sum(s.macs for s in p) / 1e9, 3), passes=len(p), runs=nr)
    res["gflops_real"] = round(2 * res["real_gmac"] / res["whole_ms"] * 1e3, 1); res["pct_l1"] = round(100 * res["gflops_real"] / hw.BF16_L1_GFLOPS, 1)
    json.dump(res, open(out, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "units"}))


if __name__ == "__main__":
    main()
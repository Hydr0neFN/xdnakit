#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""NPU tests and timing. Usage: npu.py RESULT_DIR core | LAYER [...]. Stops at the first hang (exit 3) or wrong value (exit 2).

core*  one core: random step sequences of K1/K2 (all requant modes, residual, ReLU, extreme data), then host timing
       (core = 36 steps, core_t3/core_t9 = 288 steps, 3 or 9 per output; tools/core_fit.py turns them into cycles)
LAYER  a layer of design/conv.py: whole output against the integer reference, then timing
"""
import json, os, resource, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT]
from design import pack, reference as ref, tile as T                     # noqa: E402
from design.build import CORE_MAXPOOL, CORE_OUTS, CORE_PROBES, CORE_STEPS, CORE_T                          # noqa: E402
from design.conv import LAYERS, PROBES, small                                    # noqa: E402
from devices import npu1 as hw                                           # noqa: E402
from runtime.xrt_runner import Hang, Runner                              # noqa: E402

# Timing on the host (no core timer): median wall time of many runs per variant. Every variant has exactly `outs`
# F_LAST flags per run (else the output DMA never completes). Variants: flags per group of steps/outs steps.
RQ = {"shift8": T.RQ_SHIFT8, "mul16": T.RQ_MUL16, "mul32": T.RQ_MUL32, "fast16": T.RQ_FAST16}
CORE_VARIANTS = ["mac_mul16", "first_mul16", "nomac_mul16", "mac_shift8", "mac_mul32", "mac_fast16",
                 "mac_mul16_res", "mac_mul32_res", "mac_fast16_res"]
WARM, RUNS, REPEATS = 20, 300, 3
BUILD = os.environ.get("BUILD", "build")              # build dir: build (mlir-aie 1.3.4) or build150 (1.5.0)


def core_case(g, kind, steps=CORE_STEPS, outs=CORE_OUTS, info=None):
    """Random program for one core: [(A, W tile)] * steps and the `outs` expected tiles."""
    cuts = np.sort(g.choice(np.arange(1, steps), outs - 1, replace=False)); A, W, Y = [], [], []
    lim = {"random": None, "min": (-128, -128), "max": (127, 127), "mixed": (-128, 127), "corners": "c"}[kind]
    def rnd(sh, side):
        if lim is None: return g.integers(-128, 128, sh, np.int8)
        return g.choice(np.array([-128, 127], np.int8), sh) if lim == "c" else np.full(sh, lim[side], np.int8)
    for n, part in enumerate(np.split(np.arange(steps), cuts)):
        rq = int(g.integers(0, 4)); relu = bool(g.integers(0, 2)); res = rq != T.RQ_SHIFT8 and bool(g.integers(0, 2))
        nm = len(part) - (res and len(part) > 1)
        bias = g.integers(-2 ** 20, 2 ** 20, T.N); acc = np.tile(bias, (T.M, 1)).astype(np.int64)
        aw = [(rnd((T.M, T.K), 0), rnd((T.N, T.K), 1), T.K // 8 if n % 3 else int(g.integers(8, 17))) for _ in part]
        for a, w, kb in aw[:nm]: acc = acc + a[:, :8 * kb].astype(np.int64) @ w[:, :8 * kb].T.astype(np.int64)
        assert np.abs(acc).max() < 2 ** 31
        real = 60.0 / (np.abs(acc).std() + 1e3) * np.exp(g.uniform(-2.5, 2.5, T.N)); pre = None
        if rq == T.RQ_FAST16: mult, shift, pre = ref.make_fast16(real, np.abs(acc).max(0) / (4 if n % 2 else 1))
        else: mult, shift = ref.make_mult(real, rq)
        if kind == "random" and n % 4 == 3 and rq != T.RQ_FAST16: shift = np.full(T.N // 8, 1 + n % 3)  # ties, heavy saturation
        rm, rb = g.integers(-2 ** 15, 2 ** 15, T.N), int(g.integers(0, 9))
        for i, (a, w, kb) in enumerate(aw):
            f = (T.F_MAC if i < nm else 0) | (T.F_FIRST if i == 0 else 0) | (T.F_RELU if relu else 0)
            if i == len(part) - 1: f |= T.F_LAST | (T.F_RES if res else 0)
            A.append(a); W.append(T.w_tile(w, f, rq, bias, mult, shift, rm, rb, kb, pre))
        Y.append(ref.requant(acc, rq, mult, shift, aw[-1][0][:, 8 * rb:][:, :T.N] if res else None, rm, relu, pre))
        if info is not None: info.append(dict(acc=acc, res=aw[-1][0][:, 8 * rb:][:, :T.N] if res else None))
    return np.stack(A), np.stack(W), np.stack(Y)


def core_timing_tiles(steps, outs, variant):
    """A, W streams for one timing variant '<mac|first|nomac>_<rq>[_res]': flags of each group of g = steps/outs steps."""
    g = steps // outs; assert g * outs == steps and g >= 2
    form, rq, *res = variant.split("_"); F, Mc, L = T.F_FIRST | T.F_MAC, T.F_MAC, T.F_LAST | (T.F_RES if res else 0)
    flags = {"mac": [F] + [Mc] * (g - 1), "first": [F] * g, "nomac": [0] * g}[form]
    flags = flags[:-1] + [flags[-1] | L]; assert sum(f & T.F_LAST != 0 for f in flags) == 1
    rng = np.random.default_rng(7); A = rng.integers(-128, 128, (steps, T.M, T.K), np.int8)
    w = rng.integers(-128, 128, (T.N, T.K), np.int8); bias = rng.integers(-2 ** 20, 2 ** 20, T.N)
    m, sh, pre = np.full(T.N, 2 ** 14), np.full(T.N // 8, 24), np.full(T.N // 8, 8)
    tiles = [T.w_tile(w, f, RQ[rq], bias, m, sh, m, 0, T.K // 8, pre) for f in flags]
    return A, np.stack([tiles[n % g] for n in range(steps)])


def time_runs(r, ins, bos, n=RUNS):
    for _ in range(WARM): r.run(ins, *bos)
    return [r.run(ins, *bos) for _ in range(n)]


def run_core(out, name="core"):
    """One-core stream: whole-output check against the integer reference, then host timing of every variant."""
    steps, outs = CORE_T.get(name, (CORE_STEPS, CORE_OUTS))
    d = f"{ROOT}/{BUILD}/{name}"; r = Runner(d + "/final.xclbin"); ins = r.insts(d + "/insts.bin")
    bx, bw, by = r.bo(steps * T.A_BYTES, 0), r.bo(steps * T.W_BYTES, 1), r.bo(outs * T.OUT_BYTES, 2)
    row = dict(test=name, steps=steps, outs=outs, values=0, wrong=0, cases={})
    plan = (("random", 40), ("corners", 10), ("min", 3), ("max", 3), ("mixed", 3)) if name == "core" else \
           (("random", 4), ("corners", 2), ("min", 1), ("max", 1), ("mixed", 1))
    for kind, seeds in plan:
        bad = sat = n = 0
        for s in range(seeds):
            A, W, Y = core_case(np.random.default_rng((len(kind), s, steps, outs)), kind, steps, outs)
            r.write(bx, A); r.write(bw, W); r.write(by, np.full(Y.size, 85, np.int8)); r.run(ins, bx, bw, by)
            y = r.read(by, Y.size).reshape(Y.shape); bad += int((y != Y).sum()); n += Y.size; sat += int(((Y == 127) | (Y == -128)).sum())
            if (y != Y).any() and "first_bad" not in row:
                i = np.argwhere(y != Y); row["first_bad"] = dict(kind=kind, seed=s, tiles=sorted(set(i[:, 0].tolist())), at=i[0].tolist(),
                                                                 got=y[tuple(i[0])].item(), want=Y[tuple(i[0])].item())
        row["cases"][kind] = dict(values=n, wrong=bad, saturated=round(sat / n, 4)); row["values"] += n; row["wrong"] += bad
    json.dump(row, open(f"{out}/{name}_correctness.json", "w"), indent=1)    # kept if the timing runs fail
    if row["wrong"] or name in CORE_PROBES or name.startswith("core_rtm"): return row   # probes: data path check only
    data = {v: core_timing_tiles(steps, outs, v) for v in CORE_VARIANTS}; ts = {v: [] for v in CORE_VARIANTS}
    for _ in range(REPEATS):                                                  # interleaved: drift hits every variant alike
        for v, (A, W) in data.items():
            r.write(bx, A); r.write(bw, W); ts[v].append(time_runs(r, ins, (bx, bw, by)))
    q = lambda x, p: round(1e3 * float(np.quantile(np.concatenate(x), p)), 4)
    row["timing"] = {v: dict(ms=q(x, 0.5), rep_ms=[round(1e3 * float(np.median(y)), 4) for y in x], p10_ms=q(x, 0.1),
                             p90_ms=q(x, 0.9), runs=sum(map(len, x))) for v, x in ts.items()}
    return row


def run_maxpool(name="core_maxpool"):
    """Stem max pooling 3x3 s2 on one core (design/pool.py): whole output against maxpool_ref, then host timing."""
    from design import pool
    steps, outs = CORE_MAXPOOL; d = f"{ROOT}/{BUILD}/{name}"; r = Runner(d + "/final.xclbin"); ins = r.insts(d + "/insts.bin")
    bx, bw, by = r.bo(steps * T.A_BYTES, 0), r.bo(steps * T.W_BYTES, 1), r.bo(outs * T.OUT_BYTES, 2)
    row = dict(test=name, steps=steps, outs=outs, values=0, wrong=0, cases={}); g = np.random.default_rng(11)
    shape = (32, 96, T.N)                                                     # -> 16 x 48 x 64 = 12 tiles of 16 x 4
    xs = {"random": g.integers(-128, 128, shape, np.int8), "corners": g.choice(np.array([-128, 127], np.int8), shape),
          "min": np.full(shape, -128, np.int8), "neg": g.integers(-128, 0, shape, np.int8)}
    for kind, x in xs.items():
        for relu in (False, True):
            A, W, Y = pool.maxpool_tiles(x, relu=relu); assert len(A) == steps and len(Y) == outs
            r.write(bx, A); r.write(bw, W); bad = 0
            for _ in range(3):
                r.write(by, np.full(Y.size, 85, np.int8)); r.run(ins, bx, bw, by)
                y = r.read(by, Y.size).reshape(Y.shape); bad += int((y != Y).sum()); row["values"] += Y.size
            row["cases"][kind + ("_relu" if relu else "")] = dict(wrong=bad); row["wrong"] += bad
    if row["wrong"]: return row
    A, W, Y = pool.maxpool_tiles(xs["random"]); r.write(bx, A); r.write(bw, W)
    ts = [time_runs(r, ins, (bx, bw, by)) for _ in range(REPEATS)]
    row.update(ms=round(1e3 * float(np.median(np.concatenate(ts))), 4), rep_ms=[round(1e3 * float(np.median(t)), 4) for t in ts])
    return row


def run_layer(name, secs=1.5):
    s = PROBES[name] if name in PROBES else small(LAYERS[name[:-6]]) if name.endswith("_small") else LAYERS[name]
    d = f"{ROOT}/{BUILD}/{name}"; r = Runner(d + "/final.xclbin"); ins = r.insts(d + "/insts.bin")
    bx, bw, by = r.bo(s.x_bytes, 0), r.bo(s.w_bytes, 1), r.bo(s.y_bytes, 2); row = dict(test=name, values=0, wrong=0, cases={})
    for i, (kind, rq, relu) in enumerate((("random", T.RQ_MUL16, False), ("random", T.RQ_MUL32, True), ("random", T.RQ_SHIFT8, False), ("random", T.RQ_FAST16, True),
                                          ("corners", T.RQ_MUL16, False), ("min", T.RQ_MUL16, False), ("max", T.RQ_MUL32, False))):
        x, w, y, sat = pack.test_layer(s, rq, kind, relu, i); r.write(bx, x); r.write(bw, w)
        for _ in range(3):
            r.write(by, np.full(s.y_bytes, 85, np.int8)); r.run(ins, bx, bw, by); bad = r.read(by, s.y_bytes).reshape(y.shape) != y
            row["wrong"] += int(bad.sum()); row["values"] += y.size
        row["cases"][f"{i}_{kind}_rq{rq}" + ("_relu" if relu else "")] = dict(wrong=int(bad.sum()), saturated=round(sat, 4))
        if bad.any() and "first_bad" not in row: row["first_bad"] = np.argwhere(bad)[0].tolist()
    x, w, y, _ = pack.test_layer(s, T.RQ_MUL16, "random", False, 0); r.write(bx, x); r.write(bw, w)
    for _ in range(WARM): r.run(ins, bx, bw, by)
    cpu = lambda: sum(resource.getrusage(resource.RUSAGE_SELF)[:2]); ts, reps, c0 = [], [], cpu()
    for _ in range(REPEATS):                                                  # each repeat >= RUNS runs and >= secs / REPEATS
        t0, x = time.perf_counter(), []
        while len(x) < RUNS or time.perf_counter() - t0 < secs / REPEATS: x.append(r.run(ins, bx, bw, by))
        ts += x; reps.append(round(1e3 * float(np.median(x)), 4))
    c1 = cpu(); row["wrong_after_timing"] = int((r.read(by, s.y_bytes).reshape(y.shape) != y).sum())
    med, dd = float(np.median(ts)), s.ddr(); gops = 2 * s.macs / med / 1e9; cores = s.cols * hw.CORE_ROWS
    row.update(ms=med * 1e3, rep_ms=reps, ms_min=min(ts) * 1e3, ms_p10=float(np.quantile(ts, 0.1)) * 1e3,
               ms_p90=float(np.quantile(ts, 0.9)) * 1e3, runs=len(ts), gops=gops,
               pct_of_l1_int8=100 * gops / (hw.INT8_L1_GOPS * cores / hw.CORES), mac_per_cycle_core=s.macs / med / (hw.H_CLOCK_MHZ * 1e6) / cores,
               cpu_ms_per_run=(c1 - c0) / len(ts) * 1e3, ddr_act_read=dd[0], ddr_weights=dd[1], ddr_write=dd[2])
    row["wrong"] += row["wrong_after_timing"]
    return row


def run_graph(name, secs=1.5):
    """A graph of graphs/*.json in one run (design/graph.py): whole output against the chained integer reference
    (3 models x 3 runs), then host timing like a layer."""
    from design import graph as G
    g = G.load(name.replace("_x2", "", 1) if name.split("__")[0].endswith("_x2") else name); tens, passes, sizes = G.plan(g)
    d = f"{ROOT}/{BUILD}/{name}"; r = Runner(d + "/final.xclbin"); ins = r.insts(d + "/insts.bin")
    ba, bw, by = r.bo(sizes["a"], 0), r.bo(sizes["w"], 1), r.bo(sizes["y"], 2)
    row = dict(test=name, values=0, wrong=0, cases={}, sizes=sizes,
               passes=[dict(name=s.name, rounds=s.rounds, slots=s.slots, l2=s.l2()[1], macs=s.macs, w_bytes=s.w_bytes) for s in passes])
    for i, kind in enumerate(("random", "random", "corners")):
        val, params = G.test_model(g, i, kind); a, w, want = G.host_buffers(g, tens, passes, sizes, val, params)
        r.write(ba, a); r.write(bw, w); bad = 0
        for _ in range(3):
            r.write(by, np.full(sizes["y"], 85, np.int8)); r.run(ins, ba, bw, by)
            # Ph1g: G.check = exact for int8; bf16 outputs and layers by cosine / max-abs-rel (intermediates read back)
            bad, det = G.check(g, tens, r.read(ba, sizes["a"]), r.read(by, sizes["y"]), val, params)
            got = G.read_output(tens, g, r.read(by, sizes["y"]))
            row["wrong"] += bad; row["values"] += want.size
            if bad and "first_bad" not in row:
                row["first_bad"] = dict(case=i, detail=det) if det else dict(case=i, at=np.argwhere(got != want)[0].tolist())
        row["cases"][f"{i}_{kind}"] = dict(wrong=bad, saturated=round(float(np.mean((want == 127) | (want == -128))), 4)) if not det \
            else dict(wrong=bad, bf16=det)
    if row["wrong"]: return row
    for _ in range(WARM): r.run(ins, ba, bw, by)
    ts, reps = [], []
    for _ in range(REPEATS):
        t0, x = time.perf_counter(), []
        while len(x) < RUNS or time.perf_counter() - t0 < secs / REPEATS: x.append(r.run(ins, ba, bw, by))
        ts += x; reps.append(round(1e3 * float(np.median(x)), 4))
    row["wrong_after_timing"], det = G.check(g, tens, r.read(ba, sizes["a"]), r.read(by, sizes["y"]), val, params)
    if det: row["bf16_after_timing"] = det
    row["wrong"] += row["wrong_after_timing"]; med = float(np.median(ts)); macs = sum(s.macs for s in passes)
    cores = passes[0].cols * hw.CORE_ROWS; gops = 2 * macs / med / 1e9
    row.update(ms=med * 1e3, rep_ms=reps, ms_p10=float(np.quantile(ts, 0.1)) * 1e3, ms_p90=float(np.quantile(ts, 0.9)) * 1e3,
               runs=len(ts), macs=macs, gops=gops, pct_of_l1_int8=100 * gops / (hw.INT8_L1_GOPS * cores / hw.CORES),
               pct_of_l1_bf16=100 * gops / (hw.BF16_L1_GFLOPS * cores / hw.CORES), dtypes=sorted({t.dt for t in tens.values()}))
    return row


def run_empty(name):
    """Fixed cost of one run (empty1 / empty4): loopback check, then the same timing loop as a layer."""
    cols = int(name[5:]); n = 256 * cols; d = f"{ROOT}/{BUILD}/{name}"; r = Runner(d + "/final.xclbin"); ins = r.insts(d + "/insts.bin")
    bx, bw, by = r.bo(n, 0), r.bo(4, 1), r.bo(n, 2); x = np.random.default_rng(0).integers(-128, 128, n, np.int8)
    r.write(bx, x); r.write(by, np.zeros(n, np.int8)); r.run(ins, bx, bw, by); row = dict(test=name, values=n, wrong=int((r.read(by, n) != x).sum()))
    for _ in range(WARM): r.run(ins, bx, bw, by)
    ts, reps = [], []
    for _ in range(REPEATS):
        x = [r.run(ins, bx, bw, by) for _ in range(RUNS)]; ts += x; reps.append(round(1e3 * float(np.median(x)), 4))
    row.update(ms=float(np.median(ts)) * 1e3, rep_ms=reps, ms_p10=float(np.quantile(ts, 0.1)) * 1e3, runs=len(ts))
    return row


if __name__ == "__main__":
    res, code = sys.argv[1], 0; os.makedirs(res, exist_ok=True)
    for n in sys.argv[2:]:
        b = n.split("__")[0]; b = b[:-3] if b.endswith("_x2") else b
        graph = os.path.exists(f"{ROOT}/graphs/{b[:-6] if b.endswith('_small') else b}.json") or b.startswith("bb")   # Ph2a
        try: row = run_maxpool(n) if n == "core_maxpool" else run_core(res, n) if n.startswith("core") or n in CORE_PROBES else run_empty(n) if n.startswith("empty") else \
                run_graph(n) if graph else run_layer(n)
        except Hang as e: row = dict(test=n, hang=str(e))
        json.dump(row, open(f"{res}/{n}.json", "w"), indent=1); print(json.dumps(row), flush=True)
        if "hang" in row: sys.exit(3)
        if row["wrong"]: code = 2; break
    sys.exit(code)

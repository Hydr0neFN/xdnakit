# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Planner: a JSON layer list -> stored tensors (halo, planes, arena offsets), passes, one design for the whole list.

Graph JSON: {"inputs": {name: [h, w, c]}, "output": name, "cols": 4, "small": {"cols": 1, "inputs": {...}},
             "layers": [{"name", "k", "s", "pad", "cin", "cout", "in", "out", "res": name|null, "relu", "rq",
                         "dtype": "int8"|"bf16", "op": "conv"|"cast", "in_ch": [c0, c1] (whole input planes; optional)}],
             "dtypes": {input name: dtype} (optional; default: what the first reader takes),
             "plane_ch": {tensor name: 256|128} (optional; channels per stored plane, default 256)}
Per layer dtype (Ph1g): int8 layers requantize (rq), bf16 layers keep fp32 sums and round to bf16. A "cast" layer turns
an int8 tensor into a bf16 tensor (exact; fold its dequant scale into the next bf16 layer's weights).
`<graph>_small` applies the "small" overrides (one column, a few tiles): the first form to run on hardware.
Host side: weight stream of each pass, random test model with its reference (int8: exact; bf16: fp64 sums of bf16
values, rounded to bf16), tensor packing, and the per-layer bf16 check.
"""
import json, os
import numpy as np
from devices import npu1 as hw
from design import reference as ref, tile as T
from design.rt import PLANE, Pass, Tensor, block_design

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RQ = {"shift8": T.RQ_SHIFT8, "mul16": T.RQ_MUL16, "mul32": T.RQ_MUL32, "fast16": T.RQ_FAST16}
ES = {"int8": 1, "bf16": 2}
ALIGN = 64
POOL = {"maxpool": "max", "sumpool": "sum"}                     # Ph2c: 2x2 sum pooling (Pass.pool)
# bf16 pass rule (SPEC G1): cosine >= 0.999 and max |npu - ref| / max |ref| <= TOL_LAYER per layer (ref computed from the
# NPU's own layer input: rounding to bf16 is 2^-9 relative, one ulp 2^-8); the chained output gets TOL_CHAIN.
COS_MIN, TOL_LAYER, TOL_CHAIN = 0.999, 2.0 ** -7, 2.0 ** -5


def load(name):
    """name = <graph>[_small][__<var>[_<var>...]]. Variants (Ph1f timing, one change each): hNN = input height NN;
    j1/j2 = one/two slots in the join buffer J (default 2 since Ph1g); o2 = J drained on both shim S2MM channels.
    Ph2a: names starting with "bb" are made by design/backbone.py (ResNet-50vd plans and their test forms)."""
    name, _, var = name.partition("__")
    small = name.endswith("_small"); base = name[:-6] if small else name
    if base.startswith("bb"):
        from design import backbone
        g = backbone.graph(base)
    else: g = json.load(open(f"{ROOT}/graphs/{base}.json"))
    g["name"] = name
    if small: g.update(g.pop("small"))
    g.pop("small", None)
    g["var"] = [v for v in var.split("_") if v] + (["wc"] if g.get("wc") else [])   # Ph2c: wc = weights on both channels
    for v in g["var"]:
        if v[0] == "h":
            for x in g["inputs"].values(): x[0] = int(v[1:])
    for L in g["layers"]:
        if L.get("op") == "cast": L.update(k=1, s=1, pad=0, cout=L["cin"], dtype="bf16")
    return g


def in_dtype(L): return "int8" if L.get("op") == "cast" else L.get("dtype", "int8")


def window(L, x):
    """Input channel window [c0, c1) of layer L on stored tensor x: whole planes, or (Ph2a) K blocks inside one plane."""
    c0, c1 = L.get("in_ch", (0, x.c)); kc = T.K // x.es
    assert c1 - c0 == L["cin"] and c1 <= x.c, (L["name"], "in_ch")
    whole = c0 % x.cp == 0 and c1 % x.cp == 0
    assert whole or (c0 // x.cp == (c1 - 1) // x.cp and c0 % kc == 0 and c1 % kc == 0), (L["name"], "in_ch: whole planes or K blocks of one plane")
    if whole: return dict(pl0=c0 // x.cp, npl=(c1 - c0) // x.cp)
    return dict(pl0=c0 // x.cp, npl=1, kb0=c0 % x.cp // kc, nkb=(c1 - c0) // kc)


def shapes(g):
    pc = g.get("plane_ch", {})
    first = {}
    for L in g["layers"]:
        for u in (L["in"], L.get("res")):
            if u: first.setdefault(u, in_dtype(L))
    t = {n: Tensor(n, *hwc, es=ES[g.get("dtypes", {}).get(n) or first.get(n, "int8")], pc=pc.get(n, PLANE))
         for n, hwc in g["inputs"].items()}
    for L in g["layers"]:
        x = t[L["in"]]; c0, c1 = L.get("in_ch", (0, x.c)); assert c1 - c0 == L["cin"] and c1 <= x.c, L["name"]
        assert L.get("op") != "cast" or (c0, c1) == (0, x.c), (L["name"], "cast reads the whole tensor")
        window(L, x)
        assert x.dt == in_dtype(L), (L["name"], "input dtype", x.dt)
        h, w = (x.h + 2 * L["pad"] - L["k"]) // L["s"] + 1, (x.w + 2 * L["pad"] - L["k"]) // L["s"] + 1
        t[L["out"]] = Tensor(L["out"], h, w, L["cout"], es=ES[L.get("dtype", "int8")], pc=pc.get(L["out"], PLANE))
        if L.get("res"): assert t[L["res"]].dt == L.get("dtype", "int8"), (L["name"], "residual dtype")
    return t


def plan(g):
    """Return (tensors, passes, sizes). Liveness: a tensor lives from its producer to its last consumer. Tensors with a
    halo never share bytes (the host zeroes the arena once, so their halo stays zero); the others reuse dead space."""
    t, L = shapes(g), g["layers"]
    for n in t.values(): n.sh, n.sw = n.h, n.w
    for L_ in L:
        x, y = t[L_["in"]], t[L_["out"]]
        x.halo = max(x.halo, L_["pad"])
    for L_ in L:
        x, y, k, s, p = t[L_["in"]], t[L_["out"]], L_["k"], L_["s"], L_["pad"]
        x.sh = max(x.sh, x.halo + x.h, x.halo + (y.h - 1) * s + k - p)
        x.sw = max(x.sw, x.halo + x.w, x.halo + (y.w - 1) * s + k - p)
    for n in t.values(): n.sh, n.sw = max(n.sh, n.halo + n.h), max(n.sw, n.halo + n.w)
    born = {n: -1 for n in g["inputs"]}; last = {}
    for i, L_ in enumerate(L):
        born[L_["out"]] = i
        for u in (L_["in"], L_.get("res")):
            if u: last[u] = i
    out = t[g["output"]]; out.bo = "y"; last[out.name] = len(L)
    for n in list(g["inputs"]) + g.get("keep", []): last[n] = len(L)   # inputs stay intact (a run can be repeated);
    # Ph2a "keep": tensors read by the host after the run (S3, S4)
    placed = []
    for n in sorted((x for x in t.values() if x.bo == "a"), key=lambda x: born[x.name]):
        live = (born[n.name], last.get(n.name, born[n.name]))
        clash = [(o.off, o.off + o.bytes) for o, lv in placed
                 if n.halo or o.halo or not lv[1] < live[0]]   # a layer reads its input while it writes
        off = 0
        for a, b in sorted(clash):
            if off + n.bytes <= a: break
            off = max(off, (b + ALIGN - 1) // ALIGN * ALIGN)
        n.off = off; placed.append((n, live))
    passes, w_off = [], 0
    for L_ in L:
        y = t[L_["out"]]; pool = POOL.get(L_.get("op"), False); cols = g.get("cols", hw.COLS)
        # Ph2c "cpp": columns per output plane; a pass makes cols // cpp planes (Pass.cpl), default one plane per pass
        cpp = L_.get("cpp", cols); npp = cols // cpp; assert cpp * npp == cols, (L_["name"], "cpp")
        for p in range(0, y.planes, npp):
            kw = dict(res=t[L_["res"]] if L_.get("res") else None, relu=bool(L_.get("relu")), rq=RQ.get(L_.get("rq", "mul16"), 0),
                      cols=cols, layer=L_["name"], cast=L_.get("op") == "cast", pool=pool, neg=bool(L_.get("neg")))
            if npp > 1: kw["cpl"] = tuple(min(p + c // cpp, y.planes - 1) for c in range(cols))
            x = t[L_["in"]]; kw.update(window(L_, x))
            if pool: assert x.cp == y.cp and "in_ch" not in L_, L_["name"]; kw.update(pl0=p, npl=1)   # channel c -> c
            # Ph2a: "grid" = bands [{th, tv, nx, ny, org}], one pass per band (overlapping rectangles, design/rt.py)
            bands = L_.get("grid") or [{}]
            for b, gr in enumerate(bands):
                nm = L_["name"] + (f"_p{p}" if y.planes > 1 else "") + (f"_b{b}" if len(bands) > 1 else "")
                s = Pass(nm, L_["k"], L_["s"], L_["pad"], t[L_["in"]], y, p, **kw)
                if gr: s.th, s.tv, s.nx, s.ny, s.org = gr["th"], gr["tv"], gr["nx"], gr["ny"], tuple(map(tuple, gr["org"]))
                s.var = tuple(g.get("var", ()))
                if gr.get("slots"): s.slots = gr["slots"]
                if gr.get("js"): s.jdef = gr["js"]
                if s.l2()[1] > hw.L2_BYTES: s.jdef = 1                # memory tile full: J single-buffered first,
                if s.l2()[1] > hw.L2_BYTES: s.slots = 1               # then one patch slot (no load/compute overlap)
                s.w_off = w_off; w_off += s.w_total; s.check(); passes.append(s)
    sizes = {"a": max([o.off + o.bytes for o, _ in placed] + [4]), "w": w_off, "y": out.bytes}
    return t, passes, sizes


def groups(passes, var):
    """Ph2a variant g<i>of<n>: the i-th of n runs of a long pass list (same arena and weights; split at layer ends)."""
    for v in var:
        if v[0] == "q" and "t" in v:       # Ph3 profiling: q<a>t<b> = the passes of layers a..b-1 (layer index in plan order)
            a, b = map(int, v[1:].split("t")); names = list(dict.fromkeys(s.layer for s in passes))
            keep = set(names[a:b]); return [s for s in passes if s.layer in keep]
        if v[0] == "g" and "of" in v:
            i, n = map(int, v[1:].split("of")); ends = [j + 1 for j in range(len(passes)) if j + 1 == len(passes) or passes[j + 1].layer != passes[j].layer]
            cut = [0] + [min(ends, key=lambda e: abs(e - len(passes) * k / n)) for k in range(1, n)] + [len(passes)]
            return passes[cut[i]:cut[i + 1]]
    return passes


def design(name):
    """name[_x2]: _x2 runs the pass list twice in one run (a probe: the same passes configured again mid-run)."""
    x2 = name.split("__")[0].endswith("_x2"); g = load(name.replace("_x2", "", 1) if x2 else name); _, passes, sizes = plan(g)
    passes = groups(passes, g["var"])
    return block_design(passes * 2 if x2 else passes, sizes, name)


# ----------------------------------------------------------------------------------------------------- host side
def to_stored(t, x):
    """x [h, w, c] (int8, or float values of bf16) -> stored bytes of t (planes, zero halo)."""
    xb = T.bf16_bits(x).view(np.int8).reshape(t.h, t.w, 2 * t.c) if t.es == 2 else np.asarray(x, np.int8)
    b = np.zeros((t.planes, t.sh, t.sw, t.cpb), np.int8)
    b[:, t.halo:t.halo + t.h, t.halo:t.halo + t.w] = xb.reshape(t.h, t.w, t.planes, t.cpb).transpose(2, 0, 1, 3)
    return b.reshape(-1)


def read_tensor(t, buf):
    """Stored bytes of t in buf (the arena, or the output BO) -> [h, w, c] int8, or float32 for bf16."""
    b = np.asarray(buf[t.off:t.off + t.bytes]).view(np.int8).reshape(t.planes, t.sh, t.sw, t.cpb)
    b = np.ascontiguousarray(b[:, t.halo:t.halo + t.h, t.halo:t.halo + t.w].transpose(1, 2, 0, 3)).reshape(t.h, t.w, t.c * t.es)
    return T.bf16_float(b).reshape(t.h, t.w, t.c) if t.es == 2 else b


def pass_weights(s, P):
    """W tiles of one pass: one block per distinct output plane (Pass.wpl; Ph2c), each [channel half q][group][step
    (+ residual steps)]. P: the layer's parameters."""
    r = np.concatenate([_plane_weights(s, P, pl) for pl in s.wpl]); assert r.size == s.w_total
    return r


def _plane_weights(s, P, plane):
    out, nst = [], len(s.steps)
    relu = T.F_RELU if s.relu else 0
    for q in (0, 1):
        for gl in range(s.groups):
            if s.es == 1:
                o = plane * s.out.cp + (2 * gl + q) * T.N; n = slice(o, o + T.N); blk = slice(o // 8, (o + T.N) // 8)
                for i, (pl, dy, dx, kb) in enumerate(s.steps):
                    c0 = pl * s.inp.cp + kb * T.K
                    f = T.F_MAC | relu | (T.F_FIRST if i == 0 else 0) | (T.F_LAST if i == nst - 1 and not s.res else 0)
                    out.append(T.w_tile(P["w"][n, c0:c0 + T.K, dy, dx], f, s.rq, P["bias"][n], P["mult"][n], P["shift"][blk]))
                if s.res:
                    out.append(T.w_tile(np.zeros((T.N, T.K), np.int8), T.F_LAST | T.F_RES | relu, s.rq, P["bias"][n], P["mult"][n],
                                        P["shift"][blk], P["res_mult"][n], 8 * q))
                continue
            o = plane * s.out.cp + (2 * gl + q) * T.N; n = slice(o, o + T.N)     # this core's 64 output channels
            first = True
            for i, (pl, dy, dx, kb) in enumerate(s.steps):
                last = T.F_LAST if i == nst - 1 and not s.res else 0
                if s.pool:   # max pooling: channel o of plane p is block (o % cp) // KB16 of input plane p; other steps idle
                    hit = kb + s.kb0 == (o % s.inp.cp) // T.KB16
                    if s.pool == "sum":   # Ph2c sum pooling: the hit step is a MAC with an identity W (exact in fp32)
                        f = (T.F_MAC | (T.F_FIRST if first else 0)) if hit else 0
                        out.append(T.w_tile_bf16((-1.0 if s.neg else 1.0) * np.eye(T.N, T.KB16, dtype=np.float32) if hit else None, f | last | relu,
                                                 np.zeros(T.N, np.float32) if hit else None))
                    else: out.append(T.w_tile_bf16(None, ((T.F_MAXP | (T.F_FIRST if first else 0)) if hit else 0) | last | relu))
                    first = first and not hit
                elif s.cast:   # int8 channel o lives in input plane o // cp, A tile kb, 8-channel block (o % K) // 8
                    hit = (pl, kb) == (o // s.inp.cp, (o % s.inp.cp) // T.K)
                    out.append(T.w_tile_bf16(None, (T.F_CAST if hit else 0) | last | relu, None, (o % s.inp.cp % T.K) // 8))
                else:
                    c0 = pl * s.inp.cp + kb * T.KB16                        # relative to the layer's input window
                    f = T.F_MAC | relu | (T.F_FIRST if i == 0 else 0) | last
                    out.append(T.w_tile_bf16(P["w"][n, c0:c0 + T.KB16, dy, dx], f, P["bias"][n]))
            for i in range(s.nres):   # residual tile i holds channels of half i: only core q == i adds it
                out.append(T.w_tile_bf16(None, T.F_LAST | T.F_RES | relu if i == q else 0))
    r = np.concatenate(out); assert r.size == s.w_bytes
    return r


def maxpool_zero(x, k, s, pad):
    """k x k stride s max pooling with ZERO padding (the NPU halo is zero; equal to -inf padding for ReLU outputs)."""
    xp = np.pad(np.asarray(x, np.float64), ((pad, pad), (pad, pad), (0, 0)))
    h, w = (x.shape[0] + 2 * pad - k) // s + 1, (x.shape[1] + 2 * pad - k) // s + 1
    y = np.full((h, w, x.shape[2]), -np.inf)
    for dy in range(k):
        for dx in range(k): y = np.maximum(y, xp[dy:dy + s * h:s, dx:dx + s * w:s])
    return y


def sumpool(x, k, s):
    """k x k stride s sum pooling, no padding (Ph2c: AvgPool2d(2, 2) times 4), fp64."""
    x = np.asarray(x, np.float64); h, w = (x.shape[0] - k) // s + 1, (x.shape[1] - k) // s + 1
    return sum(x[dy:dy + s * h:s, dx:dx + s * w:s] for dy in range(k) for dx in range(k))


def bf16_layer_ref(L, x, P, res=None):
    """Reference of one bf16 layer from its (bf16) input: fp64 sums + fp32 bias (+ residual) (ReLU), rounded to bf16."""
    if L.get("op") == "cast": y = np.asarray(x, np.float64)
    elif L.get("op") == "maxpool": y = maxpool_zero(x, L["k"], L["s"], L["pad"])
    elif L.get("op") == "sumpool":   # Ph2c: optional sign (neg) and residual (hi/lo form: -lo = hi - sum)
        assert L["pad"] == 0; y = (-1.0 if L.get("neg") else 1.0) * sumpool(x, L["k"], L["s"])
        if res is not None: y = y + res
    else:
        y = ref.conv_f(x, P["w"], P["bias"], L["s"], L["pad"])
        if res is not None: y = y + res
    if L.get("relu"): y = np.maximum(y, 0)
    return T.bf16_round(y)


def test_model(g, seed=0, kind="random"):
    """Random weights for every layer, the input tensors and every reference output. int8 layers: calibrated requant,
    exact integer reference. bf16 layers: N(0,1) inputs, weights N(0, 1/fan_in) ("wide": channel scales e^4 apart)."""
    rng = np.random.default_rng(seed); t = shapes(g); val, params = {}, {}
    for n, (h, w, c) in g["inputs"].items():
        if t[n].es == 2: val[n] = T.bf16_round(rng.standard_normal((h, w, c)) * (np.exp(rng.uniform(-2, 2, c)) if kind != "random" else 1))
        else: val[n] = rng.integers(-128, 128, (h, w, c), np.int8) if kind == "random" else \
            rng.choice(np.array([-128, 127], np.int8), (h, w, c))
    for L in g["layers"]:
        x, y = val[L["in"]], t[L["out"]]; k = L["k"]
        if "in_ch" in L: x = x[..., L["in_ch"][0]:L["in_ch"][1]]
        if L.get("op") in ("cast", "maxpool", "sumpool"):
            params[L["name"]] = {}; val[L["out"]] = bf16_layer_ref(L, x, None, val[L["res"]] if L.get("res") else None); continue
        if L.get("dtype", "int8") == "bf16":
            w = rng.standard_normal((L["cout"], L["cin"], k, k)) / np.sqrt(L["cin"] * k * k)
            if kind != "random": w = w * np.exp(rng.uniform(-2, 2, L["cout"]))[:, None, None, None]
            P = dict(w=T.bf16_round(w), bias=(0.1 * rng.standard_normal(L["cout"])).astype(np.float32))
            params[L["name"]] = P; val[L["out"]] = bf16_layer_ref(L, x, P, val[L["res"]] if L.get("res") else None); continue
        rq = RQ[L.get("rq", "mul16")]
        w = rng.integers(-128, 128, (L["cout"], L["cin"], k, k), np.int8) if kind == "random" else \
            rng.choice(np.array([-128, 127], np.int8), (L["cout"], L["cin"], k, k))
        bias = rng.integers(-200000, 200000, L["cout"])
        acc = ref.conv_acc(x, w, bias, L["s"], L["pad"])[:y.h, :y.w]
        real = 60.0 / (np.abs(acc).reshape(-1, y.c).std(0).mean() + 1e3) * np.exp(rng.uniform(-2, 2, y.c))
        mult, shift = ref.make_mult(real, rq); res, rm = None, None
        if L.get("res"):
            res = val[L["res"]]
            rm = np.clip(np.round(0.5 * 2.0 ** np.repeat(shift, 8) * rng.uniform(0.5, 1.5, y.c)), -2 ** 15, 2 ** 15 - 1).astype(np.int64)
        val[L["out"]] = ref.requant(acc, rq, mult, shift, res, rm, bool(L.get("relu")))
        params[L["name"]] = dict(w=w, bias=bias, mult=mult, shift=shift, res_mult=rm if rm is not None else np.zeros(y.c, np.int64))
    return val, params


def host_buffers(g, tensors, passes, sizes, val, params):
    """Arena (inputs in place, zero elsewhere), weight BO, and the expected output."""
    a = np.zeros(sizes["a"], np.int8)
    for n in g["inputs"]:
        t = tensors[n]; a[t.off:t.off + t.bytes] = to_stored(t, val[n])
    w = np.concatenate([pass_weights(s, params[s.layer]) for s in passes]).view(np.int8)
    return a, w, val[g["output"]]


def read_output(tensors, g, ybuf):
    return read_tensor(tensors[g["output"]], ybuf)


def metrics(got, want):
    """bf16 compare: cosine, max |got - want| / max |want|, and the share of values that differ."""
    a, b = np.asarray(got, np.float64).ravel(), np.asarray(want, np.float64).ravel()
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    return dict(cos=round(cos, 7), mar=float(np.abs(a - b).max() / (np.abs(b).max() + 1e-30)), diff=round(float(np.mean(a != b)), 5),
                finite=bool(np.isfinite(a).all()))


def check(g, tensors, arena, ybuf, val, params):
    """Whole-graph check. Returns (wrong, detail). int8 output: wrong = values not equal. bf16 output: wrong = 0 if the
    chained output passes (COS_MIN, TOL_CHAIN) and every bf16 layer, recomputed from the NPU's own input tensors (still in
    the arena), passes (COS_MIN, TOL_LAYER); else the number of failing checks. int8 layers inside are checked exactly."""
    out = tensors[g["output"]]; got = read_tensor(out, ybuf); want = val[g["output"]]
    if out.es == 1 and all(L.get("dtype", "int8") == "int8" for L in g["layers"]):
        return int((got != want).sum()), {}
    def npu(n): return got if n == out.name else read_tensor(tensors[n], arena)
    arena_t = [x for x in tensors.values() if x.bo == "a"]
    # a tensor whose bytes a later tensor reuses (liveness) is gone at the end of the run: its layer is not re-checked
    gone = {x.name for x in arena_t for y in arena_t if y is not x and y.off < x.off + x.bytes and x.off < y.off + y.bytes}
    det, bad = {"chain": metrics(got, want)}, 0
    if out.es == 2: bad += not (det["chain"]["cos"] >= COS_MIN and det["chain"]["mar"] <= TOL_CHAIN and det["chain"]["finite"])
    else: bad += int((got != want).sum())
    for L in g["layers"]:
        if {L["in"], L["out"], L.get("res")} & gone: det[L["name"]] = "skipped (bytes reused)"; continue
        x, P = npu(L["in"]), params[L["name"]]
        if "in_ch" in L: x = x[..., L["in_ch"][0]:L["in_ch"][1]]
        if L.get("dtype", "int8") == "bf16":
            m = metrics(npu(L["out"]), bf16_layer_ref(L, x, P, npu(L["res"]) if L.get("res") else None))
            bad += not (m["cos"] >= COS_MIN and m["mar"] <= TOL_LAYER and m["finite"])
        else:
            y = tensors[L["out"]]; rq = RQ[L.get("rq", "mul16")]
            acc = ref.conv_acc(x, P["w"], P["bias"], L["s"], L["pad"])[:y.h, :y.w]
            r = ref.requant(acc, rq, P["mult"], P["shift"], npu(L["res"]) if L.get("res") else None, P["res_mult"], bool(L.get("relu")))
            m = dict(wrong=int((npu(L["out"]) != r).sum())); bad += m["wrong"]
        det[L["name"]] = m
    return bad, det
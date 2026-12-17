# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""ResNet-50vd backbone (RT-DETR, e.g. docling-layout-heron) as an engine graph in bf16 (Ph2a).

Model -> engine graph (design/graph.py JSON form), no torch needed here:
- stem conv1 (3x3 s2, 3 -> 32) runs as a 1x1 conv on a host im2col input (27 -> 64 channels, made while the host packs
  the page), then stem conv2 / conv3 (3x3) and max pooling 3x3 s2 on the NPU (zero halo: the input is a ReLU output);
- 16 bottleneck blocks: c1 1x1 -> c2 3x3 (stride 2 in the first block of stages 1-3) -> c3 1x1 + shortcut, ReLU.
  ResNet-vd shortcut AvgPool2d(2, 2) + 1x1 conv = one 2x2 stride-2 conv with weights W/4 (exact, SPEC D5).
Channel counts below 128 (32, 64) are stored as 128 with zero weights; a layer reads only the K blocks that hold real
channels (in_ch window inside a plane). A layer becomes one pass per output plane (graph.py), and input-channel chunks
chained through the residual input (each partial sum rounded to bf16), so that every pass fits the 512 KB memory tile.
Grids: per pass one tile shape (th x tv = 64 pixels) and one rectangle of tiles per column. Rectangles may overlap (the
same values are written twice), so 40x40 and 20x20 need no padding. Rows are cut into bands (one pass each) so that a
pass has at most LOCK_MAX rounds. The planner tries the options and keeps the cheapest by a simple time model.
"""
import math
import numpy as np
from devices import npu1 as hw
from design.rt import Pass, Tensor, assign_bds, mem_tasks
from design.tile import K, M, W_BYTES

DEPTHS, WIDTHS, EMB = (3, 4, 6, 3), (64, 128, 256, 512), 64
TILES = ((16, 4), (8, 8), (4, 16), (32, 2), (2, 32))
T_STEP = 2 * 64 ** 3 / (hw.BF16_L1_GFLOPS * 1e9 / hw.CORES) / 0.9     # s per bf16 W step on one core (Ph1g: 96 % of L1)
T_PASS = 1.3e-4                                                         # s fixed cost per pass (Ph1g estimate 0.12 ms)
DDR = hw.DDR_READ_GBS * 1e9
POOLS = {"maxpool": "max", "sumpool": "sum"}
CPP = (4, 2, 1)                     # Ph2c: columns per output plane the planner tries (empty: Ph2a, all columns on one plane)
up = lambda x, m: -(-x // m) * m


def model(res=640, depths=DEPTHS, sumpool=True):
    # sumpool: True / "sum" = 2x2 sum pooling (rounded to bf16) + 1x1; "hilo" = the pooled sum as hi + lo (hi = bf16 of
    # the sum, -lo = hi - sum from a second pooling pass with the residual hi), shortcut = W/4 hi + W/4 lo (two chained
    # 1x1 convs, lo first): keeps ~16 bits of the pooled sum; False = the Ph2a 2x2 s2 conv.
    """ResNet-50vd structure: list of conv dicts (real channel counts) + pool, tensors by name. res = input side.
    sumpool (Ph2c): the vd shortcut as 2x2 sum pooling + 1x1 conv (W/4); False = the Ph2a form (one 2x2 s2 conv, W/4)."""
    s = res // 2; L = []
    def conv(name, x, y, k, st, pad, cin, cout, relu=True, res_=None, kind="conv", **kw):
        L.append(dict(name=name, inp=x, out=y, k=k, s=st, pad=pad, cin=cin, cout=cout, relu=relu, res=res_, kind=kind, **kw))
    conv("stem0", "img", "t0", 1, 1, 0, 27, EMB // 2, kind="im2col")      # 3x3 s2 on the page, as im2col (host)
    conv("stem1", "t0", "t1", 3, 1, 1, EMB // 2, EMB // 2)
    conv("stem2", "t1", "t2", 3, 1, 1, EMB // 2, EMB)
    L.append(dict(name="pool", inp="t2", out="p0", k=3, s=2, pad=1, cin=EMB, cout=EMB, relu=False, res=None, kind="maxpool"))
    x, cx = "p0", EMB
    for si, (d, w) in enumerate(zip(depths, WIDTHS)):
        for bi in range(d):
            p, st = f"s{si}b{bi}", (2 if bi == 0 and si > 0 else 1)
            conv(p + "_c1", x, p + "_a", 1, 1, 0, cx, w)
            conv(p + "_c2", p + "_a", p + "_b", 3, st, 1, w, w)
            if bi == 0:
                if si == 0: conv(p + "_sc", x, p + "_s", 1, 1, 0, cx, 4 * w, relu=False)                 # 1x1
                elif not sumpool: conv(p + "_sc", x, p + "_s", 2, 2, 0, cx, 4 * w, relu=False, kind="avgconv")   # AvgPool + 1x1
                elif sumpool == "hilo":
                    conv(p + "_ap", x, p + "_x", 2, 2, 0, cx, cx, relu=False, kind="sumpool")                  # hi
                    conv(p + "_al", x, p + "_l", 2, 2, 0, cx, cx, relu=False, res_=p + "_x", kind="sumpool", neg=True)   # -lo
                    conv(p + "_sl", p + "_l", p + "_t", 1, 1, 0, cx, 4 * w, relu=False, wscale=-0.25, wsrc=p + "_sc", nobias=True)
                    conv(p + "_sc", p + "_x", p + "_s", 1, 1, 0, cx, 4 * w, relu=False, res_=p + "_t", wscale=0.25)
                else:    # Ph2c: AvgPool2d(2, 2) = 2x2 sum pooling on the NPU, then the 1x1 conv with W/4
                    conv(p + "_ap", x, p + "_x", 2, 2, 0, cx, cx, relu=False, kind="sumpool")
                    conv(p + "_sc", p + "_x", p + "_s", 1, 1, 0, cx, 4 * w, relu=False, wscale=0.25)
                r = p + "_s"
            else: r = x
            y = f"s{si + 2}" if bi == d - 1 and si >= 1 else p + "_o"            # S3, S4, S5 = outputs of stages 1-3
            conv(p + "_c3", p + "_b", y, 1, 1, 0, w, 4 * w, res_=r)
            x, cx = y, 4 * w
    return L, s


def grids(h, w, th, tv, cols, maxr=hw.LOCK_MAX):
    """Bands for an h x w output with th x tv tiles: [{th, tv, nx, ny, org}] or None. Each column gets an ny x nx
    rectangle at org[c]; rectangles overlap where needed; bands keep rounds = ceil(nx * ny / 2) <= maxr."""
    if th > h or tv > w: return None
    best = None
    for cy in (c for c in range(1, cols + 1) if cols % c == 0):
        cx = cols // cy; nx = -(-w // (cx * tv))
        if nx * tv > w: continue
        for nb in range(1, 2 * (h // th) + 3):
            hb = -(-h // nb); ny = -(-hb // (cy * th))
            if ny * th > h: continue
            if -(-nx * ny // 2) > maxr: continue
            bands = []
            for b in range(nb):
                r0, r1 = b * hb, min(h, (b + 1) * hb)
                org = [(max(0, min(r0 + (c // cx) * ny * th, r1 - ny * th, h - ny * th)), min((c % cx) * nx * tv, w - nx * tv))
                       for c in range(cols)]
                bands.append(dict(th=th, tv=tv, nx=nx, ny=ny, org=org))
            cov = np.zeros((h, w), bool)
            for bd in bands:
                for y0, x0 in bd["org"]: cov[y0:y0 + ny * th, x0:x0 + nx * tv] = True
            if not cov.all(): continue
            cost = nb * 1000 + nb * -(-nx * ny // 2)                    # fewer passes first (fixed cost), then rounds
            if best is None or cost < best[0]: best = (cost, bands)
            break
    return best[1] if best else None


def pass_cost(s):
    """Estimated seconds of one pass: fixed cost + max(compute, DDR)."""
    comp = s.rounds * s.groups * s.nsteps * T_STEP
    ddr = (s.rounds * 2 * s.rp * s.patch + s.w_bytes + s.tiles * M * (s.co + (s.res.cpb if s.res else 0))) * s.cols / DDR
    return T_PASS + max(comp, ddr)


def probe(k, st, pad, x, y, res, win, grid, cols, cpl=()):
    """A Pass for the feasibility check (memory tile, lock values, BD counts), or None."""
    s = Pass("probe", k, st, pad, x, y, 0, res=res, cols=cols, cpl=cpl, **win)
    s.th, s.tv, s.nx, s.ny, s.org = grid["th"], grid["tv"], grid["nx"], grid["ny"], tuple(map(tuple, grid["org"]))
    if s.l2()[1] > hw.L2_BYTES: s.jdef = 1
    if s.l2()[1] > hw.L2_BYTES: s.slots = 1
    try:
        s.check(); assign_bds(mem_tasks(s)[0]); return s
    except AssertionError:
        return None


def windows(cin_w, pc, has_res):
    """Input chunkings [(c0, c1), ...] of the window [0, cin_w) on planes of pc channels. Chunk 0 may take 2 whole planes
    when the layer has no residual; every later chunk adds the previous partial sum through the residual input."""
    out = []
    if cin_w <= pc:
        q = cin_w
        while q >= K // 2 and cin_w % q == 0:
            out.append([(i, i + q) for i in range(0, cin_w, q)]); q //= 2
        return out
    for two in ((True, False) if not has_res else (False,)):
        ch, c = [], 0
        if two and cin_w >= 2 * pc: ch.append((0, 2 * pc)); c = 2 * pc
        while c < cin_w: ch.append((c, c + pc)); c += pc
        out.append(ch)
    q = pc // 2
    while q >= K // 2:
        out.append([(i, i + q) for i in range(0, cin_w, q)]); q //= 2
    return out


_PL = {}


def plan_layer(L, T, cols):
    """Cheapest decomposition of conv L: (cost, [(chunk window, grid bands)]) or (inf, None). T: {name: Tensor}."""
    x, y = T[L["inp"]], T[L["out"]]; r = T[L["res"]] if L["res"] else None
    key = (L["name"], x.h, x.pc, y.pc, r.pc if r else 0, cols)
    if key not in _PL: _PL[key] = _plan_layer(L, x, y, r, cols)
    return _PL[key]


def _plan_layer(L, x, y, r, cols):
    pool = L["kind"] in POOLS
    cin_w = up(L["cin"], K // 2) if not pool else x.c
    best = (math.inf, None)
    for chunks in windows(cin_w, x.cp, r is not None) if not pool else [[(0, x.c)]]:
        tot, plan = 0.0, []
        for i, (c0, c1) in enumerate(chunks):
            rr = r if i == 0 else y                                     # later chunks: the partial (layout of y)
            whole = c0 % x.cp == 0 and c1 % x.cp == 0
            win = dict(pl0=c0 // x.cp, npl=(c1 - c0) // x.cp) if whole else dict(pl0=c0 // x.cp, npl=1, kb0=c0 % x.cp // (K // 2), nkb=(c1 - c0) // (K // 2))
            if pool: win = dict(pl0=0, npl=1)
            cb = None
            # Ph2c: cpp columns per output plane (cols // cpp planes per pass, Pass.cpl); cpp = cols is the Ph2a form
            for cpp in CPP if CPP else (cols,):
                if cpp > cols or cols % cpp: continue
                npp = cols // cpp; cpl = tuple(min(c // cpp, y.planes - 1) for c in range(cols)) if npp > 1 else ()
                for th, tv in TILES:
                    bands = grids(y.h, y.w, th, tv, cpp)
                    if not bands: continue
                    bands = [dict(b, org=[b["org"][c % cpp] for c in range(cols)]) for b in bands]
                    ps = [probe(L["k"], L["s"], L["pad"], x, y, rr if (i or r is not None) else None, win, b, cols, cpl) for b in bands]
                    if any(p is None for p in ps): continue
                    for p in ps: p.pool = POOLS.get(L["kind"], False)
                    c = sum(pass_cost(p) for p in ps) * -(-y.planes // npp)
                    if cb is None or c < cb[0]: cb = (c, bands, [p.slots for p in ps], [p.js for p in ps], cpp)
            if cb is None: tot = math.inf; break
            tot += cb[0]; plan.append(((c0, c1), [dict(b, slots=sl, js=j) for b, sl, j in zip(cb[1], cb[2], cb[3])], cb[4]))
        if tot < best[0]: best = (tot, plan)
    return best


def tensors(L, s, pcs, res):
    T = {"img": Tensor("img", s, s, K // 2, es=2, pc=K // 2)}
    for l in L:
        h = (T[l["inp"]].h + 2 * l["pad"] - l["k"]) // l["s"] + 1
        c = max(up(l["cout"], 128), 128)                                # 32 and 64 are stored as 128
        T[l["out"]] = Tensor(l["out"], h, h, c, es=2, pc=min(c, pcs.get(l["out"], 256)))
    return T


def groups_of(L):
    """Tensors that must share their plane width: a residual and the output that adds it (c3 out, its shortcut)."""
    g = {}
    for l in L:
        if l["res"] or l["kind"] in POOLS:                                  # Ph2c: a pool reads plane p into plane p
            u2 = l["res"] or l["inp"]
            a, b = g.get(l["out"], {l["out"]}), g.get(u2, {u2})
            u = a | b
            for n in u: g[n] = u
    return g


def plan_all(res=640, cols=hw.COLS, depths=DEPTHS, sumpool=True):
    """Plane widths (128 or 256 per tensor group, greedy) and the decomposition of every layer."""
    L, s = model(res, depths, sumpool); G = groups_of(L)
    names = [l["out"] for l in L]
    pcs = {n: 128 for n in names}
    cost = lambda pc: sum(plan_layer(l, tensors(L, s, pc, res), cols)[0] for l in L)
    cur = cost(pcs)
    for _ in range(2):
        for n in names:
            T = tensors(L, s, pcs, res)
            if T[n].c < 256 or pcs[n] == 256: continue
            trial = dict(pcs)
            for m in G.get(n, {n}): trial[m] = 256
            c = cost(trial)
            if c < cur: cur, pcs = c, trial
    T = tensors(L, s, pcs, res)
    return L, T, {l["name"]: plan_layer(l, T, cols) for l in L}, cur


def to_graph(L, T, plans, cols, name):
    """Engine graph JSON. Chunk i of layer X is layer X (one chunk) or X_k<i> writing partial tensor X__p<i>."""
    layers, pc = [], {n: t.pc for n, t in T.items()}
    for l in L:
        cost, plan = plans[l["name"]]
        assert plan, (l["name"], "no plan fits the memory tile")
        prev = None
        for i, ((c0, c1), bands, cpp) in enumerate(plan):
            last = i == len(plan) - 1
            out = l["out"] if last else f'{l["name"]}__p{i}'
            if not last: pc[out] = T[l["out"]].pc
            d = dict(name=l["name"] if len(plan) == 1 else f'{l["name"]}_k{i}', k=l["k"], s=l["s"], pad=l["pad"], cin=c1 - c0,
                     cout=T[l["out"]].c, **{"in": l["inp"], "out": out}, relu=bool(l["relu"]) and last, dtype="bf16",
                     res=(l["res"] if i == 0 else prev), grid=bands, src=l.get("wsrc", l["name"]), chunk=[c0, c1])
            for k in ("neg", "nobias"):
                if l.get(k): d[k] = True
            if cpp != cols: d["cpp"] = cpp
            if l.get("wscale"): d["wscale"] = l["wscale"]
            if l["kind"] in POOLS: d.update(op=l["kind"]); d.pop("chunk")
            elif (c0, c1) != (0, T[l["inp"]].c): d["in_ch"] = [c0, c1]
            layers.append(d); prev = out
        if l["kind"] in POOLS: layers[-1]["cin"] = T[l["inp"]].c
    return dict(inputs={"img": [T["img"].h, T["img"].w, T["img"].c]}, dtypes={"img": "bf16"}, output="s5", keep=["p0", "s0b2_o", "s3", "s4"],
                cols=cols, plane_ch=pc, layers=layers, name=name)


_CACHE = {}


def graph(base):
    """bb<res>: the whole backbone at input side <res> (640 for docling); bbt: small test forms (random weights).
    Each graph also carries its one-column form ("small")."""
    import copy, re
    global CPP
    if base in _CACHE: return copy.deepcopy(_CACHE[base])                # callers edit the dict (graph.load)
    m = re.fullmatch(r"bb(t?)(\d*)(x4)?(v|h)?(w)?", base); assert m, base  # Ph2c: suffix x4 = every plane on all 4 columns
    test, res, x4, keep_cpp = bool(m[1]), int(m[2] or 160), bool(m[3]), CPP   # (the Ph2a grid form, timing comparison);
    vd = {None: True, "v": False, "h": "hilo"}[m[4]]                  # v = the Ph2a shortcut (2x2 s2 conv, W/4), h = hi/lo
    out = {}
    _PL.clear()
    if x4: CPP = ()
    try:
        for cols in (hw.COLS, 1):                                     # test forms: stem, pool, one block of stages 0, 1
            L, T, plans, _ = plan_all(res, cols, (1, 1) if test else DEPTHS, vd)
            g = to_graph(L, T, plans, cols, base)
            if test: g["output"], g["keep"] = "s3", []
            out[cols] = g
    finally:
        CPP = keep_cpp; _PL.clear()
    g = out[hw.COLS]; g["small"] = dict(cols=1, layers=out[1]["layers"], plane_ch=out[1]["plane_ch"])
    if m[5]: g["wc"] = True                                           # w = weights on both shim channels (Pass var wc)
    _CACHE[base] = g
    return copy.deepcopy(g)


# ------------------------------------------------------------------------------------------- weights (host side)
def im2col(x):
    """x [H, W, 3] float (the processed page) -> [H/2, W/2, 64]: the 27 values of each 3x3 s2 p1 window (tap-major,
    t = 3 dy + dx, then channel), zero padded to 64 channels."""
    h, w, _ = x.shape; xp = np.zeros((h + 2, w + 2, 3), np.float32); xp[1:-1, 1:-1] = x
    o = np.zeros((h // 2, w // 2, 64), np.float32)
    for dy in range(3):
        for dx in range(3):
            t = 3 * dy + dx; o[..., 3 * t:3 * t + 3] = xp[dy:dy + h:2, dx:dx + w:2]
    return o


def layer_params(g, folded):
    """folded: {model conv name: (w [co, ci, k, k] fp32, b [co] fp32)} -> {graph layer name: dict(w, bias)} in bf16 values.
    stem0 becomes the im2col 1x1 conv; shortcuts with k=2 get W/4 on the four taps (AvgPool2d(2, 2) + 1x1)."""
    from design.tile import bf16_round
    P = {}
    for d in g["layers"]:
        if d.get("op") in POOLS: P[d["name"]] = {}; continue
        w, b = folded[d["src"]]; w = np.asarray(w, np.float32); b = np.asarray(b, np.float32)
        if d.get("wscale"): w = w * np.float32(d["wscale"])                 # Ph2c: AvgPool's 1/4 (exact, power of two)
        if d["src"] == "stem0": w = w.transpose(0, 2, 3, 1).reshape(w.shape[0], 27, 1, 1)     # [co, (dy dx c), 1, 1]
        if d["k"] == 2 and w.shape[2] == 1: w = np.repeat(np.repeat(w / 4, 2, 2), 2, 3)
        c0, c1 = d.get("chunk", (0, d["cin"]))
        W = np.zeros((d["cout"], c1 - c0, d["k"], d["k"]), np.float32)
        cr = min(w.shape[1], c1) - c0
        if cr > 0: W[:w.shape[0], :cr] = w[:, c0:c0 + cr]
        B = np.zeros(d["cout"], np.float32)
        if c0 == 0 and not d.get("nobias"): B[:b.shape[0]] = b
        P[d["name"]] = dict(w=bf16_round(W), bias=B)
    return P
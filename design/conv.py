# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""One int8 conv layer on 4x4 cores with the halo-patch data path (one DDR read per tile, tap views in the memory tile)."""
from dataclasses import dataclass
from devices import npu1 as hw
from design.core import add_core, add_fns
from design.mlir import BD, Design
from design.tile import K, M, N, W_BYTES


@dataclass(frozen=True)
class Layer:
    """One conv layer. Output grid h x v, spatial tile th x tv (= M pixels)."""
    name: str; k: int; stride: int; pad: int; ci: int; co: int; h: int; v: int; th: int = 16; tv: int = 4; cols: int = hw.COLS
    var: str = ""   # data path variants (comma list): "ring" token-ring output join, "chain" one BD per tap view

    def __post_init__(s):
        assert s.th * s.tv == M and s.ci % K == 0 and s.co % (2 * N) == 0
        assert s.v % (s.cols * s.tv) == 0 and s.h % s.th == 0, "each column owns a rectangle of whole tiles"

    def has(s, f): return f in s.var.split(",")

    in_h = property(lambda s: (s.h - 1) * s.stride + s.k)      # rows and columns of the stored input, zero halo included
    in_v = property(lambda s: (s.v - 1) * s.stride + s.k)
    ph = property(lambda s: (s.th - 1) * s.stride + s.k)       # patch of one tile
    pv = property(lambda s: (s.tv - 1) * s.stride + s.k)
    tx = property(lambda s: s.v // s.cols // s.tv)            # tiles of one column
    ty = property(lambda s: s.h // s.th)
    rounds = property(lambda s: (s.tx * s.ty + 1) // 2)        # a column makes two spatial tiles per round
    groups = property(lambda s: s.co // (2 * N))               # passes over the output channels
    macs = property(lambda s: s.h * s.v * s.k ** 2 * s.ci * s.co)
    x_bytes = property(lambda s: s.in_h * s.in_v * s.ci)
    y_bytes = property(lambda s: s.h * s.v * s.co)
    steps = property(lambda s: [(dy, dx, kb) for dy in range(s.k) for dx in range(s.k) for kb in range(s.ci // K)])
    w_bytes = property(lambda s: 2 * s.groups * len(s.steps) * W_BYTES)   # per column; every column loads the same bytes

    def ddr(s):
        """DDR bytes as programmed: activation read, weight read, activation write."""
        t = s.cols * 2 * s.rounds
        return t * s.ph * s.pv * s.ci, s.cols * s.w_bytes, t * M * s.co

    def views(s):
        """BDs (offset, length, dims) that send every step of one tile, in the order of `steps`, as rows of K channels."""
        rw = s.pv * s.ci; k, st, nk = s.k, s.stride, s.ci // K
        tile = [(s.th, st * rw), (s.tv, st * s.ci), (K, 1)]
        if st == 1 and nk == 1: tile = [(s.th, rw), (s.tv * K, 1)]
        if k == 1 and st == 1: tile = [(M, s.ci), (K, 1)]
        loops = [x for x in ((k, rw), (k, s.ci), (nk, K)) if x[0] > 1]
        cut = len(loops) if s.has("chain") else max(0, len(loops) - (hw.MEM_DMA_DIMS - len(tile))); off, n = [0], M * K
        for c, sd in loops[:cut]: off = [o + i * sd for o in off for i in range(c)]
        for c, _ in loops[cut:]: n *= c
        return [(o, n, loops[cut:] + tile) for o in off]


def mem_tile(d, s, c):
    """Memory tile of column c: two patch buffers per half, all weights, two joined output buffers."""
    m, P, WT, J, G, V = f"m{c}", s.ph * s.pv * s.ci, s.w_bytes // 2, 2 * M * s.co, s.groups, s.views()
    PB = (0,) if s.has("chain") else (0, 1)                  # a BD chain per tap view leaves BDs for one patch buffer only
    l2 = 2 * len(PB) * P + 2 * WT + 2 * J; assert l2 <= hw.L2_BYTES, (s.name, l2)
    uses = G * len(V); ring = s.has("ring")
    for i in (0, 1):
        for h in "ab":
            if i in PB: d.buf(f"p{h}{i}_{c}", m, P); d.lock(f"pp{h}{i}_{c}", m, uses); d.lock(f"pc{h}{i}_{c}", m, 0)
        d.buf(f"w{i}_{c}", m, WT); d.lock(f"wp{i}_{c}", m, s.rounds); d.lock(f"wc{i}_{c}", m, 0)
        d.buf(f"j{i}_{c}", m, J); d.lock(f"jf{i}_{c}", m, 0)
        for r in range(4): d.lock(f"je{i}{r}_{c}", m, 1 if r == 0 or not ring else 0)
    ch = [("S2MM", 0, [BD((f"pp{h}{i}_{c}", uses), f"p{h}{i}_{c}", P, 0, P, None, (f"pc{h}{i}_{c}", uses)) for i in PB for h in "ab"]),
          ("S2MM", 1, [BD((f"wp{q}_{c}", s.rounds), f"w{q}_{c}", WT, 0, WT, None, (f"wc{q}_{c}", s.rounds)) for q in (0, 1)])]
    for r in range(4):                                        # rows [group][M][N] of one core -> [tile][M][co]
        off = (r // 2) * M * s.co + (r % 2) * N
        rel = lambda i: ((f"je{i}{r + 1}_{c}" if r < 3 else f"jf{i}_{c}"), 1) if ring else (f"jf{i}_{c}", 4)
        ch.append(("S2MM", 2 + r, [BD((f"je{i}{r}_{c}", 1), f"j{i}_{c}", J, off, G * M * N, [(G, 2 * N), (M, s.co), (N, 1)],
                                      rel(i)) for i in (0, 1)]))
    for h, x in enumerate("ab"):
        ch.append(("MM2S", h, [BD((f"pc{x}{i}_{c}", 1), f"p{x}{i}_{c}", P, o, n, dm, (f"pp{x}{i}_{c}", 1))
                               for i in PB for _ in range(G) for o, n, dm in V]))
    for q in (0, 1): ch.append(("MM2S", 2 + q, [BD((f"wc{q}_{c}", 1), f"w{q}_{c}", WT, 0, WT, None, (f"wp{q}_{c}", 1))]))
    out = []
    if ring:                                                  # Ph0 form: core 0 -> 1 -> 2 -> 3 write in turn, then one send
        out = [BD((f"jf{i}_{c}", 1), f"j{i}_{c}", J, 0, J, None, (f"je{i}0_{c}", 1)) for i in (0, 1)]
    else:
        # One BD releases one lock but four cores wait, so the last 3 x 16 bytes (owned by core 3) go out as separate BDs.
        # Each core adds 4 to jf. The first BD takes 13, more than three cores can give; the tail BDs take the other 3.
        for i in (0, 1):
            out.append(BD((f"jf{i}_{c}", 13), f"j{i}_{c}", J, 0, J - 48, None, (f"je{i}0_{c}", 1)))
            out += [BD((f"jf{i}_{c}", 1), f"j{i}_{c}", J, J - 64 + 16 * r, 16, None, (f"je{i}{r}_{c}", 1)) for r in (1, 2, 3)]
    ch.append(("MM2S", 5, out)); d.dma("memtile_dma", m, ch)
    return l2


def layer_design(s: Layer):
    """In each column cores 0,1 work on tile a and cores 2,3 on tile b; cores 0,2 make the first N channels of a
    group and cores 1,3 the second N."""
    d = Design(hw.NAME if s.cols == hw.COLS else f"{hw.NAME}_{s.cols}col"); add_fns(d); C, R = range(s.cols), range(hw.CORE_ROWS)
    for c in C:
        d.tile(f"s{c}", c, hw.ROW_SHIM); d.tile(f"m{c}", c, hw.ROW_MEM)
        for r in R: d.tile(f"t{c}{r}", c, hw.ROW_CORE0 + r)
    for c in C:
        m, sh = f"m{c}", f"s{c}"
        d.flow(sh, 0, m, 0); d.flow(sh, 1, m, 1); d.flow(m, 5, sh, 0)
        for r in R: d.flow(m, r // 2, f"t{c}{r}", 0); d.flow(m, 2 + r % 2, f"t{c}{r}", 1); d.flow(f"t{c}{r}", 0, m, 2 + r)
        d.l2_bytes = mem_tile(d, s, c)
        for r in R: add_core(d, f"t{c}{r}")
        for n, dr, k in (("A", "MM2S", 0), ("W", "MM2S", 1), ("O", "S2MM", 0)): d.shim(f"{n}{c}", sh, dr, k)
    x, dup, lx, ly = [], s.tx * s.ty % 2, s.tx - 1, s.ty - 1   # odd tile count: both halves make the last tile
    rs = s.in_v * s.ci
    ya, yz = (s.tv * s.co, s.th * s.v * s.co, s.v * s.co, 1), (s.tx, s.ty, s.th, s.tv * s.co)
    xa, xz = (s.tv * s.stride * s.ci, s.th * s.stride * rs, rs, 1), (s.tx, s.ty, s.ph, s.pv * s.ci)
    # Every shim S2MM transfer issues a completion token on npu1 (the lowering sets it), so the sequence waits once per
    # S2MM transfer. One wait for two transfers leaves a stale token: run 1 is right, run 2 writes nothing, run 3 hangs.
    # Probes: "split" = the output of an even tile count as two transfers; "onewait" = the old form with one wait.
    split = s.has("split"); assert not split or (s.tx == 1 and not dup)
    waits = []
    for c in C:
        y0, x0 = c * s.tx * ya[0], c * s.tx * xa[0]
        if split:
            x.append(("y", f"O{c}", 0, y0, (s.tx, s.ty - 1) + yz[2:], ya, True))
            x.append(("y", f"O{c}", 1, y0 + ly * ya[1], (1, 1) + yz[2:], (0, 0) + ya[2:], True))
        else: x.append(("y", f"O{c}", 0, y0, yz, ya, True))
        if dup: x.append(("y", f"O{c}", 1, y0 + lx * ya[0] + ly * ya[1], (1, 1) + yz[2:], (0, 0) + ya[2:], True))
        waits += [f"O{c}"] * (1 if s.has("onewait") else 1 + dup + split)
        x.append(("w", f"W{c}", 2, 0, (1, 1, 1, s.w_bytes), (0, 0, 0, 1), False))
        x.append(("x", f"A{c}", 3, x0, xz, xa, False))
        if dup: x.append(("x", f"A{c}", 4, x0 + lx * xa[0] + ly * xa[1], (1, 1) + xz[2:], (0, 0) + xa[2:], False))
    d.sequence({"x": s.x_bytes, "w": s.w_bytes, "y": s.y_bytes}, x, waits, check_waits=not s.has("onewait"))
    return d


LAYERS = {s.name: s for s in (
    Layer("res3_3x3", 3, 1, 1, 128, 128, 80, 80),
    Layer("res3_1x1_reduce", 1, 1, 0, 512, 128, 80, 80),
    Layer("res3_1x1_expand", 1, 1, 0, 128, 512, 80, 80),
    Layer("res3_3x3_s2", 3, 2, 1, 128, 128, 80, 80))}


def small(s, var="", h=48, name=None):
    """Same DMA forms on one column and three tiles: the first thing to run when a design is new."""
    return Layer(name or s.name + "_small", s.k, s.stride, s.pad, s.ci, s.co, h, 4, cols=1, var=var or s.var)


# Data path bisection (docs/dma-rules.md): res3_3x3 on one column with one feature of the layer path switched at a time.
# "even" = 4 tiles (no duplicated last tile), else 3 tiles (the last one made by both halves).
PROBES = {n: small(LAYERS["res3_3x3"], var, 64 if "even" in n else 48, n) for n, var in (
    ("bis_ring_chain_even", "ring,chain"), ("bis_chain_even", "chain"), ("bis_ring_even", "ring"),
    ("bis_ring_chain", "ring,chain"), ("bis_even", ""), ("bis_split_even", "split"), ("bis_split_onewait_even", "split,onewait"))}
# Timing fit: each layer with 1 tile column per NPU column (5 tiles, 3 rounds) next to the real one (25 tiles, 13 rounds).
PROBES.update({s.name + "_v16": Layer(s.name + "_v16", s.k, s.stride, s.pad, s.ci, s.co, s.h, 16) for s in LAYERS.values()})


def empty_design(cols):
    """Fixed cost of one run: per column 256 B shim -> memory tile -> shim, one wait per column, no cores."""
    d = Design(hw.NAME if cols == hw.COLS else f"{hw.NAME}_{cols}col"); n = 256
    for c in range(cols): d.tile(f"s{c}", c, hw.ROW_SHIM); d.tile(f"m{c}", c, hw.ROW_MEM)
    for c in range(cols):
        m = f"m{c}"; d.flow(f"s{c}", 0, m, 0); d.flow(m, 0, f"s{c}", 0); d.buf(f"e{c}", m, n); d.lock(f"ep{c}", m, 1); d.lock(f"ec{c}", m, 0)
        d.dma("memtile_dma", m, [("S2MM", 0, [BD((f"ep{c}", 1), f"e{c}", n, 0, n, None, (f"ec{c}", 1))]),
                                 ("MM2S", 0, [BD((f"ec{c}", 1), f"e{c}", n, 0, n, None, (f"ep{c}", 1))])])
        d.shim(f"A{c}", f"s{c}", "MM2S", 0); d.shim(f"O{c}", f"s{c}", "S2MM", 0)
    lin = lambda a, sym, i, c: (a, sym, i, c * n, (1, 1, 1, n), (0, 0, 0, 1), a == "y")
    d.sequence({"x": cols * n, "w": 4, "y": cols * n}, [t for c in range(cols) for t in (lin("y", f"O{c}", 0, c), lin("x", f"A{c}", 1, c))],
               [f"O{c}" for c in range(cols)])
    return d

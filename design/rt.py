# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Engine core: several conv passes in ONE run (one insts.bin, one fixed run cost).

Cores and their DMAs are static and the same for every pass (design/core.py: each W tile carries its step flags).
The memory-tile DMAs are written from the runtime sequence, once per pass: BDs (npu.writebd), lock values (set_lock)
and one task per channel (push_queue, repeat count = rounds - 1). Each pass ends with one wait per shim S2MM transfer;
then every memory-tile task of the pass has ended, so the next pass may reuse the BDs, locks and L2 bytes.

Data path of one pass, per column (cores 0,1 make tile a, cores 2,3 tile b; cores 0,2 channel half q=0, 1,3 q=1):
  shim MM2S0 -> mem S2MM0: halo patches of input plane 0, tiles a/b in turn, 1-2 slots (BD iteration)
  shim MM2S1 -> mem S2MM1: all weights first; then plane 1 patches OR residual tiles, a/b in turn
  mem MM2S0/1 -> cores of tile a/b: tap views (implicit GEMM), then a residual view per group
  mem MM2S2/3 -> cores of half q: weights once per round
  cores -> mem S2MM2..5 -> join buffer J (token ring: core 0, 1, 2, 3) -> mem MM2S5 -> shim S2MM0
Stored tensors are NHWC planes of at most PLANE channels, so every DDR pattern fits the 4 shim dims.
Ph1g dtypes: a tensor has es bytes per channel (int8 1, bf16 2); the data path works in bytes, so an A tile is always
M pixels x K bytes and an output step N*es bytes per pixel (int8: 64 channels, bf16: 64 channels in two tiles).
"""
from dataclasses import dataclass, field
from math import prod
from devices import npu1 as hw
from design.core import add_core, add_fns
from design.mlir import Design, mem
from design import toolchain
from design.tile import K, M, N, W_BYTES

PLANE = 256
LOCKS = [f"p{x}{h}{p}" for h in "ab" for p in "01" for x in "pc"] + ["wp0", "wc0", "wp1", "wc1"] + \
        [f"r{x}{h}" for h in "ab" for x in "pc"] + ["je0", "je1", "je2", "je3", "jf", "jg", "jx"]
LOCK_ID = {n: i for i, n in enumerate(LOCKS)}


@dataclass
class Tensor:
    """Stored tensor: [planes][sh][sw][cp] elements of es bytes (int8 1, bf16 2), data at rows/cols halo.., zero elsewhere.
    pc: channels per plane (default PLANE; a graph may set 128 for a bf16 tensor so its passes fit the memory tile)."""
    name: str; h: int; w: int; c: int; halo: int = 0; sh: int = 0; sw: int = 0; bo: str = "a"; off: int = 0
    es: int = 1; pc: int = PLANE
    dt = property(lambda t: "bf16" if t.es == 2 else "int8")
    planes = property(lambda t: max(1, t.c // t.pc))
    cp = property(lambda t: t.c // t.planes)
    cpb = property(lambda t: t.cp * t.es)                               # bytes of one pixel of one plane
    plane_bytes = property(lambda t: t.sh * t.sw * t.cpb)
    bytes = property(lambda t: t.planes * t.plane_bytes)

    def at(t, p, y, x):
        """Byte offset of plane p, pixel (y, x) of the data (negative y, x reach into the halo)."""
        assert 0 <= t.halo + y < t.sh and 0 <= t.halo + x < t.sw, (t.name, y, x)
        return t.off + p * t.plane_bytes + ((t.halo + y) * t.sw + t.halo + x) * t.cpb


@dataclass
class Pass:
    """One conv over the whole output grid for the output channels of one plane of `out`."""
    name: str; k: int; stride: int; pad: int; inp: Tensor; out: Tensor; plane: int = 0
    res: Tensor = None; relu: bool = False; rq: int = 1; cols: int = hw.COLS; th: int = 16; tv: int = 4
    slots: int = 2; w_off: int = 0; layer: str = ""; var: tuple = (); jdef: int = 2; cast: bool = False
    pl0: int = 0; npl: int = 0                                          # input planes read: pl0 .. pl0 + rp - 1
    # Ph2a: output grid per column (overlapping rectangles), K-block window of the input plane, max pooling step.
    org: tuple = (); nx: int = 0; ny: int = 0                           # org[c] = (y0, x0) of column c's rectangle of
    kb0: int = 0; nkb: int = 0                                          # ny x nx tiles; input blocks kb0 .. kb0 + nkb - 1
    pool: bool = False                                                  # bf16 max pooling (k x k, zero halo: ReLU input)
    # Ph2c: "sum" = 2x2 sum pooling (ResNet-vd shortcut AvgPool2d(2, 2), the 1/4 goes into the next 1x1 conv's weights);
    # its hit steps are bf16 MAC steps with an identity W, so the core program is the Ph2a one.
    # cpl[c] = output plane of column c (Ph2c): one pass makes several planes, columns of one plane split its pixels by
    # org[c]; the weight BO holds one weight block per distinct plane (in cpl order). Empty = every column makes plane.
    cpl: tuple = ()
    neg: bool = False                                                   # Ph2c: sum pooling with -I (hi/lo form)
    rp = property(lambda s: s.npl or s.inp.planes)
    wpl = property(lambda s: list(dict.fromkeys(s.cpl)) if s.cpl else [s.plane])   # distinct output planes, weight order
    w_total = property(lambda s: s.w_bytes * len(s.wpl))                 # weight BO bytes of the pass
    colplane = lambda s, c: s.cpl[c] if s.cpl else s.plane
    kbn = property(lambda s: s.nkb or s.inp.cpb // K)                   # K blocks of one input plane this pass reads
    # J slots: 2 by default since Ph1g (Ph1f/Ph1g timing: res3_block -5 %); variant j1 = one slot; the planner drops to 1
    # when the memory tile is full.
    js = property(lambda s: 1 if "j1" in s.var else 2 if "j2" in s.var else s.jdef)
    jo = property(lambda s: 2 if "o2" in s.var else 1)                  # shim S2MM channels that drain J
    es = property(lambda s: s.out.es)                                   # output bytes per channel
    nb = property(lambda s: N * s.out.es)                               # output bytes per pixel of one core step
    co = property(lambda s: s.out.cpb)                                  # output bytes per pixel of the pass
    h = property(lambda s: s.out.h)
    v = property(lambda s: s.out.w)
    ci = property(lambda s: s.rp * s.kbn * K // s.inp.es)                # input channels this pass reads
    ph = property(lambda s: (s.th - 1) * s.stride + s.k)
    pv = property(lambda s: (s.tv - 1) * s.stride + s.k)
    tx = property(lambda s: s.nx if s.org else s.v // s.cols // s.tv)
    ty = property(lambda s: s.ny if s.org else s.h // s.th)
    tiles = property(lambda s: s.tx * s.ty)
    rounds = property(lambda s: (s.tiles + 1) // 2)
    dup = property(lambda s: s.tiles % 2)
    groups = property(lambda s: s.co // (2 * s.nb))
    steps = property(lambda s: [(p, dy, dx, kb) for p in range(s.rp) for dy in range(s.k) for dx in range(s.k)
                                for kb in range(s.kbn)])
    nres = property(lambda s: 0 if s.res is None else s.es)             # residual A tiles per group (bf16: one per half)
    nsteps = property(lambda s: len(s.steps) + s.nres)                  # W tiles per output tile
    wt = property(lambda s: s.groups * s.nsteps * W_BYTES)              # weight bytes of one channel half
    w_bytes = property(lambda s: 2 * s.wt)
    macs = property(lambda s: 0 if s.cast or s.pool else s.cols * s.tiles * M * s.k ** 2 * s.ci * s.out.cp)   # as computed
    real_macs = property(lambda s: 0 if s.cast or s.pool else s.h * s.v * s.k ** 2 * s.ci * s.out.cp)
    patch = property(lambda s: s.ph * s.pv * s.inp.cpb)                 # bytes of one plane of one patch
    rtile = property(lambda s: M * s.res.cpb if s.res else 0)

    def check(s):
        assert s.th * s.tv == M and s.inp.cpb % K == 0 and s.co % (2 * s.nb) == 0 and s.rp <= 2, s.name
        assert s.inp.es == s.out.es or (s.cast and s.inp.es == 1 and s.out.es == 2), (s.name, "dtype")
        assert s.pv * s.inp.cpb // 4 <= hw.DMA_MAX_WRAP, (s.name, "patch row too long for a shim dim: use 128-channel planes")
        if s.org:                                                       # Ph2a: rectangles may overlap; together they
            assert len(s.org) == s.cols and s.nx >= 1 and s.ny >= 1        # cover the output (same values written twice)
            for y0, x0 in s.org: assert 0 <= y0 and y0 + s.ny * s.th <= s.h and 0 <= x0 and x0 + s.nx * s.tv <= s.v, (s.name, s.org)
        else: assert s.v % (s.cols * s.tv) == 0 and s.h % s.th == 0, (s.name, "each column owns a rectangle of whole tiles")
        assert s.kb0 + s.kbn <= s.inp.cpb // K and (s.rp == 1 or s.kbn == s.inp.cpb // K), (s.name, "K window inside one plane")
        assert not s.pool or (s.inp.es == 2 and s.out.es == 2 and (not s.res or s.pool == "sum") and s.rp == 1), (s.name, "pool")
        assert not (s.res and s.rp > 1), "plane 1 and the residual share shim MM2S1"
        assert not s.res or (s.res.cpb == s.co and s.res.es == s.es and s.res.h == s.h and s.res.w == s.v)
        assert s.rounds <= hw.TASK_REPEAT_MAX + 1 and s.rounds <= hw.LOCK_MAX
        assert not s.cpl or (len(s.cpl) == s.cols and all(0 <= p < s.out.planes for p in s.cpl)), (s.name, "cpl")
        assert not (s.cpl and s.pool) or s.inp.planes == s.out.planes, (s.name, "pool cpl: input plane = output plane")
        assert s.l2()[1] <= hw.L2_BYTES, (s.name, s.l2())

    def views(s):
        """Tap views of one plane: [(offset, length, dims)], in step order. dims outer -> inner, adjacent dims merged."""
        rw, st, cp = s.pv * s.inp.cpb, s.stride, s.inp.cpb
        d = [(s.k, rw), (s.k, cp), (s.kbn, K), (s.th, st * rw), (s.tv, st * cp), (K, 1)]
        d = [x for x in d if x[0] > 1]; i = len(d) - 1
        while i > 0:                                                  # merge (a, sa), (b, sb) when sa == b * sb
            (a, sa), (b, sb) = d[i - 1], d[i]
            if sa == b * sb: d[i - 1:i + 1] = [(a * b, sb)]
            i -= 1
        inner, outer = d[-hw.MEM_TASK_DIMS:], d[:-hw.MEM_TASK_DIMS]
        off = [s.kb0 * K]
        for n, sd in outer: off = [o + j * sd for o in off for j in range(n)]
        n = prod(x[0] for x in inner)
        assert n % (M * K) == 0
        return [(o, n, inner) for o in off]

    def l2(s):
        """Memory-tile layout {name: offset}, end. Patch and residual buffers hold `slots` tiles each."""
        lay, end = {}, 0
        def put(name, n):
            nonlocal end
            lay[name] = end; end += (n + 63) // 64 * 64
        for h in "ab":
            for p in range(s.rp): put(f"p{h}{p}", s.slots * s.patch)
            if s.res: put(f"r{h}", s.slots * s.rtile)
        put("w0", s.wt); put("w1", s.wt); put("j", s.js * 2 * M * s.co)
        return lay, end


class MemBD:
    """A memory-tile BD written at run time. it = (wrap, stride): the base moves by stride per execution (slots)."""

    def __init__(s, acq, off, length, dims, rel, it=None):
        s.acq, s.off, s.len, s.rel, s.it = acq, off, length, rel, it
        s.dims = [x for x in dims or [] if x[0] > 1]
        if len(s.dims) == 1 and s.dims[0][1] == 1: s.dims = []      # one contiguous dim = linear
        assert not s.dims or prod(x[0] for x in s.dims) == length, (s.dims, length)
        assert len(s.dims) <= hw.MEM_TASK_DIMS and off % 4 == 0 and length % 4 == 0
        assert length // 4 <= hw.MEM_BD_LEN_MAX_WORDS
        assert not s.dims or (s.dims[-1][1] == 1 and s.dims[-1][0] % 4 == 0 and s.dims[-1][0] // 4 <= hw.DMA_MAX_WRAP)
        for n, sd in s.dims[:-1]: assert sd % 4 == 0 and n <= hw.DMA_MAX_WRAP
        for v in ((acq[1],) if acq else ()) + (rel[1],): assert 0 < v <= hw.LOCK_MAX

    def fields(s, bd, nxt):
        """npu.writebd attributes (sizes in words, strides in words - 1; d0 = innermost)."""
        f = dict(bd_id=bd, buffer_length=s.len // 4, buffer_offset=s.off, enable_packet=0, out_of_order_id=0, packet_id=0,
                 packet_type=0, d0_size=0, d0_stride=0, d1_size=0, d1_stride=0, d2_size=0, d2_stride=0,
                 iteration_current=0, iteration_size=0, iteration_stride=0, next_bd=nxt or 0, row=hw.ROW_MEM,
                 use_next_bd=int(nxt is not None), valid_bd=1, lock_rel_val=s.rel[1], lock_rel_id=hw.MEM_LOCK_OWN_BASE + LOCK_ID[s.rel[0]],
                 lock_acq_enable=int(s.acq is not None), lock_acq_val=-s.acq[1] if s.acq else 0,
                 lock_acq_id=hw.MEM_LOCK_OWN_BASE + LOCK_ID[s.acq[0]] if s.acq else 0,
                 d0_zero_before=0, d1_zero_before=0, d2_zero_before=0, d0_zero_after=0, d1_zero_after=0, d2_zero_after=0)
        if s.dims:
            r = s.dims[::-1]; f["d0_size"] = r[0][0] // 4
            for i, (n, sd) in enumerate(r[1:], 1): f[f"d{i}_size"], f[f"d{i}_stride"] = n, sd // 4 - 1
            if len(r) < 3: f["d2_size"] = 0
        if s.it: f["iteration_size"], f["iteration_stride"] = s.it[0] - 1, s.it[1] // 4 - 1
        return f


def mem_tasks(s):
    """Tasks of one column: {(dir, channel): [(chain of MemBD, repeat)]} and the lock values to set first."""
    lay, _ = s.l2(); R, G, S, V = s.rounds, s.groups, s.slots, s.views()
    it = lambda n: (S, n) if S > 1 else None
    U = G * len(V)                                                   # uses of one patch plane per round
    JS, JO, JB = s.js, s.jo, 2 * M * s.co                             # J slots, drain channels, bytes of one slot
    jt = (JS, JB) if JS > 1 else None
    locks = {"wp0": 1, "wc0": 0, "wp1": 1, "wc1": 0, "je0": JS * JO, "je1": 0, "je2": 0, "je3": 0, "jf": 0}
    if JO > 1: locks.update(jg=0, jx=R + 1)                            # jx: always-free credit for the later MM2S5 BDs
    t = {}
    patch = lambda h, p: MemBD((f"pp{h}{p}", U), lay[f"p{h}{p}"], s.patch, None, (f"pc{h}{p}", U), it(s.patch))
    if "wc" in s.var:   # Ph2c: weight half q arrives on channel q (w0 queued before the patches), so both load at once
        t["S2MM", 0] = [([MemBD(("wp0", 1), lay["w0"], s.wt, None, ("wc0", R))], 0), ([patch("a", 0), patch("b", 0)], R - 1)]
        t["S2MM", 1] = [([MemBD(("wp1", 1), lay["w1"], s.wt, None, ("wc1", R))], 0)]
    else:
        t["S2MM", 0] = [([patch("a", 0), patch("b", 0)], R - 1)]
        t["S2MM", 1] = [([MemBD((f"wp{q}", 1), lay[f"w{q}"], s.wt, None, (f"wc{q}", R)) for q in (0, 1)], 0)]
    if s.rp > 1: t["S2MM", 1].append(([patch("a", 1), patch("b", 1)], R - 1))
    if s.res:
        NR = G * s.nres
        t["S2MM", 1].append(([MemBD((f"rp{h}", NR), lay[f"r{h}"], s.rtile, None, (f"rc{h}", NR), it(s.rtile)) for h in "ab"], R - 1))
    for h in "ab":
        for p in range(s.rp): locks[f"pp{h}{p}"], locks[f"pc{h}{p}"] = S * U, 0
        if s.res: locks[f"rp{h}"], locks[f"rc{h}"] = S * G * s.nres, 0
    for i, h in enumerate("ab"):
        ch = []
        for g in range(G):
            for p in range(s.rp):
                ch += [MemBD((f"pc{h}{p}", 1), lay[f"p{h}{p}"] + o, n, dm, (f"pp{h}{p}", 1), it(s.patch)) for o, n, dm in V]
            for ri in range(s.nres):     # residual bytes of group g: 2 * nb per pixel, K per A tile (bf16: one tile per half)
                ch.append(MemBD((f"rc{h}", 1), lay[f"r{h}"] + g * 2 * s.nb + ri * K, M * K, [(M, s.res.cpb), (K, 1)], (f"rp{h}", 1),
                                it(s.rtile)))
        t["MM2S", i] = [(ch, R - 1)]
    for q in (0, 1): t["MM2S", 2 + q] = [([MemBD((f"wc{q}", 1), lay[f"w{q}"], s.wt, None, (f"wp{q}", 1))], R - 1)]
    for r in range(4):                                                # rows [group][M][N] of core r -> J [tile][M][co]
        NB = s.nb; o = lay["j"] + (r // 2) * M * s.co + (r % 2) * NB
        t["S2MM", 2 + r] = [([MemBD((f"je{r}", JO if r == 0 else 1), o, G * M * NB, [(G, 2 * NB), (M, s.co), (NB, 1)],
                                    ("jf", 1) if r == 3 else (f"je{r + 1}", 1), jt)], R - 1)]
    if JO == 1: t["MM2S", 5] = [([MemBD(("jf", 1), lay["j"], JB, None, ("je0", 1), jt)], R - 1)]
    else:   # o2: top half rows of tiles a, b on MM2S5 (-> shim S2MM0), bottom halves on MM2S4 (-> S2MM1). Only MM2S5 takes
        # jf (from core 3); its first 16-byte BD hands a credit jg to MM2S4, so the two drains never race for jf.
        hb, j0 = M // 2 * s.co, lay["j"]
        # 1.5.0 wants an acquire with every release: the two later BDs take jx, which BD 2 gives back (jx starts at R + 1).
        t["MM2S", 5] = [([MemBD(("jf", 1), j0, 16, None, ("jg", 1), jt), MemBD(("jx", 1), j0 + 16, hb - 16, None, ("jx", 1), jt),
                          MemBD(("jx", 1), j0 + M * s.co, hb, None, ("je0", 1), jt)], R - 1)]
        t["MM2S", 4] = [([MemBD(("jg", 1), j0 + hb, 2 * hb, [(2, M * s.co), (M // 2, s.co), (s.co, 1)], ("je0", 1), jt)], R - 1)]
    return t, locks


def assign_bds(tasks):
    """BD ids: even channels 0-23, odd channels 24-47. Returns {(dir, ch): [(ids, chain, repeat)]}."""
    nxt, out = [0, hw.MEM_BDS_PER_PARITY], {}
    for key, ts in tasks.items():
        par = key[1] % 2; out[key] = []
        for chain, rep in ts:
            ids = list(range(nxt[par], nxt[par] + len(chain))); nxt[par] += len(chain)
            out[key].append((ids, chain, rep))
    assert nxt[0] <= hw.MEM_BDS_PER_PARITY and nxt[1] <= 2 * hw.MEM_BDS_PER_PARITY, f"memory-tile BDs per parity {nxt}"
    return out, (nxt[0], nxt[1] - hw.MEM_BDS_PER_PARITY)


def shim_xfers(s, c, arg):
    """Shim transfers of column c: (arg, symbol, bd id, offset, sizes, strides). The S2MM ones each get a wait.
    A grid walks the column's tiles: x tiles (outer, repeat dim), y tiles, rows of a tile, bytes of a row."""
    st, lx, ly, x = s.stride, s.tx - 1, s.ty - 1, []
    y0, x0 = s.org[c] if s.org else (0, c * s.tx * s.tv)

    def grid(sym, bid, t, base, step, rows, row_bytes):
        rs = t.sw * t.cpb; xs, ys = s.tv * step * t.cpb, s.th * step * rs
        x.append((arg[t.bo], sym, bid, base, (s.tx, s.ty, rows, row_bytes), (xs, ys, rs, 1)))
        if s.dup: x.append((arg[t.bo], sym, bid + 1, base + lx * xs + ly * ys, (1, 1, rows, row_bytes), (0, 0, rs, 1)))
    o, i, pl = s.out, s.inp, s.colplane(c)
    if s.jo == 1: grid(f"O{c}", 0, o, o.at(pl, y0, x0), 1, s.th, s.tv * o.cpb)
    else:                                                             # o2: top half rows on S2MM0, bottom half on S2MM1
        grid(f"O{c}", 0, o, o.at(pl, y0, x0), 1, s.th // 2, s.tv * o.cpb)
        grid(f"P{c}", 8, o, o.at(pl, y0 + s.th // 2, x0), 1, s.th // 2, s.tv * o.cpb)   # BD 8, 9: 5-6 are plane 1/residual
    wo = s.w_off + s.wpl.index(pl) * s.w_bytes
    if "wc" in s.var:   # Ph2c: w0 on MM2S0 (BD 7, before the input patches), w1 on MM2S1
        x.append(("w", f"A{c}", 7, wo, (1, 1, 1, s.wt), (0, 0, 0, 1))); x.append(("w", f"W{c}", 2, wo + s.wt, (1, 1, 1, s.wt), (0, 0, 0, 1)))
    else: x.append(("w", f"W{c}", 2, wo, (1, 1, 1, s.w_bytes), (0, 0, 0, 1)))
    pl0 = pl if (s.pool and s.cpl) else s.pl0                          # pooling: channel c -> c, plane by plane
    for p in range(s.rp):
        grid(f"A{c}" if p == 0 else f"W{c}", 3 if p == 0 else 5, i, i.at(pl0 + p, y0 * st - s.pad, x0 * st - s.pad), st, s.ph, s.pv * i.cpb)
    if s.res: grid(f"W{c}", 5, s.res, s.res.at(pl, y0, x0), 1, s.th, s.tv * s.res.cpb)
    return x


def bd_sig(b, bd, nxt, base=hw.MEM_DMA_OWN_BASE):
    """Everything the sequence writes for one memory-tile BD (column independent)."""
    return tuple(b.fields(bd, nxt).items()), (base + b.off) // 4


def bd_skip(bds, state):
    """Ph3 delta programming: the BD ids whose register content is already what the pass wants (the same write as the last
    one on this id, and the hardware iteration counter is back at 0 after this pass: executions % slots == 0).
    Updates state {bd id: signature or None (counter moved: unknown)} to the end of the pass."""
    skip, new = set(), {}
    for ts in bds.values():
        for ids, chain, rep in ts:
            for j, b in enumerate(chain):
                sig = bd_sig(b, ids[j], ids[j + 1] if j + 1 < len(chain) else None)
                whole = not b.it or (rep + 1) % b.it[0] == 0
                if whole and state.get(ids[j]) == sig: skip.add(ids[j])
                new[ids[j]] = sig if whole else None
    state.update(new)
    return skip


def lock_end(locks, bds):
    """Value of every memory-tile lock after all tasks of the pass ran: start value + releases - acquires (a task of
    repeat_count r runs its whole chain r + 1 times)."""
    v = dict(locks)
    for ts in bds.values():
        for ids, chain, rep in ts:
            for b in chain:
                if b.acq: v[b.acq[0]] -= b.acq[1] * (rep + 1)
                v[b.rel[0]] += b.rel[1] * (rep + 1)
    assert all(x >= 0 for x in v.values()), v
    return v


def emit_bds(d, c, bds, base=hw.MEM_DMA_OWN_BASE, skip=()):
    """npu.writebd + the base address (maskwrite32, as the toolchain does) for every BD of column c (not the ids in skip)."""
    for key, ts in bds.items():
        for ids, chain, rep in ts:
            for j, b in enumerate(chain):
                if ids[j] in skip: continue
                f = b.fields(ids[j], ids[j + 1] if j + 1 < len(chain) else None); f["column"] = c
                d.a("  aiex.npu.writebd {" + ", ".join(f"{k} = {v} : i32" for k, v in f.items()) + "}")
                adr = (c << hw.COL_SHIFT) | (hw.ROW_MEM << hw.ROW_SHIFT) | (hw.MEM_BD_BASE + ids[j] * hw.MEM_BD_STRIDE + 4)
                if toolchain.NPU_OPS_SSA:
                    for x in toolchain.maskwrite32(adr, (base + b.off) // 4, hw.MEM_BD_ADDR_MASK): d.a("  " + x)
                else: d.a(f"  aiex.npu.maskwrite32 {{address = {adr} : ui32, mask = {hw.MEM_BD_ADDR_MASK} : ui32, value = {(base + b.off) // 4} : ui32}}")


def set_lock(d, lock, v):
    pre, op = toolchain.lock_value(v)
    for x in pre: d.a("  " + x)
    d.a(f"  aiex.set_lock(%{lock}, {op})")


def emit_push(d, c, bds, direct=False):
    for (dr, ch), ts in bds.items():
        for ids, chain, rep in ts:
            if direct or toolchain.PUSH_QUEUE_DIRECT:
                # mlir-aie < 1.4.0: npu.push_queue keeps 4 bits of the BD id (shim BDs), so odd memory-tile
                # channels (BD 24-47) started at BD id - 16, an unwritten BD: the run hung. Write the register.
                adr = (c << hw.COL_SHIFT) | (hw.ROW_MEM << hw.ROW_SHIFT) | hw.MEM_QUEUE[dr, ch]
                for x in toolchain.write32(adr, (rep << 16) | ids[0]): d.a("  " + x)
            else:
                for x in toolchain.push_queue(c, hw.ROW_MEM, dr, ch, ids[0], rep): d.a("  " + x)


def emit_tasks(d, c, bds):
    """The same memory-tile tasks as aiex.dma_configure_task + dma_start_task: the toolchain writes the BDs, the base
    address and the queue. Used on >= 1.5.0 (toolchain.MEM_TASKS) and by probe `task` (docs/upstream-issues.md 2: 1.3.4
    leaves out the 0x80000 base on npu1, so on 1.3.4 the engine writes BDs and base itself: emit_bds, emit_push)."""
    for (dr, ch), ts in bds.items():
        for ids, chain, rep in ts:
            d.ntask = k = getattr(d, "ntask", 0) + 1; d.a(f"  %tk{c}_{k} = aiex.dma_configure_task(%m{c}, {dr}, {ch}) {{")
            d.live_tasks = getattr(d, "live_tasks", []) + [f"%tk{c}_{k}"]
            for j, b in enumerate(chain):
                if j: d.a(f"  ^b{j}:")
                (pa, va), (pr, vr) = toolchain.lock_value(b.acq[1] if b.acq else 1), toolchain.lock_value(b.rel[1])
                for x in pa + pr: d.a("    " + x)
                if b.acq: d.a(f"    aie.use_lock(%{b.acq[0]}_{c}, AcquireGreaterEqual, {va})")
                it = f", iteration = #aie.bd_iteration<size = {b.it[0]}, stride = {b.it[1]}, current = 0>" if b.it else ""
                d.a("    " + toolchain.dma_bd(f"L2_{c}", mem(hw.L2_BYTES), b.off, b.len, b.dims) + f" {{bd_id = {ids[j]} : i32{it}}}")
                d.a(f"    aie.use_lock(%{b.rel[0]}_{c}, Release, {vr})")
                d.a(f"    aie.next_bd ^b{j + 1}" if j + 1 < len(chain) else "    aie.end")
            d.a(f"  }} {{repeat_count = {rep} : i32}}"); d.a(f"  aiex.dma_start_task(%tk{c}_{k})")


PROBE_LOCKS = [f"x{n}_{k}" for n in "awo" for k in "pc"]
LOCK_ID.update({n: len(LOCKS) + i for i, n in enumerate(PROBE_LOCKS)})


def rt_probe(var, steps=36, outs=12):
    """One core through the memory tile (as mt_pass), memory-tile BDs written by the runtime sequence.
    var (comma list): setlock = lock values from the sequence; iter = one BD with 2 slots (BD iteration) instead of
    two BDs; base0 = base address without the own-memory offset; split2 = two queued tasks per A channel;
    shim3 = the input as three shim transfers on one channel; task = BDs and queue by dma_configure_task (toolchain
    lowering, decode only on 1.3.4); plain = none of these."""
    from design.tile import A_BYTES, OUT_BYTES
    v = var.split(","); d = Design(hw.NAME + "_1col"); add_fns(d)
    d.tile("s0", 0, hw.ROW_SHIM); d.tile("m0", 0, hw.ROW_MEM); d.tile("t", 0, hw.ROW_CORE0)
    d.buf("L2_0", "m0", hw.L2_BYTES, addr=0)
    size = dict(a=A_BYTES, w=W_BYTES, o=OUT_BYTES); n_ex = dict(a=steps, w=steps, o=outs); tasks, locks, off = {}, {}, 0
    for k, nm in enumerate("awo"):
        p, q = f"x{nm}_p", f"x{nm}_c"; z = size[nm]; locks[p], locks[q] = 2, 0
        d.lock_id(f"{p}_0", "m0", LOCK_ID[p], 0 if "setlock" in v else 2); d.lock_id(f"{q}_0", "m0", LOCK_ID[q], 0)
        if "iter" in v:
            f, g, rep = [MemBD((p, 1), off, z, None, (q, 1), (2, z))], [MemBD((q, 1), off, z, None, (p, 1), (2, z))], n_ex[nm] - 1
        else:
            f = [MemBD((p, 1), off + i * z, z, None, (q, 1)) for i in (0, 1)]
            g = [MemBD((q, 1), off + i * z, z, None, (p, 1)) for i in (0, 1)]; rep = n_ex[nm] // 2 - 1
        tasks["S2MM", k], tasks["MM2S", k] = [(f, rep)], [(g, rep)]; off += 2 * z
        if "split2" in v and nm == "a":                           # the same transfers as two queued tasks per channel
            h = (rep + 1) // 2
            tasks["S2MM", k] = [(f, h - 1), ([MemBD(b.acq, b.off, b.len, b.dims, b.rel, b.it) for b in f], rep - h)]
            tasks["MM2S", k] = [(g, h - 1), ([MemBD(b.acq, b.off, b.len, b.dims, b.rel, b.it) for b in g], rep - h)]
    for k in (0, 1): d.flow("s0", k, "m0", k); d.flow("m0", k, "t", k)
    d.flow("t", 0, "m0", 2); d.flow("m0", 2, "s0", 0)
    add_core(d, "t")
    for n, dr, k in (("A", "MM2S", 0), ("W", "MM2S", 1), ("O", "S2MM", 0)): d.shim(n, "s0", dr, k)
    sz = {"x": steps * A_BYTES, "w": steps * W_BYTES, "y": outs * OUT_BYTES}
    d.a("aie.runtime_sequence(" + ", ".join(f"%{n} : {mem(b)}" for n, b in sz.items()) + ") {")
    if "setlock" in v:
        for n, val in locks.items(): set_lock(d, f"{n}_0", val)
    bds, _ = assign_bds(tasks)
    if "task" in v: emit_tasks(d, 0, bds)
    else: emit_bds(d, 0, bds, 0 if "base0" in v else hw.MEM_DMA_OWN_BASE); emit_push(d, 0, bds)
    xs = [("y", "O", 0, 0, (1, 1, 1, sz["y"]), (0, 0, 0, 1)), ("w", "W", 1, 0, (1, 1, 1, sz["w"]), (0, 0, 0, 1)),
          ("x", "A", 2, 0, (1, 1, 1, sz["x"]), (0, 0, 0, 1))]
    if "shim3" in v:                                              # the input as three transfers on one shim channel
        t3 = steps // 3 * A_BYTES
        xs = xs[:2] + [("x", "A", 2 + i, i * t3, (1, 1, 1, t3), (0, 0, 0, 1)) for i in range(3)]
    for a, sym, bid, o, sz_, sd in xs:
        tok = ", issue_token = true" if sym == "O" else ""
        d.a(f"  aiex.npu.dma_memcpy_nd(%{a}[0, 0, 0, {o}][{', '.join(map(str, sz_))}][{', '.join(map(str, sd))}]) "
            f"{{id = {bid} : i64, metadata = @{sym}{tok}}} : {mem(sz[a])}")
    d.a("  aiex.npu.dma_wait {symbol = @O}"); d.a("}")
    d.rt = [dict(name=var, locks={f"{n}_0": x for n, x in locks.items()} if "setlock" in v else {},
                 tasks={("m0",) + k: [(ch, rep) for _, ch, rep in ts] for k, ts in bds.items()},
                 xfers=[(a, sym, o, sz_, sd) for a, sym, _, o, sz_, sd in xs], waits=["O"])]
    return d


def block_design(passes, sizes, name="block"):
    """One run for a list of passes. sizes: {"a": arena bytes, "w": weight bytes, "y": output bytes}."""
    cols = passes[0].cols; assert all(p.cols == cols for p in passes)
    d = Design(hw.NAME if cols == hw.COLS else f"{hw.NAME}_{cols}col"); add_fns(d); C, R = range(cols), range(hw.CORE_ROWS)
    for c in C:
        d.tile(f"s{c}", c, hw.ROW_SHIM); d.tile(f"m{c}", c, hw.ROW_MEM)
        for r in R: d.tile(f"t{c}{r}", c, hw.ROW_CORE0 + r)
    for c in C:
        m, sh = f"m{c}", f"s{c}"
        d.flow(sh, 0, m, 0); d.flow(sh, 1, m, 1); d.flow(m, 5, sh, 0)
        if passes[0].jo > 1: d.flow(m, 4, sh, 1)
        for r in R: d.flow(m, r // 2, f"t{c}{r}", 0); d.flow(m, 2 + r % 2, f"t{c}{r}", 1); d.flow(f"t{c}{r}", 0, m, 2 + r)
        d.buf(f"L2_{c}", m, hw.L2_BYTES, addr=0)
        for n in LOCKS: d.lock_id(f"{n}_{c}", m, LOCK_ID[n], 0)
        for r in R: add_core(d, f"t{c}{r}")
        for n, dr, k in (("A", "MM2S", 0), ("W", "MM2S", 1), ("O", "S2MM", 0)) + ((("P", "S2MM", 1),) if passes[0].jo > 1 else ()):
            d.shim(f"{n}{c}", sh, dr, k)
    arg = {"a": "a", "y": "y"}
    d.a("aie.runtime_sequence(" + ", ".join(f"%{n} : {mem(b)}" for n, b in sizes.items()) + ") {")
    d.rt, d.bd_use = [], {}
    pad = next((int(v[3:]) for v in passes[0].var if v.startswith("pad") and v[3:].isdigit()), 0)
    dl = "dl" in passes[0].var      # Ph3 delta programming: BDs and locks of a pass are written only when they differ from the
    bst, lst = {}, {}               # state the previous pass left (all columns run the same tasks); the first pass writes all
    for s in passes:
        s.check(); tasks, locks = mem_tasks(s); bds, use = assign_bds(tasks); d.bd_use[s.name] = use
        ph = dict(name=s.name, locks={}, tasks={}, xfers=[], waits=[])
        if dl:
            skip = bd_skip(bds, bst)
            sets = {n: v for n, v in locks.items() if lst.get(n) != v}; lst.update(lock_end(locks, bds))
            d.dl_stat = [a + b for a, b in zip(getattr(d, "dl_stat", [0, 0, 0, 0]), [len(sets), len(locks), len(skip), sum(len(ch) for ts in bds.values() for _, ch, _ in ts)])]
        else: skip, sets = (), locks
        for c in C:
            for n, v in sets.items(): set_lock(d, f"{n}_{c}", v); ph["locks"][f"{n}_{c}"] = v
            if pad and s.jo == 1:          # Ph2c probe padN: N extra writes per column of the unused lock jx (instruction cost)
                for _ in range(pad): set_lock(d, f"jx_{c}", 0)
        for c in C: ph["tasks"].update({(f"m{c}",) + k: [(ch, rep) for _, ch, rep in ts] for k, ts in bds.items()})
        if toolchain.MEM_TASKS and not dl:                            # >= 1.5.0: the toolchain writes BDs, base and queue
            for c in C: emit_tasks(d, c, bds)
        else:
            for c in C: emit_bds(d, c, bds, skip=skip)
            for c in C: emit_push(d, c, bds, direct=dl)
        xs = [x for c in C for x in shim_xfers(s, c, arg)]
        xs = [x for x in xs if x[1][0] in "OP"] + [x for x in xs if x[1][0] not in "OP"]   # outputs first, then weights, inputs
        per = {}
        for c in C:   # Ph1f hang: P (S2MM1) and the residual's duplicated tile (MM2S1) both used shim BD 6 in one pass
            ids = [x[2] for x in shim_xfers(s, c, arg)]; assert len(ids) == len(set(ids)), (s.name, "shim BD id reused", ids)
        for a, sym, bid, off, sz, sd in xs:
            per[sym] = per.get(sym, 0) + 1; assert per[sym] <= hw.TASK_QUEUE_DEPTH and bid < hw.SHIM_BDS
            assert sz[-1] % 4 == 0 and off % 4 == 0 and (sz[:3] == (1, 1, 1) or sz[-1] // 4 <= hw.DMA_MAX_WRAP)
            tok = ", issue_token = true" if sym[0] in "OP" else ""
            d.a(f"  aiex.npu.dma_memcpy_nd(%{a}[0, 0, 0, {off}][{', '.join(map(str, sz))}][{', '.join(map(str, sd))}]) "
                f"{{id = {bid} : i64, metadata = @{sym}{tok}}} : {mem(sizes[a])}")
            ph["xfers"].append((a, sym, off, sz, sd))
        for a, sym, *_ in xs:
            if sym[0] in "OP": d.a(f"  aiex.npu.dma_wait {{symbol = @{sym}}}"); ph["waits"].append(sym)
        # After the waits every memory-tile task of the pass has ended (design rule above): free them, so the next pass
        # may reuse their BD ids (1.5.0 refuses a BD id of a live task; dma_free_task emits no instruction).
        for t in getattr(d, "live_tasks", []): d.a(f"  aiex.dma_free_task({t})")
        d.live_tasks = []
        d.rt.append(ph)
    d.a("}")
    return d
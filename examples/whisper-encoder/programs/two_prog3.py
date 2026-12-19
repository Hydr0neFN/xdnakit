# SPDX-License-Identifier: Apache-2.0
"""T0b step 1 (second leg): two_prog.py plus W reuse in the memory tile. A GEMM column of type "g" (J, R, S):
the memory tile holds one W slab per core (S tiles = K/128 steps of one output tile); the slab is loaded from DDR once per group j and replayed R times
(R = number of A row blocks), so the W DDR traffic is divided by R. Locks: mwp{r} init R, mwc{r} init 0; S2MM BD acquires R from mwp, releases R to mwc;
MM2S BD acquires 1 from mwc, releases 1 to mwp. One slab buffer per core (no double buffer: the reload of a group stalls the column).
A column of type "s" is the old streaming column (two_prog.column). Host stream layout per "g" column (groups J, replays R, slab S):
x = J*R*S A tiles (order j, m, k); w = J*4*S W tiles (order j, core, k); y = J*R*4 out tiles (order j, m, core)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [ROOT, HERE]   # ROOT = xdnakit root (design/, devices/)
from devices import npu1 as hw                       # noqa: E402
from design.mlir import BD, Design                   # noqa: E402
from design.tile import A_BYTES, OUT_BYTES, W_BYTES  # noqa: E402
import core2                                         # noqa: E402
import two_prog as TP                                # noqa: E402

NC = hw.CORE_ROWS


def column_reuse(d, c, p, S, R, OPT=1):
    sh, m = f"s{c}", f"m{c}"
    d.tile(sh, c, hw.ROW_SHIM); d.tile(m, c, hw.ROW_MEM)
    T = [f"t{c}{r}" for r in range(NC)]
    for r, t in enumerate(T): d.tile(t, c, hw.ROW_CORE0 + r)
    for i in (0, 1): d.buf(f"ma{i}_{c}", m, A_BYTES)
    d.lock(f"map_{c}", m, 2); d.lock(f"mac_{c}", m, 0)
    SB = S * W_BYTES
    for r in range(NC):
        d.buf(f"mw{r}_{c}", m, SB)
        for i in (0, 1): d.buf(f"mo{r}{i}_{c}", m, OUT_BYTES)
        d.lock(f"mwp{r}_{c}", m, R); d.lock(f"mwc{r}_{c}", m, 0); d.lock(f"mop{r}_{c}", m, 2); d.lock(f"moc{r}_{c}", m, 0)
    for t in T: core2.add_core(d, t, p=p)
    ch = [("S2MM", 0, [BD((f"map_{c}", 1), f"ma{i}_{c}", A_BYTES, 0, A_BYTES, None, (f"mac_{c}", 1)) for i in (0, 1)]),
          ("MM2S", 0, [BD((f"mac_{c}", 1), f"ma{i}_{c}", A_BYTES, 0, A_BYTES, None, (f"map_{c}", 1)) for i in (0, 1)]),
          ("S2MM", 1, [BD((f"mwp{r}_{c}", R), f"mw{r}_{c}", SB, 0, SB, None, (f"mwc{r}_{c}", R)) for r in range(NC)])]
    for r in range(NC):
        ch.append(("MM2S", 1 + r, [BD((f"mwc{r}_{c}", 1), f"mw{r}_{c}", SB, 0, SB, None, (f"mwp{r}_{c}", 1))]))
        ch.append(("S2MM", 2 + r, [BD((f"mop{r}_{c}", 1), f"mo{r}{i}_{c}", OUT_BYTES, 0, OUT_BYTES, None, (f"moc{r}_{c}", 1)) for i in (0, 1)]))
    ch.append(("MM2S", 5, [BD((f"moc{r}_{c}", 1), f"mo{r}{i}_{c}", OUT_BYTES, 0, OUT_BYTES, None, (f"mop{r}_{c}", 1)) for i in (0, 1) for r in range(NC)]))
    d.dma("memtile_dma", m, ch)
    d.flow(sh, 0, m, 0); d.flow(sh, 1, m, 1); d.flow(m, 5, sh, 0)
    for r, t in enumerate(T):
        d.flow(m, 0, t, 0); d.flow(m, 1 + r, t, 1); d.flow(t, 0, m, 2 + r)
    for n, dr, k in ((f"A{c}", "MM2S", 0), (f"W{c}", "MM2S", 1), (f"O{c}", "S2MM", 0)): d.shim(n, sh, dr, k)


def column_p(d, c, p):
    """Row column with private data: the shim ch1 stream (4 data tiles per step, one per core) goes to each core's A port (core DMA 0),
    the shim ch0 stream (one parameter tile per step, broadcast) goes to the W port (core DMA 1). Host stream layout per column (steps S, outs O):
    x = S W-size parameter tiles; w = S x 4 data tiles (step-major); y = O x 4 out tiles (out-major, as column())."""
    sh, m = f"s{c}", f"m{c}"
    d.tile(sh, c, hw.ROW_SHIM); d.tile(m, c, hw.ROW_MEM)
    T = [f"t{c}{r}" for r in range(NC)]
    for r, t in enumerate(T): d.tile(t, c, hw.ROW_CORE0 + r)
    for i in (0, 1): d.buf(f"mb{i}_{c}", m, W_BYTES)
    d.lock(f"mbp_{c}", m, 2); d.lock(f"mbc_{c}", m, 0)
    for r in range(NC):
        for i in (0, 1): d.buf(f"mw{r}{i}_{c}", m, A_BYTES); d.buf(f"mo{r}{i}_{c}", m, OUT_BYTES)
        d.lock(f"mwp{r}_{c}", m, 2); d.lock(f"mwc{r}_{c}", m, 0); d.lock(f"mop{r}_{c}", m, 2); d.lock(f"moc{r}_{c}", m, 0)
    for t in T: core2.add_core(d, t, p=p)
    ch = [("S2MM", 0, [BD((f"mbp_{c}", 1), f"mb{i}_{c}", W_BYTES, 0, W_BYTES, None, (f"mbc_{c}", 1)) for i in (0, 1)]),
          ("MM2S", 0, [BD((f"mbc_{c}", 1), f"mb{i}_{c}", W_BYTES, 0, W_BYTES, None, (f"mbp_{c}", 1)) for i in (0, 1)]),
          ("S2MM", 1, [BD((f"mwp{r}_{c}", 1), f"mw{r}{i}_{c}", A_BYTES, 0, A_BYTES, None, (f"mwc{r}_{c}", 1)) for i in (0, 1) for r in range(NC)])]
    for r in range(NC):
        ch.append(("MM2S", 1 + r, [BD((f"mwc{r}_{c}", 1), f"mw{r}{i}_{c}", A_BYTES, 0, A_BYTES, None, (f"mwp{r}_{c}", 1)) for i in (0, 1)]))
        ch.append(("S2MM", 2 + r, [BD((f"mop{r}_{c}", 1), f"mo{r}{i}_{c}", OUT_BYTES, 0, OUT_BYTES, None, (f"moc{r}_{c}", 1)) for i in (0, 1)]))
    ch.append(("MM2S", 5, [BD((f"moc{r}_{c}", 1), f"mo{r}{i}_{c}", OUT_BYTES, 0, OUT_BYTES, None, (f"mop{r}_{c}", 1)) for i in (0, 1) for r in range(NC)]))
    d.dma("memtile_dma", m, ch)
    d.flow(sh, 0, m, 0); d.flow(sh, 1, m, 1); d.flow(m, 5, sh, 0)
    for r, t in enumerate(T):
        d.flow(m, 0, t, 1); d.flow(m, 1 + r, t, 0); d.flow(t, 0, m, 2 + r)
    for n, dr, k in ((f"A{c}", "MM2S", 0), (f"W{c}", "MM2S", 1), (f"O{c}", "S2MM", 0)): d.shim(n, sh, dr, k)


def design3(cfg):
    """cfg: {col: ("g", J, R, S, OPR) reuse GEMM | ("s", steps, outs) streaming GEMM | ("r", steps, outs) streaming row program (A broadcast) | ("p", steps, outs) row program, private data}. Returns (Design, sizes, offsets {col: (x, w, y)})."""
    d = Design(hw.NAME)
    core2.add_fns(d, "conv_", "g.o"); core2.add_fns(d, "row_", "r.o")
    off, tot, nb = {}, [0, 0, 0], {}
    for c in range(hw.COLS):
        k = cfg[c]; row = k[0] == "r"
        if k[0] == "g": J, R, S, OPR = k[1:]; column_reuse(d, c, "conv_", S, R); nb[c] = (J * R * S * A_BYTES, J * NC * S * W_BYTES, J * R * OPR * NC * OUT_BYTES)
        elif k[0] == "p": column_p(d, c, "row_"); nb[c] = (k[1] * W_BYTES, k[1] * NC * A_BYTES, k[2] * NC * OUT_BYTES)
        else: TP.column(d, c, "row_" if row else "conv_"); nb[c] = (k[1] * A_BYTES, k[1] * NC * W_BYTES, k[2] * NC * OUT_BYTES)
        off[c] = tuple(tot); tot = [tot[i] + nb[c][i] for i in range(3)]
    sz = dict(x=tot[0], w=tot[1], y=tot[2]); xf, waits = [], []
    lin = lambda a, s, i, o, n, tok: (a, s, i, o, (1, 1, 1, n), (0, 0, 0, 1), tok)
    for c in range(hw.COLS):
        ox, ow, oy = off[c]; bx, bw, by = nb[c]
        xf += [lin("y", f"O{c}", 0, oy, by, True), lin("w", f"W{c}", 1, ow, bw, False), lin("x", f"A{c}", 2, ox, bx, False)]
        waits.append(f"O{c}")
    d.sequence(sz, xf, waits)
    return d, sz, off

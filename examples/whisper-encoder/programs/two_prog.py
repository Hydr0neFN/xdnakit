# SPDX-License-Identifier: Apache-2.0
"""T0b step 1: one xclbin, 4 columns of (shim, memory tile, 4 cores). Columns 0-2 run the GEMM program (12 cores, symbols conv_*, g.o),
column 3 the row-op program (4 cores, symbols row_*, r.o). Per column: A is read once and broadcast by the memory tile to its 4 cores,
W goes to one core each (ring of 2 slots per core), every core's output tile goes through the memory tile to the shim (round robin).
Host stream layout per column (steps S, outs O): x = S A tiles; w = S x 4 W tiles (step-major: tile s of core 0..3); y = O x 4 out tiles (out-major)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [ROOT, HERE]   # ROOT = xdnakit root (design/, devices/)
from devices import npu1 as hw                       # noqa: E402
from design.mlir import BD, Design                   # noqa: E402
from design.tile import A_BYTES, OUT_BYTES, W_BYTES  # noqa: E402
import core2                                         # noqa: E402

GEMM_COLS, ROW_COLS = (0, 1, 2), (3,)
NC = hw.CORE_ROWS                                    # cores per column


def column(d, c, p):
    sh, m = f"s{c}", f"m{c}"
    d.tile(sh, c, hw.ROW_SHIM); d.tile(m, c, hw.ROW_MEM)
    T = [f"t{c}{r}" for r in range(NC)]
    for r, t in enumerate(T): d.tile(t, c, hw.ROW_CORE0 + r)
    for n, size in (("a", A_BYTES),):
        for i in (0, 1): d.buf(f"m{n}{i}_{c}", m, size)
        d.lock(f"m{n}p_{c}", m, 2); d.lock(f"m{n}c_{c}", m, 0)
    for r in range(NC):
        for i in (0, 1): d.buf(f"mw{r}{i}_{c}", m, W_BYTES); d.buf(f"mo{r}{i}_{c}", m, OUT_BYTES)
        d.lock(f"mwp{r}_{c}", m, 2); d.lock(f"mwc{r}_{c}", m, 0); d.lock(f"mop{r}_{c}", m, 2); d.lock(f"moc{r}_{c}", m, 0)
    for t in T: core2.add_core(d, t, p=p)
    ch = [("S2MM", 0, [BD((f"map_{c}", 1), f"ma{i}_{c}", A_BYTES, 0, A_BYTES, None, (f"mac_{c}", 1)) for i in (0, 1)]),
          ("MM2S", 0, [BD((f"mac_{c}", 1), f"ma{i}_{c}", A_BYTES, 0, A_BYTES, None, (f"map_{c}", 1)) for i in (0, 1)]),
          ("S2MM", 1, [BD((f"mwp{r}_{c}", 1), f"mw{r}{i}_{c}", W_BYTES, 0, W_BYTES, None, (f"mwc{r}_{c}", 1)) for i in (0, 1) for r in range(NC)])]
    for r in range(NC):
        ch.append(("MM2S", 1 + r, [BD((f"mwc{r}_{c}", 1), f"mw{r}{i}_{c}", W_BYTES, 0, W_BYTES, None, (f"mwp{r}_{c}", 1)) for i in (0, 1)]))
        ch.append(("S2MM", 2 + r, [BD((f"mop{r}_{c}", 1), f"mo{r}{i}_{c}", OUT_BYTES, 0, OUT_BYTES, None, (f"moc{r}_{c}", 1)) for i in (0, 1)]))
    ch.append(("MM2S", 5, [BD((f"moc{r}_{c}", 1), f"mo{r}{i}_{c}", OUT_BYTES, 0, OUT_BYTES, None, (f"mop{r}_{c}", 1)) for i in (0, 1) for r in range(NC)]))
    d.dma("memtile_dma", m, ch)
    d.flow(sh, 0, m, 0); d.flow(sh, 1, m, 1); d.flow(m, 5, sh, 0)
    for r, t in enumerate(T):
        d.flow(m, 0, t, 0); d.flow(m, 1 + r, t, 1); d.flow(t, 0, m, 2 + r)
    for n, dr, k in ((f"A{c}", "MM2S", 0), (f"W{c}", "MM2S", 1), (f"O{c}", "S2MM", 0)): d.shim(n, sh, dr, k)


def design(shape):
    """shape: {col: (steps, outs)}. Returns (Design, sizes {x, w, y} in bytes, offsets {col: (x, w, y)})."""
    d = Design(hw.NAME)
    core2.add_fns(d, "conv_", "g.o"); core2.add_fns(d, "row_", "r.o")
    for c in range(hw.COLS): column(d, c, "conv_" if c in GEMM_COLS else "row_")
    off, tot = {}, [0, 0, 0]
    for c in range(hw.COLS):
        S, O = shape[c]; off[c] = tuple(tot); tot[0] += S * A_BYTES; tot[1] += S * NC * W_BYTES; tot[2] += O * NC * OUT_BYTES
    sz = dict(x=tot[0], w=tot[1], y=tot[2]); xf, waits = [], []
    lin = lambda a, s, i, o, n, tok: (a, s, i, o, (1, 1, 1, n), (0, 0, 0, 1), tok)
    for c in range(hw.COLS):
        S, O = shape[c]; ox, ow, oy = off[c]
        xf += [lin("y", f"O{c}", 0, oy, O * NC * OUT_BYTES, True), lin("w", f"W{c}", 1, ow, S * NC * W_BYTES, False), lin("x", f"A{c}", 2, ox, S * A_BYTES, False)]
        waits.append(f"O{c}")
    d.sequence(sz, xf, waits)
    return d, sz, off

# SPDX-License-Identifier: Apache-2.0
"""E2: design3 for all-"g" columns with optional A broadcast: bc=True streams A once from the column-0 shim and multicasts it
(aie.flow with one source, 4 memtile destinations) to the 4 columns, which then share one A (N split across columns). Requires equal J per column."""
import sys, os
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import two_prog3 as TP, core2
from design.mlir import Design
from design.tile import A_BYTES, W_BYTES, OUT_BYTES
from devices import npu1 as hw
NC = 4
class BDesign(Design):
    bc = False
    def flow(self, a, i, b, j):
        if self.bc and a in ("s1", "s2", "s3") and i == 0: a = "s0"
        super().flow(a, i, b, j)
    def shim(self, n, t, d, c):
        if self.bc and n in ("A1", "A2", "A3"): return
        super().shim(n, t, d, c)
def design4(cfg, bc=False):
    """cfg: {col: ("g", J, R, S, OPR)}. Returns (Design, sizes, offsets {col: (x, w, y)})."""
    d = BDesign(hw.NAME); d.bc = bc
    core2.add_fns(d, "conv_", "g.o"); core2.add_fns(d, "row_", "r.o")
    off, tot, nb = {}, [0, 0, 0], {}
    if bc: assert len({cfg[c][1:] for c in range(hw.COLS)}) == 1, "broadcast needs equal J, R, S per column"
    for c in range(hw.COLS):
        _, J, R, S, OPR = cfg[c]; TP.column_reuse(d, c, "conv_", S, R)
        nb[c] = (J * R * S * A_BYTES, J * NC * S * W_BYTES, J * R * OPR * NC * OUT_BYTES)
        off[c] = (0 if bc else tot[0], tot[1], tot[2]); tot = [tot[0] + (nb[c][0] if not bc or c == 0 else 0), tot[1] + nb[c][1], tot[2] + nb[c][2]]
    sz = dict(x=tot[0], w=tot[1], y=tot[2]); xf, waits = [], []
    lin = lambda a, s, i, o, n, tok: (a, s, i, o, (1, 1, 1, n), (0, 0, 0, 1), tok)
    for c in range(hw.COLS):
        ox, ow, oy = off[c]; bx, bw, by = nb[c]
        xf += [lin("y", f"O{c}", 0, oy, by, True), lin("w", f"W{c}", 1, ow, bw, False)]
        if not bc or c == 0: xf.append(lin("x", f"A{c}", 2, ox, bx, False))
        waits.append(f"O{c}")
    d.sequence(sz, xf, waits)
    return d, sz, off

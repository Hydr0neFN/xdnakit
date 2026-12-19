# SPDX-License-Identifier: Apache-2.0
"""T0c: two_prog3.design3 plus on-device re-layout.
 ("pl", S)               row program column (core DMAs linear: the A stream is the L1 image, the out stream is the L1 4 KB halves; no 8-byte-unit permutation),
                         out chain core-first, so the out stream is row-pair tiles g = 4 s + r of 8 KB back to back = a matrix [q][4 KB] (S / P of attention) with plain
                         linear transfers. Host stream layout: x = S params tiles, w = S x 4 data tiles (tile g = 4 s + r), y = S x 4 x 8 KB.
 ("pg", S, O, wpat, ypat) GEMM column with private A and shared W (column_p with the GEMM program): per step 1 W tile (broadcast, from x) and 4 A tiles
                         (private, from w), O out tiles per core. wpat / ypat: lists of (offset, sizes[4], strides[4]) shim access patterns (bytes) on the w / y
                         argument, at most QD each (no waits between them); they replace the linear A / out transfers: the private A tiles are read
                         straight out of a matrix, the out tiles are written straight into a matrix.
Other types as design3 (g s r p)."""
import os, sys, inspect
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [ROOT, HERE]   # ROOT = xdnakit root (design/, devices/)
from devices import npu1 as hw                       # noqa: E402
from design.mlir import Design, mem                  # noqa: E402
from design.tile import A_BYTES, OUT_BYTES, W_BYTES  # noqa: E402
import core2, core4                                  # noqa: E402
import two_prog as TP                                # noqa: E402
import two_prog3 as TP3                              # noqa: E402

NC = hw.CORE_ROWS
QD = 4                                               # shim channel task queue depth
BDS = dict(O=(0, 3, 4, 5), W=(1, 6, 7, 8))           # BD ids per channel for patterned transfers (A shim symbol keeps id 2)


def _column_p4():
    """two_prog3.column_p with core4.add_core (lin flag) and an out chain order flag (core-first), via the source of column_p."""
    src = inspect.getsource(TP3.column_p).replace("def column_p(d, c, p):", "def column_p4(d, c, p, lin, cf):").replace("core2.add_core(d, t, p=p)", "core4.add_core(d, t, p=p, lin=lin)")
    out = []
    for l in src.split("\n"):
        if '("MM2S", 5,' in l:
            l = l.replace("for i in (0, 1) for r in range(NC)]", "for (i, r) in ([(i, r) for r in range(NC) for i in (0, 1)] if cf else [(i, r) for i in (0, 1) for r in range(NC)])]"); assert "if cf" in l
        out.append(l)
    ns = {}; exec("\n".join(out), {**TP3.__dict__, "core4": core4}, ns); return ns["column_p4"]


column_p4 = _column_p4()
ext = lambda o, sz, st: o + sum((n - 1) * s for n, s in zip(sz, st)) + 1       # last byte + 1 of a pattern


def design3(cfg):
    d = Design(hw.NAME)
    core2.add_fns(d, "conv_", "g.o"); core2.add_fns(d, "row_", "r.o")
    off, tot, nb, pat = {}, [0, 0, 0], {}, {}
    for c in range(hw.COLS):
        k = cfg[c]
        if k[0] == "g": J, R, S, OPR = k[1:]; TP3.column_reuse(d, c, "conv_", S, R); nb[c] = (J * R * S * A_BYTES, J * NC * S * W_BYTES, J * R * OPR * NC * OUT_BYTES)
        elif k[0] == "p": TP3.column_p(d, c, "row_"); nb[c] = (k[1] * W_BYTES, k[1] * NC * A_BYTES, k[2] * NC * OUT_BYTES)
        elif k[0] == "pl": column_p4(d, c, "row_", True, True); nb[c] = (k[1] * W_BYTES, k[1] * NC * A_BYTES, k[1] * 2 * NC * OUT_BYTES)
        elif k[0] == "pg": column_p4(d, c, "conv_", False, False); nb[c] = (k[1] * W_BYTES, k[1] * NC * A_BYTES, k[2] * NC * OUT_BYTES); pat[c] = k[3:5]
        else: TP.column(d, c, "row_" if k[0] == "r" else "conv_"); nb[c] = (k[1] * A_BYTES, k[1] * NC * W_BYTES, k[2] * NC * OUT_BYTES)
        off[c] = tuple(tot); tot = [tot[i] + nb[c][i] for i in range(3)]
    sz = dict(x=tot[0], w=tot[1], y=tot[2])
    for wp, yp in pat.values():
        for o, s, st in wp: sz["w"] = max(sz["w"], ext(o, s, st))
        for o, s, st in yp: sz["y"] = max(sz["y"], ext(o, s, st))
    lin = lambda a, s, i, o, n, tok: (a, s, i, o, (1, 1, 1, n), (0, 0, 0, 1), tok)
    xf, waits = [], []
    for c in range(hw.COLS):
        ox, ow, oy = off[c]; bx, bw, by = nb[c]
        if c in pat:
            wp, yp = pat[c]; assert len(wp) <= QD and len(yp) <= QD
            xf += [("y", f"O{c}", BDS["O"][k], o, s, st, True) for k, (o, s, st) in enumerate(yp)]
            xf += [("w", f"W{c}", BDS["W"][k], o, s, st, False) for k, (o, s, st) in enumerate(wp)]; waits += [f"O{c}"] * len(yp)
        else: xf += [lin("y", f"O{c}", 0, oy, by, True), lin("w", f"W{c}", 1, ow, bw, False)]; waits.append(f"O{c}")
        xf.append(lin("x", f"A{c}", 2, ox, bx, False))
    d.sequence(sz, xf, waits)
    return d, sz, off

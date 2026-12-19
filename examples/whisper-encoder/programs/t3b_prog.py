# SPDX-License-Identifier: Apache-2.0
"""T3b: v4 chain designs. The T3a/T3a2 E2c-structure passes (QKV, FC1: static design "x"; O-proj: static design "o") with their runtime sequences re-pointed at the
production buffers of the v3 chain (weights BO = slot BO of the layer x1/x2 slab, data BO = bd1 / bd2), so no host copy sits between the passes.
Kernel args as production: (x = weights BO, w = data BO, y = data BO). The numerics are the production kernels (bit-identical to v3 by construction).
 x_qkv: A = lay1.XN rows, W = x1 tiles 1..660 (identity order t = 16c+4j+r), out = lay1.Q/K/V.
 x_fc1: A = lay2.XN2, W = x2 slot tiles at lay2.xf10 (tile (20c+4j+r)*11), out = lay2.Hm (blocked).
 o:     A = [lay2.Oq rows, residual lay2.X], W = repacked 13-tile groups (own BO), out = lay2.X1."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [ROOT, HERE]   # ROOT = xdnakit root (design/, devices/)
import t3a2_prog as P2
import t0f_two_prog as TP0
import two_prog6 as T6
from two_prog6 import QROW, MAT, L
from design.tile import W_BYTES
from devices import npu1 as hw
NC = hw.CORE_ROWS
Q8T = 1408
QKV_J = P2.QKV_J
FC1_J, S, R = 5, 11, 24
O_J, O_R, O_S = P2.O_J, P2.O_R, P2.O_S


def static_design(name):
    """name x | o: the t3a2 column design with all columns at J = 5 (same static config for the QKV and FC1 sequences); the sequence is added by the caller."""
    P2.CFG["mode"] = "qkv" if name == "x" else "o"
    P2.P4.OPT.update(rb="mem", hs=0); P2.core2.L1_MAP = dict(P2.P4._L1)
    P2.TP.column_reuse = P2.column_t3a2
    P2.e2_prog.BDesign.sequence = lambda self, *a, **k: None
    s, r = (S, R) if name == "x" else (O_S, O_R)
    d, _, _ = P2.e2_prog.design4({c: ("g", 5, r, s, 2) for c in range(hw.COLS)}, False)
    return d


def seq_qkv():
    lay = TP0.Lay1(); args = dict(x=lay.xsz, w=lay.dsz, y=lay.dsz); s = T6.Seq(args)
    wc = [QKV_J[c] * NC * S * W_BYTES for c in range(hw.COLS)]; wo = [sum(wc[:c]) for c in range(hw.COLS)]
    for c in range(hw.COLS): s.push("x", f"W{c}", "W", W_BYTES + wo[c], (1, 1, 1, wc[c]), (0, 0, 0, 1), False)
    for j in range(max(QKV_J)):
        for c in range(hw.COLS):
            if j >= QKV_J[c]: continue
            t = 16 * c + 4 * j
            s.push("w", f"A{c}", "A", lay.XN, (R, S, 64, 128), (64 * Q8T, 128, Q8T, 1), False)
            s.push("y", f"O{c}", "O", lay.Q + (t // 20) * MAT + (t % 20) * 128, (R, NC, 64, 128), (64 * QROW, 128, QROW, 1), True)
    s.barrier(); return args, s.items


def seq_fc1():
    lay = TP0.Lay2(20); J = FC1_J; NTILE = 80; TPC = 4 * J; wsz = J * NC * S * W_BYTES
    args = dict(x=lay.xsz, w=lay.dsz, y=lay.dsz); s = T6.Seq(args)
    for c in range(hw.COLS): s.push("x", f"W{c}", "W", lay.xf10 + c * wsz, (1, 1, 1, wsz), (0, 0, 0, 1), False)
    def push_j(j):
        for c in range(hw.COLS):
            s.push("w", f"A{c}", "A", lay.XN2, (R, S, 64, 128), (64 * Q8T, 128, Q8T, 1), False)
            s.push("y", f"O{c}", "O", lay.Hm + (TPC * c + 4 * j) * 8192, (R, NC, 4, 2048), (NTILE * 8192, 8192, 2048, 1), True)
    q = 4                                                                          # shim channel task queue depth (as t3a)
    for j in range(min(q, J)): push_j(j)
    if J > q:
        for c in range(hw.COLS): s.items.append(("w", f"O{c}")); s.waits.remove(f"O{c}")
        for j in range(q, J): push_j(j)
    s.barrier(); return args, s.items


def seq_o():
    lay = TP0.Lay2(20); J = O_J; wsz = J * NC * O_S * W_BYTES
    args = dict(x=wsz, w=lay.dsz, y=lay.dsz); s = T6.Seq(args)
    for c in range(hw.COLS): s.push("x", f"W{c}", "W", 0, (1, 1, 1, wsz), (0, 0, 0, 1), False)
    na = [0] * hw.COLS
    def pa(c, off, sz, st):
        if na[c] >= 4: s.items.append(("w", f"A{c}"))                       # at most 4 A transfers in flight per column (task queue depth)
        s.push("w", f"A{c}", "A", off, sz, st, True); s.waits.remove(f"A{c}"); na[c] += 1
    for j in range(J):
        for c in range(hw.COLS): s.push("y", f"O{c}", "O", lay.X1 + (O_R * c * 64) * QROW + 4 * j * 128, (O_R, NC, 64, 128), (64 * QROW, 128, QROW, 1), True)
        for qb in range(O_R):
            for c in range(hw.COLS):
                qg = O_R * c + qb
                pa(c, lay.Oq + qg * 64 * Q8T, (1, 11, 64, 128), (0, 128, Q8T, 1))
                pa(c, lay.X + qg * 64 * QROW + 4 * j * 128, (1, NC, 64, 128), (0, 128, QROW, 1))
    s.barrier()
    for c in range(hw.COLS): s.items += [("w", f"A{c}")] * min(na[c], 4)
    return args, s.items


def build_design(name):
    d = static_design("o" if name == "o" else "x")
    args, items = {"x_qkv": seq_qkv, "x_fc1": seq_fc1, "o": seq_o}[name]()
    T6.emit(d, args, items); return d, args

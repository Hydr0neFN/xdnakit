# SPDX-License-Identifier: Apache-2.0
"""T0c step 2: the whole attention of one layer in ONE runtime sequence, one xclbin: column 0 = softmax row program (linear cores), columns 1-3 = GEMM columns with
private A and shared W (QK^T, PV; "pg"). Head pipeline inside the sequence, with dma_wait barriers between steps t = 0 .. H+1:
  QK(t) on the GEMM columns (A = Q block read out of the Q matrix, W = K packed tiles, S written into slot t % 3 of the S/P matrices),
  softmax(t-1) on column 0 (in place on slot (t-1) % 3), PV(t-2) on the GEMM columns (A = P read out of slot, W = V packed tiles, O written into the O matrix, head column).
Every transfer is a shim access pattern or a linear transfer; the host writes only the packed K / V tiles (x) and the Q matrix. Args: x = W tiles (params tiles, K/V packed),
w and y = the same data buffer D (Q matrix, S/P slots, O matrix); the runner passes one BO for both."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [ROOT, HERE]   # ROOT = xdnakit root (design/, devices/)
from devices import npu1 as hw                       # noqa: E402
from design.mlir import Design, mem                  # noqa: E402
from design.tile import W_BYTES                      # noqa: E402
import core2                                         # noqa: E402
import two_prog4 as TP4                              # noqa: E402

NC, QD = hw.CORE_ROWS, TP4.QD
L, QROW, SROW, SLOT = 1536, 2560, 4096, 1536 * 4096          # Q / O matrix row bytes, S/P row bytes, one S/P slot
ID = dict(O=(0, 3, 4, 5), W=(1, 6, 7, 8), A=(2, 9, 10, 11))
WT = 24 * W_BYTES                                             # 24 packed tiles
PARAMS_B = 192 * W_BYTES


class Lay:
    """byte offsets. x: [softmax params x192][per head: K tiles 24, V tiles 24]; D: [Q matrix][O matrix][S/P slot 0..2]."""
    def __init__(s, heads):
        s.H = heads; s.xk = lambda h: PARAMS_B + h * 2 * WT; s.xv = lambda h: PARAMS_B + h * 2 * WT + WT; s.xsz = PARAMS_B + heads * 2 * WT
        s.Q, s.O, s.S = 0, L * QROW, 2 * L * QROW; s.slot = lambda k: s.S + (k % 3) * SLOT; s.dsz = s.S + 3 * SLOT


def design_att(heads=20, repeat0=True, cf=True):
    lay = Lay(heads); d = Design(hw.NAME)
    core2.add_fns(d, "conv_", "g.o"); core2.add_fns(d, "row_", "r.o")
    TP4.column_p4(d, 0, "row_", True, True)
    for c in (1, 2, 3): TP4.column_p4(d, c, "conv_", False, cf)
    args = dict(x=lay.xsz, w=lay.dsz, y=lay.dsz); items = []; rot = {}
    def push(arg, sym, kind, off, sz, st, tok):
        k = rot.get(sym, 0); rot[sym] = k + 1; items.append(("x", (arg, sym, ID[kind][k % QD], off, sz, st, tok)))
    lin = lambda n: ((1, 1, 1, n), (0, 0, 0, 1))
    for t in range(heads + 2):
        waits = []
        for c in (1, 2, 3):
            for op, h in (("qk", t), ("pv", t - 2)):
                if not 0 <= h < heads: continue
                for u in (0, 1):
                    qb0 = (c - 1) * 8 + 4 * u
                    if op == "qk":
                        a = (lay.Q + qb0 * 64 * QROW + h * 128, (24, 4, 64, 128), (0 if repeat0 else 128, 64 * QROW, QROW, 1)); o = (lay.slot(h) + qb0 * 64 * SROW, (24, 4, 64, 128), (128, 64 * SROW, SROW, 1))
                        xo = lay.xk(h)
                    else:
                        a = (lay.slot(h) + qb0 * 64 * SROW, (24, 4, 64, 128), (128, 64 * SROW, SROW, 1)); o = (lay.O + qb0 * 64 * QROW + h * 128, (1, 4, 64, 128), (0, 64 * QROW, QROW, 1))
                        xo = lay.xv(h)
                    push("y", f"O{c}", "O", o[0], o[1], o[2], True); waits.append(f"O{c}")
                    push("w", f"W{c}", "W", a[0], a[1], a[2], False)
                    push("x", f"A{c}", "A", xo, *lin(WT), False)
        if 1 <= t <= heads:
            h = t - 1; sl = lay.slot(h)
            push("y", "O0", "O", sl, *lin(SLOT), True); waits.append("O0"); push("w", "W0", "W", sl, *lin(SLOT), False); push("x", "A0", "A", 0, *lin(PARAMS_B), False)
        items += [("w", w) for w in waits]
    d.seq = (args, items, [])
    d.a("aie.runtime_sequence(" + ", ".join(f"%{n} : {mem(b)}" for n, b in args.items()) + ") {")
    for kind, it in items:
        if kind == "w": d.a(f"  aiex.npu.dma_wait {{symbol = @{it}}}"); continue
        arg, sym, i, o, sizes, strides, tok = it
        assert sizes[-1] % 4 == 0 and o % 4 == 0 and all(x % 4 == 0 for x in strides[:3])
        d.a(f"  aiex.npu.dma_memcpy_nd(%{arg}[0, 0, 0, {o}][{', '.join(map(str, sizes))}][{', '.join(map(str, strides))}]) "
            f"{{id = {i} : i64, metadata = @{sym}{', issue_token = true' if tok else ''}}} : {mem(args[arg])}")
    d.a("}")
    return d, args, lay

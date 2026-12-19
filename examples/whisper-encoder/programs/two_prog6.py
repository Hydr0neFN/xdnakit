# SPDX-License-Identifier: Apache-2.0
"""T0d: bf16 whole encoder layer on the NPU in two xclbins (two contexts), no new kernels.
 xclbin 1 "tLNQ":  LN1 (row program, col 0) -> QKV GEMM (cols 1-3, bf16, bias in the first step)         -> Q K V matrices.
 (host: read K, V; pack K/V W tiles; write them and the Q matrix into xclbin 2)
 xclbin 2 "tRest": attention (as two_prog5) -> O proj (+ residual step) -> LN2 -> FC1 (GELU) -> FC2 (+ residual step) -> X2.
All GEMM passes are PV-style: per output tile (64 channels) j, per column c (1-3), per u (0,1): A = (ks steps, 4 row blocks of 64 tokens, 64 rows, 128 B) shim pattern from a
row-major bf16 matrix, W = ks (+1) packed tiles from x (broadcast), out = one (4, 64, 128 B) pattern. Row program (LN): 3 rows of 1280 per 8 KB tile, tiles read / written
with stride 7680 B (the 512 B tail of tile g is overwritten by tile g+1)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [ROOT, HERE]   # ROOT = xdnakit root (design/, devices/)
from devices import npu1 as hw                       # noqa: E402
from design.mlir import Design, mem                  # noqa: E402
from design.tile import W_BYTES                      # noqa: E402
import core2                                         # noqa: E402
import two_prog4 as TP4                              # noqa: E402
from two_prog5 import L, QROW, SROW, SLOT, ID, WT, PARAMS_B, QD   # noqa: E402

HROW, PAD, LNT = 10240, 8192, 512            # FC1 output row bytes, matrix tail pad, LN tiles (3 rows each)
MAT = L * QROW + PAD
KS = dict(qkv=20, o=20, fc1=20, fc2=80)      # K steps (64 in-channels each)
NT = dict(qkv=60, o=20, fc1=80, fc2=20)      # output tiles (64 channels each)
LNP = ((1, LNT, 4, 2048), (0, 7680, 2048, 1))  # LN data pattern (sizes, strides), bytes


class Lay1:
    """x: [LN1 tile][QKV tiles j*20+kb]; D: X, XN, Q, K, V matrices (each MAT bytes)."""
    def __init__(s):
        s.wq = lambda j: W_BYTES + j * KS["qkv"] * W_BYTES; s.xsz = W_BYTES + NT["qkv"] * KS["qkv"] * W_BYTES
        s.X, s.XN, s.Q, s.K, s.V = (i * MAT for i in range(5)); s.dsz = 5 * MAT


class Lay2:
    """x: [softmax params 192 tiles][K/V per head][LN2 tile][O tiles j*21+t][FC1 tiles j*20+kb][FC2 tiles j*81+t]; D: X, X1, XN2, Q, O, X2, H, S/P slots."""
    def __init__(s, heads=20):
        s.H = heads; s.xk = lambda h: PARAMS_B + h * 2 * WT; s.xv = lambda h: PARAMS_B + h * 2 * WT + WT
        s.xln = PARAMS_B + heads * 2 * WT; s.xo0 = s.xln + W_BYTES; s.xo = lambda j: s.xo0 + j * 21 * W_BYTES
        s.xf10 = s.xo0 + NT["o"] * 21 * W_BYTES; s.xf1 = lambda j: s.xf10 + j * KS["fc1"] * W_BYTES
        s.xf20 = s.xf10 + NT["fc1"] * KS["fc1"] * W_BYTES; s.xf2 = lambda j: s.xf20 + j * 81 * W_BYTES
        s.xsz = s.xf20 + NT["fc2"] * 81 * W_BYTES
        s.X, s.X1, s.XN2, s.Q, s.O, s.X2 = (i * MAT for i in range(6)); s.Hm = 6 * MAT; s.S = s.Hm + L * HROW + PAD
        s.slot = lambda k: s.S + (k % 3) * SLOT; s.dsz = s.S + 3 * SLOT


class Seq:
    def __init__(s, args):
        s.args, s.items, s.rot, s.waits = args, [], {}, []
    def push(s, arg, sym, kind, off, sz, st, tok):
        k = s.rot.get(sym, 0); s.rot[sym] = k + 1; s.items.append(("x", (arg, sym, ID[kind][k % QD], off, sz, st, tok)))
        if tok: s.waits.append(sym)
    def barrier(s):
        s.items += [("w", w) for w in s.waits]; s.waits = []
    def ln(s, src, dst, xoff):
        s.push("y", "O0", "O", dst, *LNP, True); s.push("w", "W0", "W", src, *LNP, False)
        s.push("x", "A0", "A", xoff, (LNT // 4, 1, 1, W_BYTES), (0, 0, 0, 1), False); s.barrier()
    def gemm(s, key, a_off, a_row, xw, wtiles, out_off, out_row, res_off=None, nb=None, a_blk=False, o_blk=False):
        ks, nt = KS[key], NT[key]; nb = nb or (1 if res_off is not None else 2)
        for j in range(nt):
            for u in (0, 1):
                for c in (1, 2, 3):
                    qb0 = (c - 1) * 8 + 4 * u
                    if o_blk: s.push("y", f"O{c}", "O", out_off(0) + (qb0 * NT[key] + j) * 8192, (1, 4, 4, 2048), (0, NT[key] * 8192, 2048, 1), True)    # blocked: tile (qb, j) contiguous 8 KB
                    else: s.push("y", f"O{c}", "O", out_off(j) + qb0 * 64 * out_row, (1, 4, 64, 128), (0, 64 * out_row, out_row, 1), True)
                    if a_blk:
                        for h in range(ks // 40 if ks > 64 else 1):      # the lowering cannot split a 80-step dim with these strides: two 40-step transfers
                            hs = ks // (ks // 40 if ks > 64 else 1); s.push("w", f"W{c}", "W", a_off + qb0 * ks * 8192 + h * hs * 8192, (hs, 4, 4, 2048), (8192, ks * 8192, 2048, 1), False)
                    else: s.push("w", f"W{c}", "W", a_off + qb0 * 64 * a_row, (ks, 4, 64, 128), (128, 64 * a_row, a_row, 1), False)
                    if res_off is not None:
                        s.push("w", f"W{c}", "W", res_off + qb0 * 64 * QROW + j * 128, (1, 4, 64, 128), (0, 64 * QROW, QROW, 1), False)
                    s.push("x", f"A{c}", "A", xw(j), (1, 1, 1, wtiles * W_BYTES), (0, 0, 0, 1), False)
                if a_blk: s.barrier()      # K split into two transfers: 3 W-channel pushes per (c, u), so one barrier per u
            if (j + 1) % nb == 0 or j == nt - 1: s.barrier()
    def att(s, lay, heads=20):
        lin = lambda n: ((1, 1, 1, n), (0, 0, 0, 1))
        for t in range(heads + 2):
            for c in (1, 2, 3):
                for op, h in (("qk", t), ("pv", t - 2)):
                    if not 0 <= h < heads: continue
                    for u in (0, 1):
                        qb0 = (c - 1) * 8 + 4 * u
                        if op == "qk":
                            a = (lay.Q + qb0 * 64 * QROW + 0, (24, 4, 64, 128), (0, 64 * QROW, QROW, 1)); a = (a[0] + h * 128, a[1], a[2])
                            o = (lay.slot(h) + qb0 * 64 * SROW, (24, 4, 64, 128), (128, 64 * SROW, SROW, 1)); xo = lay.xk(h)
                        else:
                            a = (lay.slot(h) + qb0 * 64 * SROW, (24, 4, 64, 128), (128, 64 * SROW, SROW, 1)); o = (lay.O + qb0 * 64 * QROW + h * 128, (1, 4, 64, 128), (0, 64 * QROW, QROW, 1)); xo = lay.xv(h)
                        s.push("y", f"O{c}", "O", o[0], o[1], o[2], True); s.push("w", f"W{c}", "W", a[0], a[1], a[2], False); s.push("x", f"A{c}", "A", xo, *lin(WT), False)
            if 1 <= t <= heads:
                h = t - 1; sl = lay.slot(h)
                s.push("y", "O0", "O", sl, *lin(SLOT), True); s.push("w", "W0", "W", sl, *lin(SLOT), False); s.push("x", "A0", "A", 0, *lin(PARAMS_B), False)
            s.barrier()


def emit(d, args, items):
    d.seq = (args, items, [])
    d.a("aie.runtime_sequence(" + ", ".join(f"%{n} : {mem(b)}" for n, b in args.items()) + ") {")
    for kind, it in items:
        if kind == "w": d.a(f"  aiex.npu.dma_wait {{symbol = @{it}}}"); continue
        arg, sym, i, o, sizes, strides, tok = it
        assert sizes[-1] % 4 == 0 and o % 4 == 0 and all(x % 4 == 0 for x in strides[:3]), it
        d.a(f"  aiex.npu.dma_memcpy_nd(%{arg}[0, 0, 0, {o}][{', '.join(map(str, sizes))}][{', '.join(map(str, strides))}]) "
            f"{{id = {i} : i64, metadata = @{sym}{', issue_token = true' if tok else ''}}} : {mem(args[arg])}")
    d.a("}")


def base():
    d = Design(hw.NAME); core2.add_fns(d, "conv_", "g.o"); core2.add_fns(d, "row_", "r.o")
    TP4.column_p4(d, 0, "row_", True, True)
    for c in (1, 2, 3): TP4.column_p4(d, c, "conv_", False, True)
    return d


def design_lnq():
    lay = Lay1(); d = base(); args = dict(x=lay.xsz, w=lay.dsz, y=lay.dsz); s = Seq(args)
    s.ln(lay.X, lay.XN, 0)
    s.gemm("qkv", lay.XN, QROW, lambda j: lay.wq(j), 20, lambda j: (lay.Q, lay.K, lay.V)[j // 20] + (j % 20) * 128, QROW)
    emit(d, args, s.items); return d, args, lay


def design_rest(heads=20, only=("att", "o", "ln2", "fc1", "fc2"), blk=False):
    """only: subset of passes (timing variants); blk: FC1 output / FC2 input as contiguous 8 KB tiles [qb][j] instead of row-major (DDR burst test)."""
    lay = Lay2(heads); d = base(); args = dict(x=lay.xsz, w=lay.dsz, y=lay.dsz); s = Seq(args)
    if "att" in only: s.att(lay, heads)
    if "o" in only: s.gemm("o", lay.O, QROW, lay.xo, 21, lambda j: lay.X1 + j * 128, QROW, res_off=lay.X)
    if "ln2" in only: s.ln(lay.X1, lay.XN2, lay.xln)
    if "fc1" in only: s.gemm("fc1", lay.XN2, QROW, lay.xf1, 20, lambda j: lay.Hm + j * 128, HROW, o_blk=blk)
    if "fc2" in only: s.gemm("fc2", lay.Hm, HROW, lay.xf2, 81, lambda j: lay.X2 + j * 128, QROW, res_off=lay.X1, a_blk=blk)
    emit(d, args, s.items); return d, args, lay

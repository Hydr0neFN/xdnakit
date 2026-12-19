# SPDX-License-Identifier: Apache-2.0
"""T0f: tok+tok+tok+bf encoder layer. int8 linears QKV / O / FC1 with PER-TOKEN activation scales (computed on the row core, column 0), bf16 FC2, bf16 attention.
int8 activation rows are 1408 B: [128 B scale chunk (ds bf16 x 64)][1280 B int8]. A GEMM reads (ks + 1) 128 B chunks per pixel: step 0 = the scale chunk (F_SCL step), then the data.
 t0fLNQ:  LN1 + per-token quant (RO_LNQT) -> QKV (int8 in, scale step, bf16 out, fp32 bias) -> Q K V.
 t0fRest: attention -> per-token quant of O (RO_QT) -> O proj (+ bf16 residual step) -> LN2 + quant (RO_LNQT) -> FC1 (int8 in, GELU, bf16 out, blocked tiles) -> FC2 (bf16, K64 x 80, + residual step) -> X2."""
import two_prog6 as T6
from two_prog6 import Seq, emit, base, MAT, PAD, LNT, LNP, QD, L, QROW, SLOT, PARAMS_B, WT, W_BYTES, hw    # noqa: F401

Q8T = 1408; MAT8T = L * Q8T + PAD; HB = L * 10240 + PAD
KS8 = dict(qkv=10, o=10, fc1=10); NT8 = dict(qkv=60, o=20, fc1=80)
LNQTP = ((1, LNT, 4, 2048), (0, 3 * Q8T, 2048, 1))     # int8 tok-quant output: 3 rows x 1408 B valid per 8 KB tile (the tail is overwritten by the next tile)


class S8(Seq):
    def rowop(s, src, dst, xoff):
        s.push("y", "O0", "O", dst, *LNQTP, True); s.push("w", "W0", "W", src, *LNP, False)
        s.push("x", "A0", "A", xoff, (LNT // 4, 1, 1, W_BYTES), (0, 0, 0, 1), False); s.barrier()
    def gemm8(s, key, a_off, xw, out_off, out_row, res_off=None, o_blk=False):
        """int8 GEMM with the scale step. W tiles per j: 1 (scale) + ks (+1 residual)."""
        ks, nt = KS8[key], NT8[key]; nb = 1 if res_off is not None else 2; wtiles = 1 + ks + (1 if res_off is not None else 0)
        for j in range(nt):
            for u in (0, 1):
                for c in (1, 2, 3):
                    qb0 = (c - 1) * 8 + 4 * u
                    if o_blk: s.push("y", f"O{c}", "O", out_off + (qb0 * nt + j) * 8192, (1, 4, 4, 2048), (0, nt * 8192, 2048, 1), True)
                    else: s.push("y", f"O{c}", "O", out_off(j) + qb0 * 64 * out_row, (1, 4, 64, 128), (0, 64 * out_row, out_row, 1), True)
                    s.push("w", f"W{c}", "W", a_off + qb0 * 64 * Q8T, (ks + 1, 4, 64, 128), (128, 64 * Q8T, Q8T, 1), False)
                    if res_off is not None:
                        s.push("w", f"W{c}", "W", res_off + qb0 * 64 * QROW + j * 128, (1, 4, 64, 128), (0, 64 * QROW, QROW, 1), False)
                    s.push("x", f"A{c}", "A", xw(j), (1, 1, 1, wtiles * W_BYTES), (0, 0, 0, 1), False)
            if (j + 1) % nb == 0 or j == nt - 1: s.barrier()


class Lay1:
    """x: [LNQT tile][QKV tiles j*11+t]; D: X (bf16), XN (int8 rows of 1408), Q, K, V (bf16)."""
    def __init__(s):
        s.wq = lambda j: W_BYTES + j * 11 * W_BYTES; s.xsz = W_BYTES + NT8["qkv"] * 11 * W_BYTES
        s.X, s.XN, s.Q, s.K, s.V = 0, MAT, MAT + MAT8T, 2 * MAT + MAT8T, 3 * MAT + MAT8T; s.dsz = 4 * MAT + MAT8T + MAT


class Lay2:
    """x: [softmax params 192 tiles][K/V per head][RO_QT tile][LNQT tile][O tiles j*12][FC1 tiles j*11][FC2 tiles j*81]; D: X, X1, Q, O, X2 (bf16), Oq, XN2 (int8 1408 rows), Hm (bf16 blocked), S slots."""
    def __init__(s, heads=20):
        s.H = heads; s.xk = lambda h: PARAMS_B + h * 2 * WT; s.xv = lambda h: PARAMS_B + h * 2 * WT + WT
        s.xrq = PARAMS_B + heads * 2 * WT; s.xln = s.xrq + W_BYTES; s.xo0 = s.xln + W_BYTES; s.xo = lambda j: s.xo0 + j * 12 * W_BYTES
        s.xf10 = s.xo0 + NT8["o"] * 12 * W_BYTES; s.xf1 = lambda j: s.xf10 + j * 11 * W_BYTES
        s.xf20 = s.xf10 + NT8["fc1"] * 11 * W_BYTES; s.xf2 = lambda j: s.xf20 + j * 81 * W_BYTES
        s.xsz = s.xf20 + T6.NT["fc2"] * 81 * W_BYTES
        s.X, s.X1, s.Q, s.O, s.X2 = (i * MAT for i in range(5)); s.Oq = 5 * MAT; s.XN2 = s.Oq + MAT8T; s.Hm = s.XN2 + MAT8T; s.S = s.Hm + HB
        s.slot = lambda k: s.S + (k % 3) * SLOT; s.dsz = s.S + 3 * SLOT


def design_lnq():
    lay = Lay1(); d = base(); args = dict(x=lay.xsz, w=lay.dsz, y=lay.dsz); s = S8(args)
    s.rowop(lay.X, lay.XN, 0)
    s.gemm8("qkv", lay.XN, lambda j: lay.wq(j), lambda j: (lay.Q, lay.K, lay.V)[j // 20] + (j % 20) * 128, QROW)
    emit(d, args, s.items); return d, args, lay


def design_rest(heads=20, only=("att", "q", "o", "ln2", "fc1", "fc2")):
    lay = Lay2(heads); d = base(); args = dict(x=lay.xsz, w=lay.dsz, y=lay.dsz); s = S8(args)
    if "att" in only: s.att(lay, heads)
    if "q" in only: s.rowop(lay.O, lay.Oq, lay.xrq)
    if "o" in only: s.gemm8("o", lay.Oq, lay.xo, lambda j: lay.X1 + j * 128, QROW, res_off=lay.X)
    if "ln2" in only: s.rowop(lay.X1, lay.XN2, lay.xln)
    if "fc1" in only: s.gemm8("fc1", lay.XN2, lay.xf1, lay.Hm, 0, o_blk=True)
    if "fc2" in only: s.gemm("fc2", lay.Hm, 0, lay.xf2, 81, lambda j: lay.X2 + j * 128, QROW, res_off=lay.X1, a_blk=True)
    emit(d, args, s.items); return d, args, lay

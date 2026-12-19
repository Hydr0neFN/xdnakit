# SPDX-License-Identifier: Apache-2.0
"""T0a test streams (host side, numpy/torch): GEMM-only core cases and row-op core cases, with references and metrics."""
import numpy as np
from design import reference as ref, tile as T
F_GELU, F_ROW = 512, 1024
g = np.random.default_rng(5)
bf = lambda x: T.bf16_round(np.asarray(x, np.float32))
def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel(); return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
def gelu(x):
    import torch; return torch.nn.functional.gelu(torch.tensor(np.asarray(x, np.float64)), approximate="tanh").numpy()
def lin_tile(b):                      # 4096 output bytes as DMA'd -> L1 order is irrelevant for gemm (row-major [64 px][64 ch])
    return np.asarray(b, np.uint8)

# ------------------------------------------------------------------ GEMM-only core: 11 steps, 9 output tiles
def gemm_case():
    A, W, chk = [], [], []
    ab = lambda x: T.bf16_bits(x).view(np.uint8).reshape(-1)
    # B1 bf16 K64 + bias
    x, w, b = bf(g.normal(0, 1, (64, 64))), bf(g.normal(0, .2, (64, 64))), bf(g.normal(0, 1, 64))
    A.append(ab(x)); W.append(T.w_tile_bf16(w, T.F_FIRST | T.F_MAC | T.F_LAST, b))
    chk.append(("bf16_k64_bias", 2, bf(x.astype(np.float64) @ w.T + b), bf(x.astype(np.float64) @ w.T + b)))
    # B2 bf16 K192 (3 steps) + residual + GELU epilogue
    xs = [bf(g.normal(0, 1, (64, 64))) for _ in range(3)]; ws = [bf(g.normal(0, .15, (64, 64))) for _ in range(3)]; b = bf(g.normal(0, .5, 64)); r = bf(g.normal(0, 1, (64, 64)))
    for i in range(3):
        A.append(ab(xs[i])); W.append(T.w_tile_bf16(ws[i], (T.F_FIRST if i == 0 else 0) | T.F_MAC, b if i == 0 else None))
    A.append(ab(r)); W.append(T.w_tile_bf16(None, T.F_LAST | T.F_RES | F_GELU))
    acc = sum(xs[i].astype(np.float64) @ ws[i].T for i in range(3)) + b + r
    chk.append(("bf16_k192_res_gelu", 2, bf(gelu(acc)), bf(gelu(bf(acc)))))
    # B3 GELU over -8..8: sums = 0 (zero weights), residual = x
    x = bf(g.uniform(-8, 8, (64, 64))); x[0, :8] = [0, 8, -8, 1e-3, -1e-3, 0.5, -0.5, 3]
    A.append(np.zeros(8192, np.uint8)); W.append(T.w_tile_bf16(None, T.F_FIRST | T.F_MAC, np.zeros(64)))
    A.append(ab(x)); W.append(T.w_tile_bf16(None, T.F_LAST | T.F_RES | F_GELU))
    chk.append(("bf16_gelu_wide", 2, bf(gelu(x)), bf(gelu(x))))
    # int8
    def i8case(name, kbs, nlast=1):
        steps = []; acc = 0
        a_s = [g.integers(-128, 128, (64, 128), np.int8) for _ in kbs]; w_s = [g.integers(-128, 128, (64, 128), np.int8) for _ in kbs]
        bias = g.integers(-2 ** 12, 2 ** 12, 64)
        for a, w, kb in zip(a_s, w_s, kbs): acc = acc + a[:, :8 * kb].astype(np.int64) @ w[:, :8 * kb].T.astype(np.int64)
        acc = acc + bias; assert np.abs(acc).max() < 2 ** 31
        real = 60.0 / (np.abs(acc).std() + 1e3) * np.exp(g.uniform(-2.5, 2.5, 64)); mult, shift = ref.make_mult(real, T.RQ_MUL16)
        for i, (a, w, kb) in enumerate(zip(a_s, w_s, kbs)):
            f = T.F_MAC | (T.F_FIRST if i == 0 else 0) | (T.F_LAST if i == len(kbs) - 1 else 0)
            A.append(a.view(np.uint8).reshape(-1)); W.append(T.w_tile(w, f, T.RQ_MUL16, bias, mult, shift, None, 0, kb, None))
        chk.append((name, 1, ref.requant(acc, T.RQ_MUL16, mult, shift, None, None, False, None), None))
    i8case("int8_k128", [16]); i8case("int8_k64_kb8", [8]); i8case("int8_k64_x2_acc", [8, 8])
    assert len(A) == 11 and sum(c[1] for c in chk) == 9
    return np.stack(A), np.stack(W), chk

def gemm_check(out, chk):
    res = {}; o = out.reshape(9, 4096); k = 0
    for name, n, e1, e2 in chk:
        t = np.concatenate([o[k + i] for i in range(n)]); k += n
        if name.startswith("int8"):
            got = t.view(np.int8).reshape(64, 64); res[name] = dict(mismatch=int((got != e1).sum()), of=4096)
        else:
            got = T.bf16_float(t).reshape(64, 64)
            res[name] = dict(cos_vs_exact=cos(got, e1), max_abs_vs_exact=float(np.abs(got - e1).max()), max_rel_vs_exact=float((np.abs(got - e1) / (np.abs(e1) + 1e-2)).max()),
                             bit_exact_vs_bf16_in=int((got == e2).sum()), of=4096)
    return res

# ------------------------------------------------------------------ row-op core: 7 steps, 14 output tiles
CFG = [("LN1024", 0, 1024, 1024, 4, 0), ("LN1280", 0, 1280, 1280, 3, 0), ("LNaff1024", 1, 1024, 1024, 4, 0), ("LNaff1280", 1, 1280, 1280, 3, 0),
       ("SM128", 2, 128, 100, 32, 0.125), ("SM512", 2, 512, 480, 8, 0.125), ("SM1500", 2, 1504, 1500, 2, 0.1118034)]
def sbits(s):
    s = np.float32(s); hi = int(np.ravel(T.bf16_bits(s))[0]); lo = int(np.ravel(T.bf16_bits(s - np.ravel(T.bf16_float(np.array([hi], np.uint16)))[0]))[0])
    return int(np.uint32(hi | (lo << 16)).view(np.int32))
def row_w(op, d, n, rows, s, reps, gamma=None, beta=None):
    p = np.zeros((), T.PARAMS); p["flags"] = F_ROW | T.F_MAC | T.F_LAST | T.F_BF16; p["rq"] = op; p["kb"] = reps; p["pad0"] = [d, n, rows, sbits(s * 1.4426950408889634) if s else 0]   # T0a2: limbs of scale * log2(e)
    wb = np.zeros(8192, np.uint8)
    if gamma is not None: wb[:2 * d] = T.bf16_bits(gamma).view(np.uint8); wb[2 * d:4 * d] = T.bf16_bits(beta).view(np.uint8)
    return np.concatenate([wb, np.frombuffer(p.tobytes(), np.uint8)])
def to_ddr(Lbytes): return np.ascontiguousarray(Lbytes.reshape(16, 64, 8).transpose(1, 0, 2)).reshape(-1)      # core DMA reblock [K/8][M][8] inverse
def from_ddr(tile): return np.ascontiguousarray(np.asarray(tile, np.uint8).reshape(64, 8, 8).transpose(1, 0, 2)).reshape(-1)
def row_data(mode, seed=11):
    gg = np.random.default_rng(seed); X, meta = [], []
    for name, op, d, n, rows, s in CFG:
        if op < 2:
            x = gg.normal(0, 1, (rows, d)) * 2 + 1
            if mode == "real": x[:, gg.choice(d, 4, replace=False)] *= 40; x += gg.normal(0, 3, (rows, 1))
            gam, bet = gg.normal(1, .1, d), gg.normal(0, .1, d)
        else:
            if mode == "rand": x = gg.normal(0, 4, (rows, d))
            else:
                sc = gg.normal(-6, 3, (rows, d)); k = gg.integers(1, 4, rows)
                for i in range(rows): sc[i, gg.choice(n, k[i], replace=False)] = gg.uniform(12, 20, k[i])
                x = np.clip(sc, -20, 20) / s
            x[:, n:] = gg.uniform(-9, 9, (rows, d - n)); gam = bet = None
        X.append(x.astype(np.float32)); meta.append((gam, bet))
    return X, meta
def row_stream(X, meta, reps=None):
    A, W = [], []
    for i, (name, op, d, n, rows, s) in enumerate(CFG):
        L = np.zeros(4096, np.float32); L[:rows * d] = X[i].ravel()
        A.append(to_ddr(T.bf16_bits(L).view(np.uint8))); gam, bet = meta[i]
        W.append(row_w(op, d, n, rows, s, (reps or {}).get(i, 1), None if gam is None else bf(gam), None if bet is None else bf(bet)))
    return np.stack(A), np.stack(W)
def row_check(out, X, meta):
    import torch
    o = out.reshape(14, 4096); res = {}
    for i, (name, op, d, n, rows, s) in enumerate(CFG):
        L = np.concatenate([from_ddr(o[2 * i]), from_ddr(o[2 * i + 1])]); got = T.bf16_float(L)[:rows * d].reshape(rows, d).astype(np.float64)
        xb = bf(X[i]).astype(np.float64); gam, bet = meta[i]
        def refs(x):
            if op < 2:
                t = torch.nn.functional.layer_norm(torch.tensor(x), (d,), None if op == 0 else torch.tensor(bf(gam).astype(np.float64)), None if op == 0 else torch.tensor(bf(bet).astype(np.float64)), 1e-5)
                return t.numpy()
            p = torch.softmax(torch.tensor(x[:, :n]) * s, -1).numpy(); return np.concatenate([p, np.zeros((rows, d - n))], 1)
        r_op, r_fp = refs(xb), refs(X[i].astype(np.float64))     # same bf16 input (op error) / fp32 input (incl. input rounding)
        rc = lambda r: [cos(got[k], r[k]) for k in range(rows)]
        res[name] = dict(cos_min_vs_bf16_in=min(rc(r_op)), cos_mean_vs_bf16_in=float(np.mean(rc(r_op))), cos_min_vs_fp32_in=min(rc(r_fp)), cos_mean_vs_fp32_in=float(np.mean(rc(r_fp))),
                         max_abs_err=float(np.abs(got - r_op).max()), rowsum_dev=float(np.abs(got.sum(1) - 1).max()) if op == 2 else None,
                         pad_nonzero=int((got[:, n:] != 0).sum()) if op == 2 else None)
    return res

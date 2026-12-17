# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Host side of one conv layer: input halo, weight stream, and random test layers with their exact reference."""
import numpy as np
from design import reference as ref
from design import tile as T


def pad_input(s, x):
    """x [H, W, CI] int8 -> stored input with a zero halo (real inputs already live like this in DDR)."""
    y = np.zeros((s.in_h, s.in_v, s.ci), np.int8)
    h, v = min(x.shape[0], s.in_h - s.pad), min(x.shape[1], s.in_v - s.pad)
    y[s.pad:s.pad + h, s.pad:s.pad + v] = x[:h, :v]
    return y


def weight_stream(s, w, rq, bias, mult, shift, relu=False, pre=None):
    """Weights of one column: [channel half q][group g][step] W tiles. w [CO, CI, k, k]."""
    out, last = [], len(s.steps) - 1
    for q in (0, 1):
        for g in range(s.groups):
            o = (2 * g + q) * T.N; n = slice(o, o + T.N); blk = slice(o // 8, (o + T.N) // 8)
            for i, (dy, dx, kb) in enumerate(s.steps):
                f = T.F_MAC | (T.F_FIRST if i == 0 else 0) | (T.F_LAST if i == last else 0) | (T.F_RELU if relu else 0)
                out.append(T.w_tile(w[n, kb * T.K:(kb + 1) * T.K, dy, dx], f, rq, bias[n], mult[n], shift[blk],
                                    pre=None if pre is None else pre[blk]))
    r = np.concatenate(out); assert r.size == s.w_bytes
    return r


def test_layer(s, rq, kind="random", relu=False, seed=0):
    """Return (stored input, weight stream, expected output [h, v, co], share of saturated outputs)."""
    g = np.random.default_rng(seed); H, V = s.in_h - 2 * s.pad, s.in_v - 2 * s.pad
    if s.stride > 1: H, V = s.h * s.stride, s.v * s.stride
    wsh = (s.co, s.ci, s.k, s.k); lo_hi = np.array([-128, 127], np.int8)
    if kind == "random": x, w = g.integers(-128, 128, (H, V, s.ci), np.int8), g.integers(-128, 128, wsh, np.int8)
    elif kind == "min": x, w = np.full((H, V, s.ci), -128, np.int8), np.full(wsh, -128, np.int8)
    elif kind == "max": x, w = np.full((H, V, s.ci), 127, np.int8), np.full(wsh, 127, np.int8)
    elif kind == "corners": x, w = g.choice(lo_hi, (H, V, s.ci)), g.choice(lo_hi, wsh)
    else: raise ValueError(kind)
    bias = g.integers(-200000, 200000, s.co)
    acc = ref.conv_acc(x, w, bias, s.stride, s.pad)[:s.h, :s.v]
    spread = np.abs(acc).reshape(-1, s.co).std(0).mean() + 1e3 if kind in ("random", "corners") else 2e5
    real = 60.0 / spread * np.exp(g.uniform(-2, 2, s.co))     # channel scales e^4 apart; some channels saturate
    pre = None
    if rq == T.RQ_FAST16: mult, shift, pre = ref.make_fast16(real, np.abs(acc).reshape(-1, s.co).max(0) / 4)   # some sums clip
    else: mult, shift = ref.make_mult(real, rq)
    y = ref.requant(acc, rq, mult, shift, relu=relu, pre=pre)
    return pad_input(s, x), weight_stream(s, w, rq, bias, mult, shift, relu, pre), y, float(np.mean((y == 127) | (y == -128)))

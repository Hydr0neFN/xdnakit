# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Integer reference of the kernels (numpy only). The NPU output must be equal bit by bit."""
import numpy as np
from design.tile import RQ_FAST16, RQ_MUL32, RQ_SHIFT8


def round_shift(x, s):
    """x / 2^s, half to even, exact for int64 x. s is broadcast."""
    x = np.asarray(x, np.int64); s = np.asarray(s, np.int64)
    q = x >> s; r = x - (q << s); h = np.int64(1) << np.maximum(s - 1, 0)
    return q + ((s > 0) & ((r > h) | ((r == h) & (q & 1 == 1))))


def requant(acc, rq, mult, shift, res=None, res_mult=None, relu=False, pre=None):
    """acc [..., C] int (bias included) -> int8. shift, pre: per block of 8 channels; mult, res_mult: per channel.
    RQ_FAST16 first rounds the sum to int16 (>> pre, saturating), then multiplies."""
    s = np.repeat(np.asarray(shift, np.int64), 8)
    x = np.asarray(acc, np.int64)
    if rq == RQ_FAST16: x = np.clip(round_shift(x, np.repeat(np.asarray(pre, np.int64), 8)), -2 ** 15, 2 ** 15 - 1)
    if rq != RQ_SHIFT8:
        x = x * np.asarray(mult, np.int64)
        if res is not None: x = x + res.astype(np.int64) * np.asarray(res_mult, np.int64)
    return np.clip(round_shift(x, s), 0 if relu else -128, 127).astype(np.int8)


def conv_acc(x, w, bias, stride, pad):
    """x [H, W, CI] int8, w [CO, CI, k, k] int8 -> int32 sums [H', W', CO] + bias, exact."""
    k = w.shape[2]; H, W, CI = x.shape
    xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0))).astype(np.float64)   # |sums| < 2^53, so BLAS is exact here
    h, v = (H + 2 * pad - k) // stride + 1, (W + 2 * pad - k) // stride + 1
    y = np.zeros((h * v, w.shape[0]))
    for dy in range(k):
        for dx in range(k):
            y += xp[dy:dy + h * stride:stride, dx:dx + v * stride:stride].reshape(-1, CI) @ w[:, :, dy, dx].T.astype(np.float64)
    y = y.astype(np.int64) + np.asarray(bias, np.int64)
    if np.abs(y).max(initial=0) >= 2 ** 31: raise OverflowError("int32 partial sums overflow")
    return y.reshape(h, v, -1)


def conv_f(x, w, bias, stride, pad):
    """x [H, W, CI], w [CO, CI, k, k] (float values, e.g. bf16) -> fp64 sums [H', W', CO] + bias."""
    k = w.shape[2]; H, W, CI = x.shape
    xp = np.pad(np.asarray(x, np.float64), ((pad, pad), (pad, pad), (0, 0)))
    h, v = (H + 2 * pad - k) // stride + 1, (W + 2 * pad - k) // stride + 1
    y = np.zeros((h * v, w.shape[0]))
    for dy in range(k):
        for dx in range(k):
            y += xp[dy:dy + h * stride:stride, dx:dx + v * stride:stride].reshape(-1, CI) @ np.asarray(w[:, :, dy, dx], np.float64).T
    return (y + np.asarray(bias, np.float64)).reshape(h, v, -1)


def make_mult(real, rq):
    """Real multipliers [C] -> (int multiplier per channel, shift per block of 8 channels)."""
    r = np.asarray(real, np.float64).reshape(-1, 8)
    if rq == RQ_MUL32:                                        # int16 mantissa and own shift per channel, packed as int32
        s = 14 - np.floor(np.log2(r)).astype(int)             # mantissa in [2^14, 2^15)
        m = np.minimum(np.round(r * 2.0 ** s), 2 ** 15 - 1).astype(np.int64)
        top = s.max(1, keepdims=True); d = top - s
        if d.max() > 16: raise ValueError("channel scales differ by more than 2^16 inside one block of 8")
        return (m << d).reshape(-1), top[:, 0]
    if rq == RQ_SHIFT8: return np.ones(r.size, np.int64), -np.round(np.log2(r.max(1))).astype(int)
    if rq == RQ_FAST16: raise ValueError("use make_fast16")
    s = 14 - np.floor(np.log2(r.max(1))).astype(int)
    m = np.minimum(np.round(r * 2.0 ** s[:, None]), 2 ** 15 - 1).astype(np.int64)
    return m.reshape(-1), s


def make_fast16(real, amax):
    """RQ_FAST16: (mult, shift, pre) per block of 8 channels; pre keeps sums up to amax inside int16."""
    m, s = make_mult(real, 1)
    pre = np.maximum(0, np.ceil(np.log2(np.maximum(np.asarray(amax, np.float64).reshape(-1, 8).max(1), 1) / 32767))).astype(int)
    return m, s - pre, pre

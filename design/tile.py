# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Tile shape, L1 map and data packing of the int8 conv core. Mirrors kernels/aie2/conv_i8.h."""
import numpy as np
from devices import npu1 as hw

M, K, N = 64, 128, 64                                         # pixels, input channels, output channels of one core step
F_FIRST, F_MAC, F_LAST, F_RES, F_RELU, F_BENCH, F_MAXP = 1, 2, 4, 8, 16, 32, 64
F_BF16, F_CAST = 128, 256                                     # bf16 step / int8 -> bf16 cast (conv_bf16.h)
RQ_SHIFT8, RQ_MUL16, RQ_MUL32, RQ_FAST16 = 0, 1, 2, 3

PARAMS = np.dtype([("flags", "<i4"), ("rq", "<i4"), ("kb", "<i4"), ("res_block", "<i4"), ("pad0", "<i4", 4), ("bias", "<i4", N),
                   ("mult", "<i4", N), ("res_mult", "<i2", N), ("shift", "<i4", N // 8), ("pre", "<i4", N // 8)])
A_BYTES, W_BYTES, OUT_BYTES, SUM_BYTES = M * K, K * N + PARAMS.itemsize, M * N, 4 * M * N
assert PARAMS.itemsize % 32 == 0

STACK = 2048
# The sums, the input and the weights sit in different banks, so one cycle can read A and W.
L1_MAP = {"o0": (STACK, OUT_BYTES), "o1": (STACK + OUT_BYTES, OUT_BYTES),
          "w0": (2 * hw.L1_BANK_BYTES - 2 * W_BYTES, W_BYTES), "w1": (2 * hw.L1_BANK_BYTES - W_BYTES, W_BYTES),
          "a0": (2 * hw.L1_BANK_BYTES, A_BYTES), "a1": (2 * hw.L1_BANK_BYTES + A_BYTES, A_BYTES),
          "s": (3 * hw.L1_BANK_BYTES, SUM_BYTES)}


def check_l1():
    """Return (used, free) bytes; raise on overlap, overflow or bad alignment."""
    end = STACK
    for n, (a, b) in sorted(L1_MAP.items(), key=lambda x: x[1]):
        if a < end or a % 32: raise ValueError(f"L1 buffer {n} at {a}: overlap or alignment")
        end = a + b
    if end > hw.L1_BYTES: raise ValueError("L1 overflow")
    used = STACK + sum(b for _, b in L1_MAP.values())
    return used, hw.L1_BYTES - used


def pack_w(w):
    """w [..., N out, K in] -> [..., N/16][K/8][2][8 in][8 out], flat."""
    *b, n, k = w.shape; assert (n, k) == (N, K)
    x = w.reshape(*b, N // 16, 2, 8, K // 8, 8)               # j c o kb i
    x = np.moveaxis(x, [-5, -2, -4, -1, -3], [-5, -4, -3, -2, -1])
    return np.ascontiguousarray(x, np.int8).reshape(*b, N * K)


def w_tile(w, flags, rq=RQ_SHIFT8, bias=None, mult=None, shift=None, res_mult=None, res_block=0, kb=K // 8, pre=None):
    """One W tile as bytes: packed weights + parameter block."""
    p = np.zeros((), PARAMS); p["flags"], p["rq"], p["kb"], p["res_block"] = flags, rq, kb, res_block
    for n, v in (("bias", bias), ("mult", mult), ("shift", shift), ("res_mult", res_mult), ("pre", pre)):
        if v is not None: p[n] = v
    return np.concatenate([pack_w(w).view(np.uint8), np.frombuffer(p.tobytes(), np.uint8)])


# ---------------------------------------------------------------- bf16 tile (kernels/aie2/conv_bf16.h)
# Same bytes as the int8 tile: A = M pixels x KB16 bf16 channels, W = N x KB16 bf16 + PARAMS (bias as fp32 bits),
# output = two tiles of OUT_BYTES (pixel halves) per F_LAST. A stored bf16 tensor is NHWC with 2 bytes per channel.
KB16 = K // 2


def bf16_bits(x):
    """float32 values -> bf16 bit patterns (uint16), round to nearest even (no NaN in our data)."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_round(x):
    """Round float values to the nearest bf16 value (as float32)."""
    return (bf16_bits(x).astype(np.uint32) << 16).view(np.float32)


def bf16_float(b):
    """bf16 bit patterns (uint16 or the int8 bytes of them) -> float32."""
    b = np.ascontiguousarray(b)
    if b.dtype != np.uint16: b = b.view(np.uint16)
    return (b.astype(np.uint32) << 16).view(np.float32)


def pack_w_bf16(w):
    """w [N out, KB16 in] (bf16 values) -> bytes [J 4][kk 8][b 4][8 in][4 out]."""
    assert w.shape == (N, KB16)
    x = np.asarray(w, np.float32).reshape(4, 4, 4, 8, 8)          # J b n kk k  (out = 16J + 4b + n, in = 8kk + k)
    x = x.transpose(0, 3, 1, 4, 2)                                 # J kk b k n
    return bf16_bits(np.ascontiguousarray(x).reshape(-1)).view(np.uint8)


def unpack_w_bf16(b):
    x = bf16_float(np.asarray(b, np.uint8)[:2 * N * KB16]).reshape(4, 8, 4, 8, 4)   # J kk b k n
    return x.transpose(0, 2, 4, 1, 3).reshape(N, KB16)


def w_tile_bf16(w, flags, bias=None, res_block=0):
    """One bf16 W tile as bytes: packed weights (or zeros) + parameter block (flags | F_BF16, fp32 bias bits)."""
    p = np.zeros((), PARAMS); p["flags"], p["rq"], p["kb"], p["res_block"] = flags | F_BF16, 0, KB16 // 8, res_block
    if bias is not None: p["bias"] = np.asarray(bias, np.float32).view(np.int32)
    wb = pack_w_bf16(w) if w is not None else np.zeros(2 * N * KB16, np.uint8)
    return np.concatenate([wb, np.frombuffer(p.tobytes(), np.uint8)])

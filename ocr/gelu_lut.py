# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Numpy model of the NPU GELU epilogue (O1): tanh-approx GELU with the 32-segment bf16 tanh table of mlir-aie's
aie_runtime_lib/AIE2/lut_based_ops.cpp (tanh_lut_ab), every step rounded to bf16 like the 16-lane vector code."""
import numpy as np

SEGS = np.array([[0.0, -1.0], [0.00283813, -0.98828125], [0.00509644, -0.98046875], [0.00750732, -0.97265625], [0.01269531, -0.95703125], [0.02124023, -0.93359375], [0.03540039, -0.8984375], [0.05639648, -0.8515625], [0.09179688, -0.78125], [0.14550781, -0.6875], [0.22949219, -0.5625], [0.34765625, -0.41601562], [0.50390625, -0.25976562], [0.69140625, -0.11962891], [0.8671875, -0.03076172], [1.0, 0.0], [1.0, 0.0], [0.8671875, 0.03076172], [0.69140625, 0.11962891], [0.50390625, 0.25976562], [0.34765625, 0.41601562], [0.22949219, 0.5625], [0.14550781, 0.6875], [0.09179688, 0.78125], [0.05639648, 0.8515625], [0.03540039, 0.8984375], [0.02124023, 0.93359375], [0.01269531, 0.95703125], [0.00750732, 0.97265625], [0.00509644, 0.98046875], [0.00283813, 0.98828125], [0.0, 1.0]], np.float32)


def bf(a):   # round to nearest even bf16, kept as float32 (numpy only: the NPU test container has no ml_dtypes)
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + ((u >> 16) & 1) + 0x7FFF) & 0xFFFF0000).astype(np.uint32).view(np.float32)


def tanh_lut(u):
    xc = np.maximum(np.minimum(bf(u), np.float32(4 - 1 / 64)), np.float32(-4))
    i = np.floor(xc * 4).astype(np.int64) + 16
    return bf(SEGS[i, 1] + SEGS[i, 0] * xc)


def gelu_lut(x):
    x = bf(x); x2 = bf(x * x); w = bf(1 + np.float32(0.044715) * x2); u = bf(bf(x * w) * np.float32(0.7978845608))
    h = bf(np.float32(0.5) * tanh_lut(u) + np.float32(0.5))
    return bf(x * h)


def gelu_kernel(x):
    """Model of gelu16() in ocr/kernels/conv_ocr.cc: x bf16 values -> bf16 values (fp32 accumulates, bf16 between ops)."""
    x = bf(x); x2 = bf(x * x); w = bf(np.float32(0.7978845608) + bf(np.float32(0.0356774081)) * x2); u = bf(x * w)
    h = bf(np.float32(0.5) + np.float32(0.5) * tanh_lut(u))
    return bf(x * h)

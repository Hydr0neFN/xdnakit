# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Stem max pooling 3x3 stride 2 pad 1 (int8) on the conv core (kernels/aie2/conv_i8.cc, flag F_MAXP).

One step takes two horizontal taps of the window for M output pixels: A tile = [M][2 x N channels], i.e. input pixels
(2x+p, 2x+p+1) of row 2y+dy for p in (0, 1). Max is idempotent, so the overlapping pairs (0,1) and (1,2) cover a
3-wide row: 6 steps per output tile. In NHWC with N = 64 channels the two pixels are 128 contiguous bytes and a tile row
of tv pixels is tv * 128 contiguous bytes, so a memory-tile view per (dy, p) needs only 2 dims: [th rows][tv * 128 B].
Padding is -128 (the int8 minimum), not 0.
"""
import numpy as np
from design.tile import F_FIRST, F_LAST, F_MAXP, F_RELU, K, M, N, w_tile

K_POOL, S_POOL, PAD_POOL = 3, 2, 1
STEPS = [(dy, p) for dy in range(K_POOL) for p in (0, 1)]          # 6 steps per output tile


def maxpool_ref(x, relu=False):
    """x [H][W][C] int8 -> [H/2][W/2][C]: 3x3 stride 2 pad 1 (pad = -128), optional ReLU."""
    h, w, c = x.shape; xp = np.full((h + 2, w + 2, c), -128, np.int8); xp[1:-1, 1:-1] = x
    ho, wo = (h + 2 - K_POOL) // S_POOL + 1, (w + 2 - K_POOL) // S_POOL + 1
    y = np.full((ho, wo, c), -128, np.int8)
    for dy in range(K_POOL):
        for dx in range(K_POOL):
            y = np.maximum(y, xp[dy:dy + S_POOL * ho:S_POOL, dx:dx + S_POOL * wo:S_POOL])
    return np.maximum(y, 0).astype(np.int8) if relu else y


def maxpool_tiles(x, th=16, tv=4, relu=False):
    """Host stream for one core: A [steps][M][K], W [steps] flag tiles, expected Y [outs][M][N] (tiles row-major)."""
    h, w, c = x.shape; assert c == N and K == 2 * N and th * tv == M
    xp = np.full((h + 2, w + 3, c), -128, np.int8); xp[1:h + 1, 1:w + 1] = x      # one extra column for pair (1,2)
    y = maxpool_ref(x, relu); ho, wo = y.shape[:2]; assert ho % th == 0 and wo % tv == 0
    A, W, Y = [], [], []
    for ty in range(ho // th):
        for tx in range(wo // tv):
            r = S_POOL * np.arange(ty * th, ty * th + th)[:, None]; q = S_POOL * np.arange(tx * tv, tx * tv + tv)[None, :]
            for i, (dy, p) in enumerate(STEPS):
                a = np.concatenate([xp[r + dy, q + p], xp[r + dy, q + p + 1]], -1)          # [th][tv][2N]
                A.append(a.reshape(M, K))
                f = F_MAXP | (F_FIRST if i == 0 else 0) | (F_LAST if i == len(STEPS) - 1 else 0) | (F_RELU if relu else 0)
                W.append(w_tile(np.zeros((N, K), np.int8), f))
            Y.append(y[ty * th:ty * th + th, tx * tv:tx * tv + tv].reshape(M, N))
    return np.stack(A), np.stack(W), np.stack(Y)


def kernel_model(A, W):
    """What the core computes from the stream (CPU model of kmax / kmax_out), for the CPU test."""
    out, s = [], None
    for a, wt in zip(A, W):
        f = int(np.frombuffer(wt[N * K:N * K + 4].tobytes(), "<i4")[0]); m = np.maximum(a[:, :N], a[:, N:])
        s = m if f & F_FIRST else np.maximum(s, m)
        if f & F_LAST: out.append(np.maximum(s, 0 if f & F_RELU else -128).astype(np.int8))
    return np.stack(out)

//===- conv_i8.h -----------------------------------------------*- C++ -*-===//
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// int8 convolution kernels for AIE2 (XDNA1): shared layout and parameter block.
//
//===----------------------------------------------------------------------===//
//
// One "W tile" = weights of one tap and one input block, then one parameter
// block. The parameter block makes the core program data driven: the same code
// runs every kernel size, channel count and residual setting.
//
// Layouts (M pixels, K input channels, N output channels):
//   A    int8  [K/8][M][8]                pixels are in any order the DMA makes
//   W    int8  [N/16][K/8][2][8 in][8 out]
//   S    int32 [N/16][M/16][4][2][4 px][8 ch]
//   OUT  int8  [N/8][M][8]                the core DMA sends it as rows [M][N]
//   RES  same as A with K = 2 * N; `res_block` selects the first channel block
//
#ifndef CONV_TFM_H
#define CONV_TFM_H
#include <stdint.h>

#ifndef DIM_M
#define DIM_M 64
#endif
#ifndef DIM_K
#define DIM_K 128
#endif
#ifndef DIM_N
#define DIM_N 64
#endif

enum : int32_t {
  F_FIRST = 1, // start the sums from the bias instead of the stored sums
  F_MAC = 2,   // run the multiply-accumulate step
  F_LAST = 4,  // requantize and emit the output tile
  F_RES = 8,   // the A tile of this step is the residual input
  F_RELU = 16, // clamp at zero
  F_BENCH = 32, // conv_bench.cc only: measure cycles, emit them as int32
  F_MAXP = 64, // max pooling step: the A tile is [M][2 taps x N channels]; running max in S (int8), K2 copies it
  F_BF16 = 128, // bf16 step (kernels/aie2/conv_bf16.h): fp32 sums, two output tiles per F_LAST
  F_CAST = 256, // unused in the TFM cores
  F_GELU = 512, // bf16 step: tanh-approximation GELU on the sums (+ residual) before the bf16 rounding
  F_DQ = 2048, // int8 step with bf16 dequant epilogue (k2dq), with F_BF16 for the two output tiles
  F_SCL = 4096, // T0f: per-token scale step: copies the A tile bytes 0..511 (4 x bf16 ds per pixel) to g_scl, no sums
  F_ROW = 1024, // rowop core: row operation `rq` (RO_*) on the A tile, bf16 result in S
};

// Requant modes. All round half to even and saturate to int8. RQ_FAST16 rounds
// twice (sum >> pre to int16, then the product); the others round once.
enum : int32_t {
  RQ_SHIFT8 = 0, // shift per block of 8 channels, no multiplier, no residual
  RQ_MUL16 = 1,  // int16 multiplier per channel, shift per block of 8 channels
  RQ_MUL32 = 2,  // int16 multiplier and shift per channel (packed as int32 M)
  RQ_FAST16 = 3, // like RQ_MUL16, but the sum is first rounded to int16 (>> pre)
};

struct alignas(32) ConvParams {
  int32_t flags;     // F_*
  int32_t rq;        // RQ_*
  int32_t kb;        // input channel blocks of 8 in this tile
  int32_t res_block; // first channel block of the residual for this core
  int32_t pad0[4];
  int32_t bias[DIM_N];
  int32_t mult[DIM_N];     // RQ_MUL16: fits int16. RQ_MUL32: full int32
  int16_t res_mult[DIM_N]; // multiplier of the residual at the same shift
  int32_t shift[DIM_N / 8];
  int32_t pre[DIM_N / 8]; // RQ_FAST16 only
};

enum : int32_t { RO_LN = 0, RO_LN_AFFINE = 1, RO_SOFTMAX = 2, RO_LNQ = 3, RO_Q = 4, RO_LNQT = 5, RO_QT = 6 }; // rowop codes in ConvParams::rq

#endif

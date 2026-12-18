//===- gemm_tfm.cc ---------------------------------------------*- C++ -*-===//
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Transformer GEMM-only core program. Derived from kernels/aie2/conv_i8.cc (int8 k1/k2,
// register blocking after mlir-aie aie_kernels/aie2/mm.cc, (C) AMD, same licence), the bf16 steps of conv_bf16.h and
// the GELU of ocr/kernels/conv_ocr.cc (tanh table: mlir-aie aie_runtime_lib/AIE2/lut_based_ops.cpp, (C) AMD, same
// licence). Dropped against the CNN core: max pooling, the int8 -> bf16 cast pass. Same W tile / params layout
// and exports (conv_flags / conv_k1 / conv_k2 / conv_k2h). K64 step: int8 with kb = 8 (A and W tiles hold K = 64 in
// the first 8 blocks), bf16 is K = 64 per step by construction.
// Variants: -DTFM_I8=0/1 -DTFM_BF16=0/1 -DTFM_GELU=0/1.
//
//===----------------------------------------------------------------------===//
#include "conv_tfm.h"
#include <aie_api/aie.hpp>
#include "aie_bank_placement.h"
#include "common/bf16_limbs.h"
#ifndef TFM_I8
#define TFM_I8 1
#endif
#ifndef TFM_BF16
#define TFM_BF16 1
#endif
#ifndef TFM_GELU
#define TFM_GELU 1
#endif

#define STR_(x) #x
#define MIN_ITER(x) _Pragma(STR_(clang loop min_iteration_count(x)))

#if TFM_I8
static constexpr unsigned Z = DIM_M / 16, J = DIM_N / 16, M4 = DIM_M / 4;
static_assert(DIM_M % 16 == 0 && DIM_N % 16 == 0 && DIM_K % 8 == 0);

// ---------------------------------------------------------------- K1
// S += A * W over kb input blocks of 8 channels. FIRST: S = bias + A * W.
template <bool FIRST>
static inline __attribute__((always_inline)) void
k1(const int8_t *__restrict A, const int8_t *__restrict W,
   const int32_t *__restrict bias, int32_t *__restrict S, int kb) {
  for (unsigned j = 0; j < J; j++) {
    v32acc32 b0, b1;
    if constexpr (FIRST) {
      aie::vector<int32_t, 8> v0 = aie::load_v<8>(bias + 16 * j);
      aie::vector<int32_t, 8> v1 = aie::load_v<8>(bias + 16 * j + 8);
      aie::vector<int32_t, 16> w0 = aie::concat(v0, v0), w1 = aie::concat(v1, v1);
      b0 = (v32acc32)concat((v16acc32)(v16int32)w0, (v16acc32)(v16int32)w0);
      b1 = (v32acc32)concat((v16acc32)(v16int32)w1, (v16acc32)(v16int32)w1);
    }
    const int8_t *__restrict pw0 = W + j * (DIM_K / 8) * 128; // full K is packed, kb may be smaller
    for (unsigned z = 0; z < Z; z++) {
      const v32int8 *__restrict pa = (const v32int8 *)(A + z * 128);
      const v64int8 *__restrict pw = (const v64int8 *)pw0;
      const v32acc32 *__restrict pl = (const v32acc32 *)S;
      v32acc32 c00, c01, c10, c11, c20, c21, c30, c31;
      if constexpr (FIRST) {
        c00 = c10 = c20 = c30 = b0;
        c01 = c11 = c21 = c31 = b1;
      } else {
        c00 = pl[0];
        c01 = pl[1];
        c10 = pl[2];
        c11 = pl[3];
        c20 = pl[4];
        c21 = pl[5];
        c30 = pl[6];
        c31 = pl[7];
      }
      MIN_ITER(8)
      for (int k = 0; k < kb - 1; k++) {
        v64int8 a0 = set_v64int8(0, *pa++);
        v64int8 a1 = set_v64int8(0, *pa++);
        v64int8 a2 = set_v64int8(0, *pa++);
        v64int8 a3 = set_v64int8(0, *pa);
        pa += (DIM_M * 8) / 32 - 3;
        v64int8 w0 = *pw++;
        v64int8 w1 = *pw++;
        c00 = mac_4x8_8x8(a0, w0, c00);
        c01 = mac_4x8_8x8(a0, w1, c01);
        c10 = mac_4x8_8x8(a1, w0, c10);
        c11 = mac_4x8_8x8(a1, w1, c11);
        c20 = mac_4x8_8x8(a2, w0, c20);
        c21 = mac_4x8_8x8(a2, w1, c21);
        c30 = mac_4x8_8x8(a3, w0, c30);
        c31 = mac_4x8_8x8(a3, w1, c31);
      }
{
        v64int8 a0 = set_v64int8(0, *pa++);
        v64int8 a1 = set_v64int8(0, *pa++);
        v64int8 a2 = set_v64int8(0, *pa++);
        v64int8 a3 = set_v64int8(0, *pa);
        pa += (DIM_M * 8) / 32 - 3;
        v64int8 w0 = *pw++;
        v64int8 w1 = *pw++;
      v32acc32 *__restrict pq = (v32acc32 *)S;
        pq[0] = mac_4x8_8x8(a0, w0, c00);
        pq[1] = mac_4x8_8x8(a0, w1, c01);
        pq[2] = mac_4x8_8x8(a1, w0, c10);
        pq[3] = mac_4x8_8x8(a1, w1, c11);
        pq[4] = mac_4x8_8x8(a2, w0, c20);
        pq[5] = mac_4x8_8x8(a2, w1, c21);
        pq[6] = mac_4x8_8x8(a3, w0, c30);
        pq[7] = mac_4x8_8x8(a3, w1, c31);
}
      S += 256;
    }
  }
}

// ---------------------------------------------------------------- K2
static inline __attribute__((always_inline)) v32int16 lo16(v16int32 a) {
  return shuffle(a, broadcast_zero_to_v16int32(), T16_32x2_lo);
}
static inline __attribute__((always_inline)) v32int16 hi16(v16int32 a) {
  return shuffle(a, broadcast_zero_to_v16int32(), T16_32x2_hi);
}
static inline __attribute__((always_inline)) v32int16 half(v16int16 a) {
  // upper lanes must be a real zero: set_v32int16 leaves them undefined (nondeterministic residual errors on the NPU)
  return concat(a, extract_v16int16(broadcast_zero_to_v32int16(), 0));
}

// 16 sums (int32) times 16 multipliers -> acc64, exact.
template <int RQ>
static inline __attribute__((always_inline)) v16acc64 scale(v16int32 s, v32int16 ml, v32int16 mh) {
  v32int16 sl = lo16(s), sh = hi16(s);
  if constexpr (RQ == RQ_MUL16) { // ml is signed, mh is not used
    v16acc64 a = mul_elem_16_2_conf(sh, 1, ml, 1, 0);
    return mac_elem_16_2_conf(sl, 0, ml, 1, a, 0, 1, 0, 0);
  } else { // M = mh * 2^16 + ml, ml unsigned
    v16acc64 a = mul_elem_16_2_conf(sh, 1, mh, 1, 0);
    a = mac_elem_16_2_conf(sh, 1, ml, 0, a, 0, 1, 0, 0);
    a = mac_elem_16_2_conf(sl, 0, mh, 1, a, 0, 0, 0, 0);
    return mac_elem_16_2_conf(sl, 0, ml, 0, a, 0, 1, 0, 0);
  }
}

template <int RQ, bool RES>
static void k2(const int32_t *__restrict S, const ConvParams *__restrict P,
               const int8_t *__restrict R, int8_t *__restrict O) {
  const v64int8 vmin = broadcast_to_v64int8((P->flags & F_RELU) ? 0 : -128);
  v32int8 *__restrict po = (v32int8 *)O;
  const v32int8 *__restrict pr = (const v32int8 *)R;
  for (unsigned b = 0; b < DIM_N / 8; b++) { // one block of 8 output channels
    const v32acc32 *__restrict ps = (const v32acc32 *)(S + (b / 2) * (DIM_M * 16) + (b & 1) * 32);
    const int sh = P->shift[b], pre = P->pre[b];
    const v8int32 m = *(const v8int32 *)(P->mult + 8 * b);
    const v8int16 q = *(const v8int16 *)(P->res_mult + 8 * b);
    const v16int32 mm = concat(m, m);
    const v32int16 ml = lo16(mm), mh = hi16(mm), mr = half(concat(q, q));
    const v32int16 m4 = concat(extract_v16int16(shuffle(mm, mm, T16_32x2_lo), 0), extract_v16int16(shuffle(mm, mm, T16_32x2_lo), 0));
    const v32int16 r4 = concat(concat(q, q), concat(q, q));
    MIN_ITER(8)
    for (unsigned i = 0; i < M4; i++) {
      v32acc32 s = *ps;
      ps += 2;
      v32int8 o;
      if constexpr (RQ == RQ_SHIFT8) {
        o = srs_to_v32int8(s, sh, 1);
      } else if constexpr (RQ == RQ_FAST16) {
        v32acc32 a = mul_elem_32(srs_to_v32int16(s, pre, 1), m4);
        if constexpr (RES)
          a = mac_elem_32(unpack(*pr++), r4, a);
        o = srs_to_v32int8(a, sh, 1);
      } else {
        v16acc64 a0 = scale<RQ>((v16int32)extract_v16acc32(s, 0), ml, mh);
        v16acc64 a1 = scale<RQ>((v16int32)extract_v16acc32(s, 1), ml, mh);
        if constexpr (RES) {
          v32int16 x = unpack(*pr++);
          a0 = mac_elem_16_2(half(extract_v16int16(x, 0)), mr, a0);
          a1 = mac_elem_16_2(half(extract_v16int16(x, 1)), mr, a1);
        }
        // srs saturates to int16; the clamp makes it int8 (same as saturating the exact value)
        v32int16 h = concat(srs_to_v16int16(a0, sh, 1), srs_to_v16int16(a1, sh, 1));
        o = pack(min(max(h, broadcast_to_v32int16(-128)), broadcast_to_v32int16(127)));
      }
      *po++ = extract_v32int8(max(set_v64int8(0, o), vmin), 0);
    }
  }
}

#endif // TFM_I8

#if TFM_BF16
static constexpr unsigned KB16 = DIM_K / 2; // bf16 channels of one A tile
static_assert(DIM_M == 64 && DIM_N == 64 && KB16 == 64, "bf16 layout assumes 64x64x64");

#if TFM_GELU
AIE_BANK_A alignas(aie::vector_decl_align) float tanh_lut_ab[128] = {
    0.00000000000000000000000000000000, -1.00000000000000000000000000000000,
    0.00283813476562500000000000000000, -0.98828125000000000000000000000000,
    0.00000000000000000000000000000000, -1.00000000000000000000000000000000,
    0.00283813476562500000000000000000, -0.98828125000000000000000000000000,
    0.00509643554687500000000000000000, -0.98046875000000000000000000000000,
    0.00750732421875000000000000000000, -0.97265625000000000000000000000000,
    0.00509643554687500000000000000000, -0.98046875000000000000000000000000,
    0.00750732421875000000000000000000, -0.97265625000000000000000000000000,
    0.01269531250000000000000000000000, -0.95703125000000000000000000000000,
    0.02124023437500000000000000000000, -0.93359375000000000000000000000000,
    0.01269531250000000000000000000000, -0.95703125000000000000000000000000,
    0.02124023437500000000000000000000, -0.93359375000000000000000000000000,
    0.03540039062500000000000000000000, -0.89843750000000000000000000000000,
    0.05639648437500000000000000000000, -0.85156250000000000000000000000000,
    0.03540039062500000000000000000000, -0.89843750000000000000000000000000,
    0.05639648437500000000000000000000, -0.85156250000000000000000000000000,
    0.09179687500000000000000000000000, -0.78125000000000000000000000000000,
    0.14550781250000000000000000000000, -0.68750000000000000000000000000000,
    0.09179687500000000000000000000000, -0.78125000000000000000000000000000,
    0.14550781250000000000000000000000, -0.68750000000000000000000000000000,
    0.22949218750000000000000000000000, -0.56250000000000000000000000000000,
    0.34765625000000000000000000000000, -0.41601562500000000000000000000000,
    0.22949218750000000000000000000000, -0.56250000000000000000000000000000,
    0.34765625000000000000000000000000, -0.41601562500000000000000000000000,
    0.50390625000000000000000000000000, -0.25976562500000000000000000000000,
    0.69140625000000000000000000000000, -0.11962890625000000000000000000000,
    0.50390625000000000000000000000000, -0.25976562500000000000000000000000,
    0.69140625000000000000000000000000, -0.11962890625000000000000000000000,
    0.86718750000000000000000000000000, -0.03076171875000000000000000000000,
    1.00000000000000000000000000000000, 0.00000000000000000000000000000000,
    0.86718750000000000000000000000000, -0.03076171875000000000000000000000,
    1.00000000000000000000000000000000, 0.00000000000000000000000000000000,
    1.00000000000000000000000000000000, 0.00000000000000000000000000000000,
    0.86718750000000000000000000000000, 0.03076171875000000000000000000000,
    1.00000000000000000000000000000000, 0.00000000000000000000000000000000,
    0.86718750000000000000000000000000, 0.03076171875000000000000000000000,
    0.69140625000000000000000000000000, 0.11962890625000000000000000000000,
    0.50390625000000000000000000000000, 0.25976562500000000000000000000000,
    0.69140625000000000000000000000000, 0.11962890625000000000000000000000,
    0.50390625000000000000000000000000, 0.25976562500000000000000000000000,
    0.34765625000000000000000000000000, 0.41601562500000000000000000000000,
    0.22949218750000000000000000000000, 0.56250000000000000000000000000000,
    0.34765625000000000000000000000000, 0.41601562500000000000000000000000,
    0.22949218750000000000000000000000, 0.56250000000000000000000000000000,
    0.14550781250000000000000000000000, 0.68750000000000000000000000000000,
    0.09179687500000000000000000000000, 0.78125000000000000000000000000000,
    0.14550781250000000000000000000000, 0.68750000000000000000000000000000,
    0.09179687500000000000000000000000, 0.78125000000000000000000000000000,
    0.05639648437500000000000000000000, 0.85156250000000000000000000000000,
    0.03540039062500000000000000000000, 0.89843750000000000000000000000000,
    0.05639648437500000000000000000000, 0.85156250000000000000000000000000,
    0.03540039062500000000000000000000, 0.89843750000000000000000000000000,
    0.02124023437500000000000000000000, 0.93359375000000000000000000000000,
    0.01269531250000000000000000000000, 0.95703125000000000000000000000000,
    0.02124023437500000000000000000000, 0.93359375000000000000000000000000,
    0.01269531250000000000000000000000, 0.95703125000000000000000000000000,
    0.00750732421875000000000000000000, 0.97265625000000000000000000000000,
    0.00509643554687500000000000000000, 0.98046875000000000000000000000000,
    0.00750732421875000000000000000000, 0.97265625000000000000000000000000,
    0.00509643554687500000000000000000, 0.98046875000000000000000000000000,
    0.00283813476562500000000000000000, 0.98828125000000000000000000000000,
    0.00000000000000000000000000000000, 1.00000000000000000000000000000000,
    0.00283813476562500000000000000000, 0.98828125000000000000000000000000,
    0.00000000000000000000000000000000, 1.00000000000000000000000000000000,
};
AIE_BANK_A alignas(aie::vector_decl_align) float tanh_lut_cd[128] = {
    0.00000000000000000000000000000000, -1.00000000000000000000000000000000,
    0.00283813476562500000000000000000, -0.98828125000000000000000000000000,
    0.00000000000000000000000000000000, -1.00000000000000000000000000000000,
    0.00283813476562500000000000000000, -0.98828125000000000000000000000000,
    0.00509643554687500000000000000000, -0.98046875000000000000000000000000,
    0.00750732421875000000000000000000, -0.97265625000000000000000000000000,
    0.00509643554687500000000000000000, -0.98046875000000000000000000000000,
    0.00750732421875000000000000000000, -0.97265625000000000000000000000000,
    0.01269531250000000000000000000000, -0.95703125000000000000000000000000,
    0.02124023437500000000000000000000, -0.93359375000000000000000000000000,
    0.01269531250000000000000000000000, -0.95703125000000000000000000000000,
    0.02124023437500000000000000000000, -0.93359375000000000000000000000000,
    0.03540039062500000000000000000000, -0.89843750000000000000000000000000,
    0.05639648437500000000000000000000, -0.85156250000000000000000000000000,
    0.03540039062500000000000000000000, -0.89843750000000000000000000000000,
    0.05639648437500000000000000000000, -0.85156250000000000000000000000000,
    0.09179687500000000000000000000000, -0.78125000000000000000000000000000,
    0.14550781250000000000000000000000, -0.68750000000000000000000000000000,
    0.09179687500000000000000000000000, -0.78125000000000000000000000000000,
    0.14550781250000000000000000000000, -0.68750000000000000000000000000000,
    0.22949218750000000000000000000000, -0.56250000000000000000000000000000,
    0.34765625000000000000000000000000, -0.41601562500000000000000000000000,
    0.22949218750000000000000000000000, -0.56250000000000000000000000000000,
    0.34765625000000000000000000000000, -0.41601562500000000000000000000000,
    0.50390625000000000000000000000000, -0.25976562500000000000000000000000,
    0.69140625000000000000000000000000, -0.11962890625000000000000000000000,
    0.50390625000000000000000000000000, -0.25976562500000000000000000000000,
    0.69140625000000000000000000000000, -0.11962890625000000000000000000000,
    0.86718750000000000000000000000000, -0.03076171875000000000000000000000,
    1.00000000000000000000000000000000, 0.00000000000000000000000000000000,
    0.86718750000000000000000000000000, -0.03076171875000000000000000000000,
    1.00000000000000000000000000000000, 0.00000000000000000000000000000000,
    1.00000000000000000000000000000000, 0.00000000000000000000000000000000,
    0.86718750000000000000000000000000, 0.03076171875000000000000000000000,
    1.00000000000000000000000000000000, 0.00000000000000000000000000000000,
    0.86718750000000000000000000000000, 0.03076171875000000000000000000000,
    0.69140625000000000000000000000000, 0.11962890625000000000000000000000,
    0.50390625000000000000000000000000, 0.25976562500000000000000000000000,
    0.69140625000000000000000000000000, 0.11962890625000000000000000000000,
    0.50390625000000000000000000000000, 0.25976562500000000000000000000000,
    0.34765625000000000000000000000000, 0.41601562500000000000000000000000,
    0.22949218750000000000000000000000, 0.56250000000000000000000000000000,
    0.34765625000000000000000000000000, 0.41601562500000000000000000000000,
    0.22949218750000000000000000000000, 0.56250000000000000000000000000000,
    0.14550781250000000000000000000000, 0.68750000000000000000000000000000,
    0.09179687500000000000000000000000, 0.78125000000000000000000000000000,
    0.14550781250000000000000000000000, 0.68750000000000000000000000000000,
    0.09179687500000000000000000000000, 0.78125000000000000000000000000000,
    0.05639648437500000000000000000000, 0.85156250000000000000000000000000,
    0.03540039062500000000000000000000, 0.89843750000000000000000000000000,
    0.05639648437500000000000000000000, 0.85156250000000000000000000000000,
    0.03540039062500000000000000000000, 0.89843750000000000000000000000000,
    0.02124023437500000000000000000000, 0.93359375000000000000000000000000,
    0.01269531250000000000000000000000, 0.95703125000000000000000000000000,
    0.02124023437500000000000000000000, 0.93359375000000000000000000000000,
    0.01269531250000000000000000000000, 0.95703125000000000000000000000000,
    0.00750732421875000000000000000000, 0.97265625000000000000000000000000,
    0.00509643554687500000000000000000, 0.98046875000000000000000000000000,
    0.00750732421875000000000000000000, 0.97265625000000000000000000000000,
    0.00509643554687500000000000000000, 0.98046875000000000000000000000000,
    0.00283813476562500000000000000000, 0.98828125000000000000000000000000,
    0.00000000000000000000000000000000, 1.00000000000000000000000000000000,
    0.00283813476562500000000000000000, 0.98828125000000000000000000000000,
    0.00000000000000000000000000000000, 1.00000000000000000000000000000000,
};
// aie::linear_approx<bfloat16, aie::lut<4, float, bfloat16>> with step_bits
// -2 and bias 16, written out: 32 segments of 0.25 over [-4, 4), each
// offset + slope * x. The object form is rebuilt on every call, and its
// scratchpad member makes it escape, so each call stored the whole object to
// the stack and read the input back through it.
inline __attribute__((always_inline)) v16bfloat16
getTanhBf16(v16bfloat16 vInput) {
  // Byte offset of the segment: floor(x * 4) entries of 16 bytes, relative to
  // the middle of the table. x is clamped to the table's range first; the end
  // segments have slope 0, so the result is unchanged, and +-inf no longer
  // makes 0 * inf.
  constexpr int bias_bytes = 16 << 4;
  const float *lut_ab = tanh_lut_ab + bias_bytes / sizeof(float);
  const float *lut_cd = tanh_lut_cd + bias_bytes / sizeof(float);
  aie::vector<bfloat16, 16> xc = aie::max(
      aie::min(aie::vector<bfloat16, 16>(vInput), bfloat16(4.0f - 1.0f / 64)),
      bfloat16(-4.0f));
  v16int32 index = bfloat16_to_int(xc, 6);

  v32bfloat16 coeff0, coeff1;
  load_lut_2x_float(lut_ab, lut_cd, index, coeff0, coeff1);
  v16accfloat offset = (v16accfloat)::shuffle(coeff0, coeff1, T32_16x2_hi);
  v32bfloat16 slope = ::shuffle(coeff0, coeff1, T16_16x4_lo);
  aie::vector<bfloat16, 32> x = aie::zeros<bfloat16, 32>();
  x.insert<16>(1, xc);

  aie::accum<accfloat, 16> result = mac_elem_16_2(slope, x, offset);
  return (v16bfloat16)result.to_vector<bfloat16>();
}

// GELU(x) = x * (0.5 + 0.5 * tanh(x * (a + b x^2))), a = sqrt(2/pi), b = a * 0.044715; bf16 vector ops, fp32 a and 0.5.
static inline __attribute__((always_inline)) aie::vector<bfloat16, 16> gelu16(aie::vector<bfloat16, 16> x) {
  const aie::vector<bfloat16, 16> cb = aie::broadcast<bfloat16, 16>(0.0356774081f);
  aie::vector<bfloat16, 16> x2 = aie::mul(x, x).to_vector<bfloat16>();
  aie::accum<accfloat, 16> w;
  w.from_vector(aie::broadcast<float, 16>(0.7978845608f));
  w = aie::mac(w, x2, cb);
  aie::vector<bfloat16, 16> u = aie::mul(x, w.to_vector<bfloat16>()).to_vector<bfloat16>();
  aie::vector<bfloat16, 16> th = getTanhBf16(u);
  aie::accum<accfloat, 16> h;
  h.from_vector(aie::broadcast<float, 16>(0.5f));
  h = aie::mac(h, th, aie::broadcast<bfloat16, 16>(0.5f));
  return aie::mul(x, h.to_vector<bfloat16>()).to_vector<bfloat16>();
}

#else
static inline aie::vector<bfloat16, 16> gelu16(aie::vector<bfloat16, 16> x) { return x; }
#endif
using MMULB = aie::mmul<4, 8, 4, bfloat16, bfloat16, accauto>;

template <bool FIRST>
static void k1_bf16(const bfloat16 *__restrict A, const bfloat16 *__restrict W,
                    const float *__restrict bias, float *__restrict S) {
  for (unsigned J = 0; J < 4; J++) {
    const bfloat16 *__restrict pw0 = W + J * (8 * 4 * 32);
    aie::vector<float, 16> bt[4];
    if constexpr (FIRST) {
      // tile [4 px][4 ch] of the bias, built with 32-bit copies (a 4-lane float vector does not exist on AIE2)
      const int32_t *__restrict bi = (const int32_t *)bias + 16 * J;
      for (unsigned b = 0; b < 4; b++) {
        alignas(64) int32_t tmp[16];
        for (unsigned i = 0; i < 16; i++) tmp[i] = bi[4 * b + (i & 3)];
        bt[b] = aie::load_v<16>((const float *)tmp);
      }
    }
    for (unsigned Z = 0; Z < 4; Z++) {
      float *__restrict ps = S + (J * 4 + Z) * 256;
      MMULB c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33;
      if constexpr (FIRST) {
        c00 = MMULB(bt[0]); c01 = MMULB(bt[1]); c02 = MMULB(bt[2]); c03 = MMULB(bt[3]);
        c10 = MMULB(bt[0]); c11 = MMULB(bt[1]); c12 = MMULB(bt[2]); c13 = MMULB(bt[3]);
        c20 = MMULB(bt[0]); c21 = MMULB(bt[1]); c22 = MMULB(bt[2]); c23 = MMULB(bt[3]);
        c30 = MMULB(bt[0]); c31 = MMULB(bt[1]); c32 = MMULB(bt[2]); c33 = MMULB(bt[3]);
      } else {
        c00 = MMULB(aie::load_v<16>(ps + 0 * 16)); c01 = MMULB(aie::load_v<16>(ps + 1 * 16));
        c02 = MMULB(aie::load_v<16>(ps + 2 * 16)); c03 = MMULB(aie::load_v<16>(ps + 3 * 16));
        c10 = MMULB(aie::load_v<16>(ps + 4 * 16)); c11 = MMULB(aie::load_v<16>(ps + 5 * 16));
        c12 = MMULB(aie::load_v<16>(ps + 6 * 16)); c13 = MMULB(aie::load_v<16>(ps + 7 * 16));
        c20 = MMULB(aie::load_v<16>(ps + 8 * 16)); c21 = MMULB(aie::load_v<16>(ps + 9 * 16));
        c22 = MMULB(aie::load_v<16>(ps + 10 * 16)); c23 = MMULB(aie::load_v<16>(ps + 11 * 16));
        c30 = MMULB(aie::load_v<16>(ps + 12 * 16)); c31 = MMULB(aie::load_v<16>(ps + 13 * 16));
        c32 = MMULB(aie::load_v<16>(ps + 14 * 16)); c33 = MMULB(aie::load_v<16>(ps + 15 * 16));
      }
      const bfloat16 *__restrict pa = A + Z * 64;   // block 0, pixel 16Z
      const bfloat16 *__restrict pw = pw0;
      MIN_ITER(8)
      for (unsigned kk = 0; kk < 8; kk++) {
        // blocks 2kk (channels 8kk..+3) and 2kk+1 (8kk+4..+7), 16 pixels each
        aie::vector<bfloat16, 32> x0 = aie::load_v<32>(pa), x1 = aie::load_v<32>(pa + 256);
        aie::vector<bfloat16, 32> y0 = aie::load_v<32>(pa + 32), y1 = aie::load_v<32>(pa + 256 + 32);
        pa += 512;
        auto [a0, a1] = aie::interleave_zip(x0, x1, 4); // rows 0-3, 4-7 as 4x8
        auto [a2, a3] = aie::interleave_zip(y0, y1, 4); // rows 8-11, 12-15
        aie::vector<bfloat16, 32> b0 = aie::load_v<32>(pw), b1 = aie::load_v<32>(pw + 32);
        aie::vector<bfloat16, 32> b2 = aie::load_v<32>(pw + 64), b3 = aie::load_v<32>(pw + 96);
        pw += 128;
        c00.mac(a0, b0); c01.mac(a0, b1); c02.mac(a0, b2); c03.mac(a0, b3);
        c10.mac(a1, b0); c11.mac(a1, b1); c12.mac(a1, b2); c13.mac(a1, b3);
        c20.mac(a2, b0); c21.mac(a2, b1); c22.mac(a2, b2); c23.mac(a2, b3);
        c30.mac(a3, b0); c31.mac(a3, b1); c32.mac(a3, b2); c33.mac(a3, b3);
      }
      aie::store_v(ps + 0 * 16, c00.template to_vector<float>()); aie::store_v(ps + 1 * 16, c01.template to_vector<float>());
      aie::store_v(ps + 2 * 16, c02.template to_vector<float>()); aie::store_v(ps + 3 * 16, c03.template to_vector<float>());
      aie::store_v(ps + 4 * 16, c10.template to_vector<float>()); aie::store_v(ps + 5 * 16, c11.template to_vector<float>());
      aie::store_v(ps + 6 * 16, c12.template to_vector<float>()); aie::store_v(ps + 7 * 16, c13.template to_vector<float>());
      aie::store_v(ps + 8 * 16, c20.template to_vector<float>()); aie::store_v(ps + 9 * 16, c21.template to_vector<float>());
      aie::store_v(ps + 10 * 16, c22.template to_vector<float>()); aie::store_v(ps + 11 * 16, c23.template to_vector<float>());
      aie::store_v(ps + 12 * 16, c30.template to_vector<float>()); aie::store_v(ps + 13 * 16, c31.template to_vector<float>());
      aie::store_v(ps + 14 * 16, c32.template to_vector<float>()); aie::store_v(ps + 15 * 16, c33.template to_vector<float>());
    }
  }
}

// Output tile `h` (pixels 32h .. 32h+31): fp32 sums (+ residual) (ReLU) -> bf16, round to nearest even.
// The residual is the A tile of this step: [16 blocks][64 px][4], block 8*(ch/32) + (ch%32)/4.
template <bool RES, bool GELU>
static void k2_bf16(const float *__restrict S, const bfloat16 *__restrict R, bool relu, unsigned h,
                    bfloat16 *__restrict O) {
  const aie::vector<bfloat16, 16> zero = aie::zeros<bfloat16, 16>();
  for (unsigned nb = 0; nb < 8; nb++) {
    // channel groups of 4: n4 = nb (row half 0) and n4 = 8 + nb (row half 1)
    const float *__restrict s0 = S + (nb / 4) * 1024 + (nb % 4) * 16;
    const float *__restrict s1 = S + (2 + nb / 4) * 1024 + (nb % 4) * 16;
    bfloat16 *__restrict po = O + nb * 256;
    MIN_ITER(8)
    for (unsigned g = 0; g < 8; g++) {
      const unsigned px = 32 * h + 4 * g, off = (px / 16) * 256 + ((px % 16) / 4) * 64;
      aie::accum<accfloat, 16> a0, a1;
      a0.from_vector(aie::load_v<16>(s0 + off));
      a1.from_vector(aie::load_v<16>(s1 + off));
      if constexpr (RES) {
        aie::accum<accfloat, 16> r0, r1;
        r0.from_vector(aie::load_v<16>(R + (nb * 64 + px) * 4));
        r1.from_vector(aie::load_v<16>(R + ((8 + nb) * 64 + px) * 4));
        a0 = aie::add(a0, r0);
        a1 = aie::add(a1, r1);
      }
      aie::vector<bfloat16, 16> v0 = a0.template to_vector<bfloat16>(), v1 = a1.template to_vector<bfloat16>();
      if constexpr (GELU) { v0 = gelu16(v0); v1 = gelu16(v1); }
      else if (relu) { v0 = aie::max(v0, zero); v1 = aie::max(v1, zero); }
      auto [o0, o1] = aie::interleave_zip(v0, v1, 4);
      aie::store_v(po + 8 * g * 4, aie::concat(o0, o1));
    }
  }
}

#endif // TFM_BF16

#if TFM_I8 && TFM_BF16 && TFM_GELU
// int8 GEMM epilogue with GELU (T0a2): sums (int32, bias already in) -> x = bf16(sum dq) with dq a bf16 per output channel
// (bits in res_mult[ch]; the sum is split in two bf16 limbs, so one rounding) -> bf16 GELU (gelu16) -> int8 = round(gelu os),
// os = bf16 bits in pad0[2], saturated. Same S and O layouts as k2.
static void k2_gelu8(const int32_t *__restrict S, const ConvParams *__restrict P, int8_t *__restrict O) {
  const aie::vector<bfloat16, 16> os = aie::broadcast<bfloat16, 16>(__builtin_bit_cast(bfloat16, (int16_t)P->pad0[2]));
  int8_t *__restrict po = O;
  for (unsigned b = 0; b < DIM_N / 8; b++) {
    const int32_t *__restrict ps = S + (b / 2) * (DIM_M * 16) + (b & 1) * 32;
    aie::vector<int16, 8> q = aie::load_v<8>(P->res_mult + 8 * b);
    const aie::vector<bfloat16, 16> dq = aie::vector_cast<bfloat16>(aie::concat(q, q));
    MIN_ITER(8)
    for (unsigned i = 0; i < M4; i++) {
      aie::vector<int8, 16> o8[2];
      for (unsigned h = 0; h < 2; h++) {
        aie::accum<accfloat, 16> fa;
        fa.from_vector(aie::to_float(aie::load_v<16>(ps + 16 * h), 0));
        aie::accum<accfloat, 16> xa = mac_elem_16_2(limbs(fa), bf16_pair(dq, dq), aie::zeros<accfloat, 16>());
        aie::vector<bfloat16, 16> gx = gelu16(xa.template to_vector<bfloat16>());
        o8[h] = aie::to_fixed<int8>(aie::mul(gx, os).template to_vector<float>(), 0);
      }
      ps += 64;
      aie::store_v(po, aie::concat(o8[0], o8[1]));
      po += 32;
    }
  }
}

// T0d: int8 sums (int32, bias in) -> bf16: x = sum * dq (dq = bf16 bits in res_mult[s], two-limb product, one rounding) (+ residual) -> bf16.
// Output half h = pixels 32h .. 32h+31 in the bf16 tile layout of k2_bf16 (L1 [nb][px][e][4 ch]); S channel s = 8 nb + 4 e + c is real channel 32 e + 4 nb + c.
// The residual is the A tile (bf16 K64): [16 units of 4 ch][64 px][4], unit 8e + nb.
template <bool RES>
static void k2dq(const int32_t *__restrict S, const ConvParams *__restrict P, const bfloat16 *__restrict R, unsigned h, bfloat16 *__restrict O) {
  for (unsigned b = 0; b < 8; b++) {
    const int32_t *__restrict ps = S + (b / 2) * (DIM_M * 16) + (b & 1) * 32 + h * 8 * 64;
    aie::vector<int16, 8> q = aie::load_v<8>(P->res_mult + 8 * b);
    const aie::vector<bfloat16, 16> dq = aie::vector_cast<bfloat16>(aie::concat(q, q));
    bfloat16 *__restrict po = O + b * 256;
    MIN_ITER(8)
    for (unsigned g = 0; g < 8; g++) {
      aie::vector<bfloat16, 16> rz[2];
      if constexpr (RES) {
        const unsigned px = 32 * h + 4 * g;
        auto [z0, z1] = aie::interleave_zip(aie::load_v<16>(R + (b * 64 + px) * 4), aie::load_v<16>(R + ((8 + b) * 64 + px) * 4), 4);
        rz[0] = z0; rz[1] = z1;
      }
      aie::vector<bfloat16, 16> o16[2];
      for (unsigned t = 0; t < 2; t++) {
        aie::accum<accfloat, 16> fa;
        fa.from_vector(aie::to_float(aie::load_v<16>(ps + 16 * t), 0));
        aie::accum<accfloat, 16> xa = mac_elem_16_2(limbs(fa), bf16_pair(dq, dq), aie::zeros<accfloat, 16>());
        if constexpr (RES) {
          aie::accum<accfloat, 16> ra; ra.from_vector(rz[t]);
          xa = aie::add(xa, ra);
        }
        o16[t] = xa.template to_vector<bfloat16>();
      }
      ps += 64;
      aie::store_v(po, aie::concat(o16[0], o16[1]));
      po += 32;
    }
  }
}
#endif

// ---------------------------------------------------------------- exports
static inline const ConvParams *params(const int8_t *W) {
  return (const ConvParams *)(W + DIM_K * DIM_N);
}

#if TFM_BF16
static inline void k2b(const int8_t *A, const int8_t *W, const int32_t *S, int8_t *O, unsigned h) {
  const ConvParams *P = params(W);
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const bool relu = P->flags & F_RELU;
  if (P->flags & F_GELU)
    (P->flags & F_RES) ? k2_bf16<true, true>((const float *)S, (const bfloat16 *)A, relu, h, (bfloat16 *)O)
                       : k2_bf16<false, true>((const float *)S, (const bfloat16 *)A, relu, h, (bfloat16 *)O);
  else
    (P->flags & F_RES) ? k2_bf16<true, false>((const float *)S, (const bfloat16 *)A, relu, h, (bfloat16 *)O)
                       : k2_bf16<false, false>((const float *)S, (const bfloat16 *)A, relu, h, (bfloat16 *)O);
}
#endif

static inline void k2d(const int8_t *A, const int8_t *W, const int32_t *S, int8_t *O, unsigned h) {
  const ConvParams *P = params(W);
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  ::aie::set_saturation(aie::saturation_mode::saturate);
  (P->flags & F_RES) ? k2dq<true>(S, P, (const bfloat16 *)A, h, (bfloat16 *)O) : k2dq<false>(S, P, (const bfloat16 *)A, h, (bfloat16 *)O);
  ::aie::set_saturation(aie::saturation_mode::none);
}

extern "C" {

int32_t conv_flags(const int8_t *W) { return *(const volatile int32_t *)&params(W)->flags; }

static void k1_run(const int8_t *__restrict A, const int8_t *__restrict W, int32_t *__restrict S) {
  const ConvParams *P = params(W);
#if TFM_BF16
  if ((P->flags & F_BF16) && !(P->flags & F_DQ)) {
    if (P->flags & F_FIRST)
      k1_bf16<true>((const bfloat16 *)A, (const bfloat16 *)W, (const float *)P->bias, (float *)S);
    else if (P->flags & F_MAC)
      k1_bf16<false>((const bfloat16 *)A, (const bfloat16 *)W, (const float *)P->bias, (float *)S);
    return;
  }
#endif
#if TFM_I8
  if (P->flags & F_FIRST)
    k1<true>(A, W, P->bias, S, P->kb);
  else if (P->flags & F_MAC)
    k1<false>(A, W, P->bias, S, P->kb);
#endif
}

// pad0[0] = repetitions of the k1 step, pad0[1] = of the k2 / k2h step (timing in L1; 0 = once)
void conv_k1(const int8_t *__restrict A, const int8_t *__restrict W, int32_t *__restrict S) {
  const int reps = params(W)->pad0[0];
  k1_run(A, W, S);
  for (int r = 1; r < reps; r++) k1_run(A, W, S);
}

static void k2_run(const int8_t *__restrict A, const int8_t *__restrict W, const int32_t *__restrict S, int8_t *__restrict O) {
#if TFM_BF16
  if (params(W)->flags & F_DQ) { k2d(A, W, S, O, 0); return; }
  if (params(W)->flags & F_BF16) { k2b(A, W, S, O, 0); return; }
#endif
#if TFM_I8
  const ConvParams *P = params(W);
#if TFM_BF16 && TFM_GELU
  if (P->flags & F_GELU) {
    ::aie::set_rounding(aie::rounding_mode::conv_even);
    ::aie::set_saturation(aie::saturation_mode::saturate);
    k2_gelu8(S, P, O);
    ::aie::set_saturation(aie::saturation_mode::none);
    return;
  }
#endif
  // T0d: the generic int8 requant epilogues (k2) are not linked; the int8 chain uses k2dq (bf16 out) and k2_gelu8 only

#endif
}

void conv_k2(const int8_t *__restrict A, const int8_t *__restrict W, const int32_t *__restrict S, int8_t *__restrict O) {
  const int reps = params(W)->pad0[1];
  k2_run(A, W, S, O);
  for (int r = 1; r < reps; r++) k2_run(A, W, S, O);
}

void conv_k2h(const int8_t *__restrict A, const int8_t *__restrict W, const int32_t *__restrict S, int8_t *__restrict O) {
#if TFM_BF16
  const int reps = params(W)->pad0[1];
  if (params(W)->flags & F_DQ) { k2d(A, W, S, O, 1); return; }
  k2b(A, W, S, O, 1);
  for (int r = 1; r < reps; r++) k2b(A, W, S, O, 1);
#endif
}
}

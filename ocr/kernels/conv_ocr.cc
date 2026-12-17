//===- conv_ocr.cc ---------------------------------------------*- C++ -*-===//
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// OCR core (O1/O2): the bf16 steps of kernels/aie2/conv_i8.cc + conv_bf16.h (same W-tile / params layout, same exports
// conv_flags / conv_k1 / conv_k2 / conv_k2h) without the int8 code, plus F_GELU: tanh-approximation GELU on the sums
// (+ residual) before the bf16 rounding of the output. tanh = the 32-segment table of mlir-aie
// aie_runtime_lib/AIE2/lut_based_ops.{h,cpp} (Copyright (C) 2022-2026 Advanced Micro Devices, Inc., same licence).
//
//===----------------------------------------------------------------------===//
#include "conv_ocr.h"
#include <aie_api/aie.hpp>
#include "aie_bank_placement.h"

#define STR_(x) #x
#define MIN_ITER(x) _Pragma(STR_(clang loop min_iteration_count(x)))

static constexpr unsigned KB16 = DIM_K / 2; // bf16 channels of one A tile
static_assert(DIM_M == 64 && DIM_N == 64 && KB16 == 64, "bf16 layout assumes 64x64x64");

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

// Ph2a max pooling step (bf16, flags F_BF16 | F_MAXP): S = max(S, A) for the 64 channels of this core, which are the
// 64 channels of this A tile. Sub-tile (J, Z, a, b) of S is the 16 contiguous bf16 values of A at block 4J + b, pixels
// 16Z + 4a .. +3 (same [4 px][4 ch] order). Exact: S only ever holds bf16 values.
static void k1_maxp_bf16(const bfloat16 *__restrict A, float *__restrict S, bool first) {
  for (unsigned J = 0; J < 4; J++)
    for (unsigned b = 0; b < 4; b++)
      for (unsigned Z = 0; Z < 4; Z++)
        for (unsigned a = 0; a < 4; a++) {
          const bfloat16 *__restrict pa = A + ((4 * J + b) * 64 + 16 * Z + 4 * a) * 4;
          float *__restrict ps = S + (((J * 4 + Z) * 4 + a) * 4 + b) * 16;
          aie::vector<bfloat16, 16> v = aie::load_v<16>(pa);
          if (!first) {
            aie::accum<accfloat, 16> s;
            s.from_vector(aie::load_v<16>(ps));
            v = aie::max(v, s.template to_vector<bfloat16>());
          }
          aie::accum<accfloat, 16> o;
          o.from_vector(v);
          aie::store_v(ps, o.template to_vector<float>());
        }
}


// ---------------------------------------------------------------- exports
static inline const ConvParams *params(const int8_t *W) {
  return (const ConvParams *)(W + DIM_K * DIM_N);
}

static inline void k2(const int8_t *A, const int8_t *W, const int32_t *S, int8_t *O, unsigned h) {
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

extern "C" {

int32_t conv_flags(const int8_t *W) { return *(const volatile int32_t *)&params(W)->flags; }

void conv_k1(const int8_t *__restrict A, const int8_t *__restrict W, int32_t *__restrict S) {
  const ConvParams *P = params(W);
  if (P->flags & F_MAXP)
    k1_maxp_bf16((const bfloat16 *)A, (float *)S, P->flags & F_FIRST);
  else if (P->flags & F_FIRST)
    k1_bf16<true>((const bfloat16 *)A, (const bfloat16 *)W, (const float *)P->bias, (float *)S);
  else if (P->flags & F_MAC)
    k1_bf16<false>((const bfloat16 *)A, (const bfloat16 *)W, (const float *)P->bias, (float *)S);
}

void conv_k2(const int8_t *__restrict A, const int8_t *__restrict W, const int32_t *__restrict S, int8_t *__restrict O) {
  k2(A, W, S, O, 0);
}

void conv_k2h(const int8_t *__restrict A, const int8_t *__restrict W, const int32_t *__restrict S, int8_t *__restrict O) {
  k2(A, W, S, O, 1);
}
}

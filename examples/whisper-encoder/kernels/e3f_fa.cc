// SPDX-License-Identifier: MIT
// E3f (2026-12-19): copy of e3d_fa.cc + E3C_K bit 256 (DMA-fed row-major K/V/Q, in-kernel K transpose, block counter).
// E3b: E3 kernel with levers E3C_K (1 zero-init QK mmul, 2 exp loop reordered, 4 row max as 8 chains, 8 loop pragmas).
// E3 fused flash attention core kernels (AIE2, bf16 mmul 4x8x4, fp32 scores / accumulator / stats).
// The mmul template (matmul_vectorized_4x4) and exp_diff16 are adapted from Xilinx/mlir-air programming_examples
// attn_npu1.cc (MIT, Copyright (C) 2025 Advanced Micro Devices, Inc.). The rest is new.
// One call pair per 64-key block: fa_k (K tile: S = Q K^T, online softmax stats, P) and fa_v (V tile: O = alpha O + P V).
// Layouts (all 4x4 / 4x8 block tiled, see e3_pack.py): Q [kb 8][rb 8][4][8] bf16; K / V tile = 64 B header + [nb 16][kb 8][8][4] bf16;
// S, Oacc fp32 [nb 16][rb 8][4][4]; P bf16 [kb 8][rb 8][4][8]; out bf16 [nb 16][rb 8][4][4].
#include <stdint.h>
#include <cmath>
#ifndef E3C_K
#define E3C_K 0
#endif
#ifndef E3C_C1
#define E3C_C1 -0.703125f
#define E3C_C2 0.240234375f
#endif
#ifndef E3C_SPLIT
#define E3C_SPLIT 0
#endif
#if E3C_K & 8
#define PR(n) _Pragma(#n)
#else
#define PR(n)
#endif
#ifndef E3C_MU
#define E3C_MU 1
#endif
#ifndef E3C_EU
#define E3C_EU 1
#endif
#define STR_(x) #x
#define LOOPU(n) _Pragma(STR_(clang loop unroll_count(n)))
#define chess_prepare_for_pipelining
#define chess_loop_range(...)
#define chess_flatten_loop
#include <aie_api/aie.hpp>
#ifndef E3_SCALE
#define E3_SCALE 0.125
#endif
static const double inv_sqrt_dk_val = E3_SCALE;
template <typename T_in, typename T_out, unsigned rowA, unsigned colA,
          unsigned colB, unsigned r, unsigned s, unsigned t,
          bool transpose_b = true, bool zinit = false>
static inline void matmul_vectorized_4x4(const T_in *__restrict pA,
                                         const T_in *__restrict pB,
                                         T_out *__restrict pC) {

  using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;
#define LDC(p) (zinit ? aie::zeros<T_out, MMUL::size_C>() : aie::load_v<MMUL::size_C>(p))


  PR(clang loop min_iteration_count(2))
  for (unsigned z = 0; z < rowA; z += 4)
    chess_prepare_for_pipelining chess_loop_range(2, ) {
      T_out *__restrict pC1 = pC + (z)*MMUL::size_C;
      T_out *__restrict pC2 = pC + ((z + 1)) * MMUL::size_C;
      T_out *__restrict pC3 = pC + ((z + 2)) * MMUL::size_C;
      T_out *__restrict pC4 = pC + ((z + 3)) * MMUL::size_C;

      PR(clang loop min_iteration_count(2))
      for (unsigned j = 0; j < colB; j += 4)
#ifdef OPT_PERF_ENABLED
        chess_flatten_loop
#endif
        {
          const T_in *__restrict pA1 = pA + (z)*MMUL::size_A;
          const T_in *__restrict pA2 = pA + ((z + 1)) * MMUL::size_A;
          const T_in *__restrict pA3 = pA + ((z + 2)) * MMUL::size_A;
          const T_in *__restrict pA4 = pA + ((z + 3)) * MMUL::size_A;

          const T_in *__restrict pB1 = pB + (j)*colA * MMUL::size_B;
          const T_in *__restrict pB2 = pB + ((j + 1)) * colA * MMUL::size_B;
          const T_in *__restrict pB3 = pB + ((j + 2)) * colA * MMUL::size_B;
          const T_in *__restrict pB4 = pB + ((j + 3)) * colA * MMUL::size_B;

          aie::vector<T_in, MMUL::size_A> A0 = aie::load_v<MMUL::size_A>(pA1);
          pA1 += rowA * MMUL::size_A;
          aie::vector<T_in, MMUL::size_A> A1 = aie::load_v<MMUL::size_A>(pA2);
          pA2 += rowA * MMUL::size_A;
          aie::vector<T_in, MMUL::size_A> A2 = aie::load_v<MMUL::size_A>(pA3);
          pA3 += rowA * MMUL::size_A;
          aie::vector<T_in, MMUL::size_A> A3 = aie::load_v<MMUL::size_A>(pA4);
          pA4 += rowA * MMUL::size_A;

          aie::vector<T_in, MMUL::size_B> B0, B1, B2, B3;
          if constexpr (transpose_b) {
            // K DMA k-major block layout: block (n=j, k=i) at i*colB+j.
            // Sub-tile elements are [n_in, k_in], transpose to [k_in, n_in].
            const T_in *__restrict pBk0 = pB + (0 * colB + j) * MMUL::size_B;
            const T_in *__restrict pBk1 =
                pB + (0 * colB + (j + 1)) * MMUL::size_B;
            const T_in *__restrict pBk2 =
                pB + (0 * colB + (j + 2)) * MMUL::size_B;
            const T_in *__restrict pBk3 =
                pB + (0 * colB + (j + 3)) * MMUL::size_B;
            B0 = aie::transpose(aie::load_v<MMUL::size_B>(pBk0), t, s);
            B1 = aie::transpose(aie::load_v<MMUL::size_B>(pBk1), t, s);
            B2 = aie::transpose(aie::load_v<MMUL::size_B>(pBk2), t, s);
            B3 = aie::transpose(aie::load_v<MMUL::size_B>(pBk3), t, s);
          } else {
            B0 = aie::load_v<MMUL::size_B>(pB1);
            B1 = aie::load_v<MMUL::size_B>(pB2);
            B2 = aie::load_v<MMUL::size_B>(pB3);
            B3 = aie::load_v<MMUL::size_B>(pB4);
          }
          pB1 += MMUL::size_B;
          pB2 += MMUL::size_B;
          pB3 += MMUL::size_B;
          pB4 += MMUL::size_B;

          aie::vector<T_out, MMUL::size_C> acc_C00 =
              LDC(pC1);
          aie::vector<T_out, MMUL::size_C> acc_C01 =
              LDC(pC1 + MMUL::size_C * rowA);
          aie::vector<T_out, MMUL::size_C> acc_C02 =
              LDC(pC1 + 2 * MMUL::size_C * rowA);
          aie::vector<T_out, MMUL::size_C> acc_C03 =
              LDC(pC1 + 3 * MMUL::size_C * rowA);

          aie::vector<T_out, MMUL::size_C> acc_C10 =
              LDC(pC2);
          aie::vector<T_out, MMUL::size_C> acc_C11 =
              LDC(pC2 + MMUL::size_C * rowA);
          aie::vector<T_out, MMUL::size_C> acc_C12 =
              LDC(pC2 + 2 * MMUL::size_C * rowA);
          aie::vector<T_out, MMUL::size_C> acc_C13 =
              LDC(pC2 + 3 * MMUL::size_C * rowA);

          aie::vector<T_out, MMUL::size_C> acc_C20 =
              LDC(pC3);
          aie::vector<T_out, MMUL::size_C> acc_C21 =
              LDC(pC3 + MMUL::size_C * rowA);
          aie::vector<T_out, MMUL::size_C> acc_C22 =
              LDC(pC3 + 2 * MMUL::size_C * rowA);
          aie::vector<T_out, MMUL::size_C> acc_C23 =
              LDC(pC3 + 3 * MMUL::size_C * rowA);

          aie::vector<T_out, MMUL::size_C> acc_C30 =
              LDC(pC4);
          aie::vector<T_out, MMUL::size_C> acc_C31 =
              LDC(pC4 + MMUL::size_C * rowA);
          aie::vector<T_out, MMUL::size_C> acc_C32 =
              LDC(pC4 + 2 * MMUL::size_C * rowA);
          aie::vector<T_out, MMUL::size_C> acc_C33 =
              LDC(pC4 + 3 * MMUL::size_C * rowA);

          MMUL C00(acc_C00);
          MMUL C01(acc_C01);
          MMUL C02(acc_C02);
          MMUL C03(acc_C03);

          MMUL C10(acc_C10);
          MMUL C11(acc_C11);
          MMUL C12(acc_C12);
          MMUL C13(acc_C13);

          MMUL C20(acc_C20);
          MMUL C21(acc_C21);
          MMUL C22(acc_C22);
          MMUL C23(acc_C23);

          MMUL C30(acc_C30);
          MMUL C31(acc_C31);
          MMUL C32(acc_C32);
          MMUL C33(acc_C33);

          C00.mac(A0, B0);
          C01.mac(A0, B1);
          C10.mac(A1, B0);
          C11.mac(A1, B1);

          C02.mac(A0, B2);
          C03.mac(A0, B3);
          C12.mac(A1, B2);
          C13.mac(A1, B3);

          C20.mac(A2, B0);
          C21.mac(A2, B1);
          C30.mac(A3, B0);
          C31.mac(A3, B1);

          C22.mac(A2, B2);
          C23.mac(A2, B3);
          C32.mac(A3, B2);
          C33.mac(A3, B3);

          PR(clang loop min_iteration_count(7))
          for (unsigned i = 1; i < colA; ++i)
#ifdef OPT_PERF_ENABLED
            chess_flatten_loop
#endif
            {
              A0 = aie::load_v<MMUL::size_A>(pA1);
              pA1 += rowA * MMUL::size_A;
              A1 = aie::load_v<MMUL::size_A>(pA2);
              pA2 += rowA * MMUL::size_A;
              A2 = aie::load_v<MMUL::size_A>(pA3);
              pA3 += rowA * MMUL::size_A;
              A3 = aie::load_v<MMUL::size_A>(pA4);
              pA4 += rowA * MMUL::size_A;

              if constexpr (transpose_b) {
                const T_in *__restrict pBk0 =
                    pB + (i * colB + j) * MMUL::size_B;
                const T_in *__restrict pBk1 =
                    pB + (i * colB + (j + 1)) * MMUL::size_B;
                const T_in *__restrict pBk2 =
                    pB + (i * colB + (j + 2)) * MMUL::size_B;
                const T_in *__restrict pBk3 =
                    pB + (i * colB + (j + 3)) * MMUL::size_B;
                B0 = aie::transpose(aie::load_v<MMUL::size_B>(pBk0), t, s);
                B1 = aie::transpose(aie::load_v<MMUL::size_B>(pBk1), t, s);
                B2 = aie::transpose(aie::load_v<MMUL::size_B>(pBk2), t, s);
                B3 = aie::transpose(aie::load_v<MMUL::size_B>(pBk3), t, s);
              } else {
                B0 = aie::load_v<MMUL::size_B>(pB1);
                B1 = aie::load_v<MMUL::size_B>(pB2);
                B2 = aie::load_v<MMUL::size_B>(pB3);
                B3 = aie::load_v<MMUL::size_B>(pB4);
              }
              pB1 += MMUL::size_B;
              pB2 += MMUL::size_B;
              pB3 += MMUL::size_B;
              pB4 += MMUL::size_B;

              C00.mac(A0, B0);
              C01.mac(A0, B1);
              C10.mac(A1, B0);
              C11.mac(A1, B1);

              C02.mac(A0, B2);
              C03.mac(A0, B3);
              C12.mac(A1, B2);
              C13.mac(A1, B3);

              C20.mac(A2, B0);
              C21.mac(A2, B1);
              C30.mac(A3, B0);
              C31.mac(A3, B1);

              C22.mac(A2, B2);
              C23.mac(A2, B3);
              C32.mac(A3, B2);
              C33.mac(A3, B3);
            }

          aie::store_v(pC1, C00.template to_vector<T_out>());
          pC1 += MMUL::size_C * rowA;
          aie::store_v(pC1, C01.template to_vector<T_out>());
          pC1 += MMUL::size_C * rowA;
          aie::store_v(pC1, C02.template to_vector<T_out>());
          pC1 += MMUL::size_C * rowA;
          aie::store_v(pC1, C03.template to_vector<T_out>());
          pC1 += MMUL::size_C * rowA;

          aie::store_v(pC2, C10.template to_vector<T_out>());
          pC2 += MMUL::size_C * rowA;
          aie::store_v(pC2, C11.template to_vector<T_out>());
          pC2 += MMUL::size_C * rowA;
          aie::store_v(pC2, C12.template to_vector<T_out>());
          pC2 += MMUL::size_C * rowA;
          aie::store_v(pC2, C13.template to_vector<T_out>());
          pC2 += MMUL::size_C * rowA;

          aie::store_v(pC3, C20.template to_vector<T_out>());
          pC3 += MMUL::size_C * rowA;
          aie::store_v(pC3, C21.template to_vector<T_out>());
          pC3 += MMUL::size_C * rowA;
          aie::store_v(pC3, C22.template to_vector<T_out>());
          pC3 += MMUL::size_C * rowA;
          aie::store_v(pC3, C23.template to_vector<T_out>());
          pC3 += MMUL::size_C * rowA;

          aie::store_v(pC4, C30.template to_vector<T_out>());
          pC4 += MMUL::size_C * rowA;
          aie::store_v(pC4, C31.template to_vector<T_out>());
          pC4 += MMUL::size_C * rowA;
          aie::store_v(pC4, C32.template to_vector<T_out>());
          pC4 += MMUL::size_C * rowA;
          aie::store_v(pC4, C33.template to_vector<T_out>());
          pC4 += MMUL::size_C * rowA;
        }
    }

}
static inline __attribute__((always_inline)) aie::vector<bfloat16, 16>
exp_diff16(aie::vector<bfloat16, 16> v, aie::vector<bfloat16, 16> u) {
  using Acc = aie::accum<accfloat, 16>;
  const auto one = aie::broadcast<bfloat16, 16>(1.0f);
  const float c = 1.44269504089f * (float)inv_sqrt_dk_val;
  const auto neg_scale = aie::concat(aie::broadcast<bfloat16, 16>((bfloat16)-c),
                                     aie::broadcast<bfloat16, 16>((bfloat16)c));
  Acc magic;
  magic.from_vector(aie::broadcast<float, 16>(12582912.0f));
  const auto x = aie::concat(v, u);
  Acc y(mul_elem_16_2(x, neg_scale));
  const aie::vector<float, 16> ym =
      aie::add(magic, y.to_vector<float>()).to_vector<float>();
  const aie::vector<int32_t, 16> k =
      aie::sub(ym.cast_to<int32_t>(), aie::broadcast<int32_t, 16>(0x4b400000));
  Acc f(mac_elem_16_2(x, neg_scale, aie::sub(magic, ym)));
  const auto fv = aie::concat(f.to_vector<bfloat16>(), one);
#if E3C_K & 64
  // quadratic 2^-f on [-0.5, 0.5] (max rel error 2.4e-3, about one bf16 half ulp): t = f c2 + c1; r = f t + 1
  Acc t(mul_elem_16_2(fv, aie::concat(aie::broadcast<bfloat16, 16>(E3C_C2), aie::broadcast<bfloat16, 16>(E3C_C1))));
#else
  Acc t(mul_elem_16_2(
      fv, aie::concat(aie::broadcast<bfloat16, 16>(-0.0555041087f),
                      aie::broadcast<bfloat16, 16>(0.2402265069f))));
  t = mul_elem_16_2(fv,
                    aie::concat(t.to_vector<bfloat16>(),
                                aie::broadcast<bfloat16, 16>(-0.6931471805f)));
#endif
  t = mul_elem_16_2(fv, aie::concat(t.to_vector<bfloat16>(), one));
  Acc r;
  r.from_vector(
      aie::maxdiff(t.to_vector<float>().cast_to<int32_t>(), aie::upshift(k, 23))
          .cast_to<float>());
  return r.to_vector<bfloat16>();
}

#ifndef E3_SKIP
#define E3_SKIP 0
#endif
#ifndef E3_LAZY
#define E3_LAZY 64.0f
#endif
#ifndef E3_DBG
#define E3_DBG 0
#endif
constexpr int LQ = 32, LK = 64, DV = 64, RB = LQ / 4, NB = LK / 4, KB = 8;     // row blocks 8, key blocks 16, k blocks 8
constexpr int ST_M = 0, ST_L = 32, ST_AL = 64, ST_M4 = 128, ST_AL4 = 256, ST_RS = 384, ST_FLAG = 96;
using vf = aie::vector<float, 16>;
using vb = aie::vector<bfloat16, 16>;
using vb32 = aie::vector<bfloat16, 32>;
constexpr float NEG = -1.0e30f;

#if E3C_K & 128
// E3d grouped-B mmul: B tile layout [nbg 4][kb 8][nbl 4][32] (the 4 B vectors of a k step are contiguous), so the k loop keeps two base pointers
// (A: 4 vectors at +0 / 64 / 128 / 192 B, step 512 B; B: 4 vectors at +0 / 64 / 128 / 192 B, step 256 B) instead of eight. Same mac order and C layout as matmul_vectorized_4x4.
template <bool zinit, bool trb = false>   // c2 TR5: trb = each B vector arrives as a row-major [key 4][d 8] block and is transposed in the register
static inline void mmg(const bfloat16 *__restrict pA, const bfloat16 *__restrict pB, float *__restrict pC) {
  using MMUL = aie::mmul<4, 8, 4, bfloat16, bfloat16, accauto>;
  using VA = aie::vector<bfloat16, 32>;
#define LDG(p) (zinit ? aie::zeros<float, 16>() : aie::load_v<16>(p))
  for (unsigned z = 0; z < RB; z += 4)
    for (unsigned jg = 0; jg < NB / 4; jg++) {
      const bfloat16 *__restrict a = pA + z * 32;
      const bfloat16 *__restrict b = pB + jg * (KB * 128);
      float *__restrict c = pC + (jg * 4 * RB + z) * 16;
      MMUL C00(LDG(c)), C01(LDG(c + RB * 16)), C02(LDG(c + 2 * RB * 16)), C03(LDG(c + 3 * RB * 16));
      MMUL C10(LDG(c + 16)), C11(LDG(c + RB * 16 + 16)), C12(LDG(c + 2 * RB * 16 + 16)), C13(LDG(c + 3 * RB * 16 + 16));
      MMUL C20(LDG(c + 32)), C21(LDG(c + RB * 16 + 32)), C22(LDG(c + 2 * RB * 16 + 32)), C23(LDG(c + 3 * RB * 16 + 32));
      MMUL C30(LDG(c + 48)), C31(LDG(c + RB * 16 + 48)), C32(LDG(c + 2 * RB * 16 + 48)), C33(LDG(c + 3 * RB * 16 + 48));
      PR(clang loop min_iteration_count(8))
      for (unsigned i = 0; i < KB; ++i) {
        VA A0 = aie::load_v<32>(a), A1 = aie::load_v<32>(a + 32), A2 = aie::load_v<32>(a + 64), A3 = aie::load_v<32>(a + 96);
#define LDB(p) (trb ? aie::transpose(aie::load_v<32>(p), 4, 8) : aie::load_v<32>(p))
        VA B0 = LDB(b), B1 = LDB(b + 32), B2 = LDB(b + 64), B3 = LDB(b + 96);
        a += RB * 32; b += 128;
        C00.mac(A0, B0); C01.mac(A0, B1); C10.mac(A1, B0); C11.mac(A1, B1);
        C02.mac(A0, B2); C03.mac(A0, B3); C12.mac(A1, B2); C13.mac(A1, B3);
        C20.mac(A2, B0); C21.mac(A2, B1); C30.mac(A3, B0); C31.mac(A3, B1);
        C22.mac(A2, B2); C23.mac(A2, B3); C32.mac(A3, B2); C33.mac(A3, B3);
      }
      aie::store_v(c, C00.template to_vector<float>()); aie::store_v(c + RB * 16, C01.template to_vector<float>());
      aie::store_v(c + 2 * RB * 16, C02.template to_vector<float>()); aie::store_v(c + 3 * RB * 16, C03.template to_vector<float>());
      aie::store_v(c + 16, C10.template to_vector<float>()); aie::store_v(c + RB * 16 + 16, C11.template to_vector<float>());
      aie::store_v(c + 2 * RB * 16 + 16, C12.template to_vector<float>()); aie::store_v(c + 3 * RB * 16 + 16, C13.template to_vector<float>());
      aie::store_v(c + 32, C20.template to_vector<float>()); aie::store_v(c + RB * 16 + 32, C21.template to_vector<float>());
      aie::store_v(c + 2 * RB * 16 + 32, C22.template to_vector<float>()); aie::store_v(c + 3 * RB * 16 + 32, C23.template to_vector<float>());
      aie::store_v(c + 48, C30.template to_vector<float>()); aie::store_v(c + RB * 16 + 48, C31.template to_vector<float>());
      aie::store_v(c + 2 * RB * 16 + 48, C32.template to_vector<float>()); aie::store_v(c + 3 * RB * 16 + 48, C33.template to_vector<float>());
    }
}
static void __attribute__((noinline)) mm(const bfloat16 *__restrict a, const bfloat16 *__restrict b, float *__restrict c) { mmg<false>(a, b, c); }
static void __attribute__((noinline)) mm0(const bfloat16 *__restrict a, const bfloat16 *__restrict b, float *__restrict c) {
#if defined(E3F_TR) && E3F_TR == 5
  mmg<true, true>(a, b, c);
#else
  mmg<true>(a, b, c);
#endif
}
#else
static void __attribute__((noinline)) mm(const bfloat16 *__restrict a, const bfloat16 *__restrict b, float *__restrict c) {
  matmul_vectorized_4x4<bfloat16, float, RB, KB, NB, 4, 8, 4, false, false>(a, b, c);
}
static void __attribute__((noinline)) mm0(const bfloat16 *__restrict a, const bfloat16 *__restrict b, float *__restrict c) {
  matmul_vectorized_4x4<bfloat16, float, RB, KB, NB, 4, 8, 4, false, true>(a, b, c);
}
#endif

static inline vb to_bf(vf v) { aie::accum<accfloat, 16> a; a.from_vector(v); return a.to_vector<bfloat16>(); }
static inline vf to_f(vb v) { aie::accum<accfloat, 16> a; a.from_vector(v); return a.to_vector<float>(); }
// exp(scale * v) for v <= 0 as bf16 (exp_diff16(v, 0) = exp(scale (v - 0))); v clamped (a masked / initial -1e30 gives 2^-90, not an int overflow in exp_diff16)
static inline vb ex(vf v) {
  vb zb = aie::zeros<bfloat16, 16>();
#if E3C_K & 32
  // clamp at -500 with one native unsigned min: negative floats are the large unsigned patterns, larger magnitude = larger pattern; positives stay below
  v = aie::min(v.cast_to<uint32_t>(), aie::broadcast<uint32_t, 16>(0xC3FA0000u)).cast_to<float>();
  return exp_diff16(to_bf(v), zb);
#else
  return exp_diff16(to_bf(aie::max(v, aie::broadcast<float, 16>(-500.0f))), zb);
#endif
}

// x[16 g .. 16 g + 15] (one value per row) -> y[64 (rb) ..]: lanes 4i .. 4i+3 of vector rb = value of row 4 rb + i
static inline void expand_rows4(const float *__restrict x, float *__restrict y) {
  for (int g = 0; g < 2; g++) {
    vf v = aie::load_v<16>(x + 16 * g);
    auto [a, b] = aie::interleave_zip(v, v, 1);
    auto [a0, a1] = aie::interleave_zip(a, a, 2);
    auto [b0, b1] = aie::interleave_zip(b, b, 2);
    aie::store_v(y + 64 * g, a0); aie::store_v(y + 64 * g + 16, a1); aie::store_v(y + 64 * g + 32, b0); aie::store_v(y + 64 * g + 48, b1);
  }
}

using vi = aie::vector<int32_t, 16>;
// max over the 16 key blocks (nb) of the fp32 scores of row block rb, in the int32 domain (native max / min): positive floats order like ints, negative floats reversed:
// a lane with a positive element: int max = float max; an all-negative lane: int min = float max. The row max only needs to be near the true max (lazy reference).
static inline vf fmax_nb(const float *S, int rb) {
  const int32_t *p = (const int32_t *)S + rb * 16;
  vi h0 = aie::load_v<16>(p), l0 = h0, h1 = aie::load_v<16>(p + RB * 16), l1 = h1;
  LOOPU(7)
  for (int nb = 2; nb < NB; nb += 2) {
    vi a = aie::load_v<16>(p + nb * RB * 16), b = aie::load_v<16>(p + (nb + 1) * RB * 16);
    h0 = aie::max(h0, a); l0 = aie::min(l0, a); h1 = aie::max(h1, b); l1 = aie::min(l1, b);
  }
  vi h = aie::max(h0, h1), l = aie::min(l0, l1);
  return aie::select(h, l, aie::lt(h, aie::zeros<int32_t, 16>())).cast_to<float>();
}

static inline vf fold_max(vf x, vf y, unsigned step) { auto [lo, hi] = aie::interleave_unzip(x, y, step); return aie::max(lo, hi); }
static inline vf fold_add(vf x, vf y, unsigned step) {
  auto [lo, hi] = aie::interleave_unzip(x, y, step);
  return aie::add(aie::accum<accfloat, 16>(lo), hi).to_vector<float>();
}

#if E3C_K & 256
#ifndef E3_NV
#define E3_NV 1500
#endif
constexpr int E3F_NKB = 24;
static int e3f_j = 0;                               // 64-key block index inside one fa_init round
#endif
extern "C" {
void fa_init(float *__restrict oacc, float *__restrict st) {
#if E3C_K & 256
  e3f_j = 0;
#endif
  vf z = aie::zeros<float, 16>();
  for (int i = 0; i < LQ * DV / 16; i++) aie::store_v(oacc + 16 * i, z);
  vf n = aie::broadcast<float, 16>(NEG);
  aie::store_v(st + ST_M, n); aie::store_v(st + ST_M + 16, n);
  aie::store_v(st + ST_L, z); aie::store_v(st + ST_L + 16, z);
}

#if E3C_SPLIT
void fa_qk(const bfloat16 *__restrict q, const uint8_t *__restrict w, float *__restrict S) {
#else
void fa_k(const bfloat16 *__restrict q, const uint8_t *__restrict w, float *__restrict S, bfloat16 *__restrict P, float *__restrict st) {
#endif
#if E3C_K & 256
  // E3f (C1): no host pack. K arrives by DMA as [nbg 4][kb 8][nbl 4][key 4][d 8] (16-byte runs of row-major K); each 4x8 block is
  // transposed in place to the E3d grouped-B layout [nbg][kb][nbl][d 8][key 4]. The valid-key count comes from the block counter (no header).
  const int valid = (e3f_j == E3F_NKB - 1) ? (E3_NV - (E3F_NKB - 1) * LK) : LK;
  e3f_j++;
  bfloat16 *ktw = (bfloat16 *)(w + 64);
#if defined(E3F_NOTR) || (defined(E3F_TR) && E3F_TR == 5)
#elif defined(E3F_TR) && E3F_TR == 2
  // c2 (C1b): same in-place transpose; iteration i reads and writes only block i, so loads of later blocks may pass stores of earlier ones:
  // separate __restrict views let the compiler pipeline the loop (the E3f loop ran load -> 6 nops -> shuffle -> store, ~13 cycles per block).
  {
    const bfloat16 *__restrict src = ktw;
    bfloat16 *__restrict dst = ktw;
    LOOPU(4)
    for (int i = 0; i < LK * 64 / 32; i++) aie::store_v(dst + 32 * i, aie::transpose(aie::load_v<32>(src + 32 * i), 4, 8));
  }
#elif defined(E3F_TR) && E3F_TR == 3
  {
    const bfloat16 *__restrict src = ktw;
    bfloat16 *__restrict dst = ktw;
    for (int i = 0; i < LK * 64 / 32; i += 8) {
      vb32 v0 = aie::load_v<32>(src + 32 * i), v1 = aie::load_v<32>(src + 32 * i + 32), v2 = aie::load_v<32>(src + 32 * i + 64), v3 = aie::load_v<32>(src + 32 * i + 96);
      vb32 v4 = aie::load_v<32>(src + 32 * i + 128), v5 = aie::load_v<32>(src + 32 * i + 160), v6 = aie::load_v<32>(src + 32 * i + 192), v7 = aie::load_v<32>(src + 32 * i + 224);
      aie::store_v(dst + 32 * i, aie::transpose(v0, 4, 8)); aie::store_v(dst + 32 * i + 32, aie::transpose(v1, 4, 8));
      aie::store_v(dst + 32 * i + 64, aie::transpose(v2, 4, 8)); aie::store_v(dst + 32 * i + 96, aie::transpose(v3, 4, 8));
      aie::store_v(dst + 32 * i + 128, aie::transpose(v4, 4, 8)); aie::store_v(dst + 32 * i + 160, aie::transpose(v5, 4, 8));
      aie::store_v(dst + 32 * i + 192, aie::transpose(v6, 4, 8)); aie::store_v(dst + 32 * i + 224, aie::transpose(v7, 4, 8));
    }
  }
#elif defined(E3F_TR) && E3F_TR == 4
  // batches of 4 blocks, software-pipelined by hand: load batch k+1, then shuffle + store batch k (blocks are disjoint, so the order is free)
  {
    const bfloat16 *__restrict src = ktw;
    bfloat16 *__restrict dst = ktw;
    vb32 a0 = aie::load_v<32>(src), a1 = aie::load_v<32>(src + 32), a2 = aie::load_v<32>(src + 64), a3 = aie::load_v<32>(src + 96);
    for (int i = 4; i < LK * 64 / 32; i += 4) {
      vb32 b0 = aie::load_v<32>(src + 32 * i), b1 = aie::load_v<32>(src + 32 * i + 32), b2 = aie::load_v<32>(src + 32 * i + 64), b3 = aie::load_v<32>(src + 32 * i + 96);
      aie::store_v(dst + 32 * i - 128, aie::transpose(a0, 4, 8)); aie::store_v(dst + 32 * i - 96, aie::transpose(a1, 4, 8));
      aie::store_v(dst + 32 * i - 64, aie::transpose(a2, 4, 8)); aie::store_v(dst + 32 * i - 32, aie::transpose(a3, 4, 8));
      a0 = b0; a1 = b1; a2 = b2; a3 = b3;
    }
    aie::store_v(dst + LK * 64 - 128, aie::transpose(a0, 4, 8)); aie::store_v(dst + LK * 64 - 96, aie::transpose(a1, 4, 8));
    aie::store_v(dst + LK * 64 - 64, aie::transpose(a2, 4, 8)); aie::store_v(dst + LK * 64 - 32, aie::transpose(a3, 4, 8));
  }
#else
  for (int i = 0; i < LK * 64 / 32; i++) aie::store_v(ktw + 32 * i, aie::transpose(aie::load_v<32>(ktw + 32 * i), 4, 8));
#endif
  const bfloat16 *kt = ktw;
#else
  const int32_t *hdr = (const int32_t *)w;
  const int valid = hdr[0];
  const bfloat16 *kt = (const bfloat16 *)(w + 64);
#endif
  vf z = aie::zeros<float, 16>();
#if !(E3C_K & 1)
  for (int i = 0; i < LQ * LK / 16; i++) aie::store_v(S + 16 * i, z);
#endif
#if !(E3_SKIP & 1)
#if E3C_K & 1
  mm0(q, kt, S);
#else
  mm(q, kt, S);
#endif
#else
  for (int i = 0; i < LQ * LK / 16; i++) aie::store_v(S + 16 * i, z);
#endif
  if (valid < LK) {                                  // mask padded keys: whole 4x4 blocks
    vf n = aie::broadcast<float, 16>(NEG);
    for (int nb = valid / 4; nb < NB; nb++)
      for (int rb = 0; rb < RB; rb++) aie::store_v(S + (nb * RB + rb) * 16, n);
  }
#if E3C_SPLIT
}                                                    // end fa_qk: the K tile (w) is free after this call (the core releases it before fa_sm)
void fa_sm(const float *__restrict Sc, bfloat16 *__restrict P, float *__restrict st) {
  float *__restrict S = (float *)Sc;
#endif
  aie::saturation_mode saved = aie::swap_saturation(aie::saturation_mode::saturate);
  // row maxima of the block, 16 rows per group. The reference max m only moves when a row max exceeds it by LAZY (raw score units):
  // P stays <= exp(scale LAZY) and the accumulator is rescaled rarely (lazy rescaling).
  vf mnew[2], mold[2]; float chgs = 0.0f;
  const vf lazy = aie::broadcast<float, 16>(E3_LAZY);
#if E3C_K & 16
  vf m8[8];
  for (int rb = 0; rb < RB; rb++) m8[rb] = fmax_nb(S, rb);
#elif E3C_K & 4
  vf m8[8];
  for (int rb = 0; rb < RB; rb++) m8[rb] = aie::load_v<16>(S + rb * 16);
#if !(E3_SKIP & 16)
  LOOPU(E3C_MU)
  for (int nb = 1; nb < NB; nb++)
    for (int rb = 0; rb < RB; rb++) m8[rb] = aie::max(m8[rb], aie::load_v<16>(S + (nb * RB + rb) * 16));
#endif
#endif
  for (int g = 0; g < 2; g++) {
    vf m[4];
#if E3C_K & (4 | 16)
    for (int k = 0; k < 4; k++) m[k] = m8[4 * g + k];
#else
    for (int k = 0; k < 4; k++) {
      const float *p = S + (4 * g + k) * 16;
      vf acc = aie::load_v<16>(p);
#if !(E3_SKIP & 16)
      for (int nb = 1; nb < NB; nb++) acc = aie::max(acc, aie::load_v<16>(p + nb * RB * 16));
#endif
      m[k] = acc;
    }
#endif
    auto [a0, a1] = aie::interleave_unzip(m[0], m[1], 2);
    auto [b0, b1] = aie::interleave_unzip(m[2], m[3], 2);
    auto [c0, c1] = aie::interleave_unzip(aie::max(a0, a1), aie::max(b0, b1), 1);
    vf rm = aie::max(c0, c1);
    mold[g] = aie::load_v<16>(st + ST_M + 16 * g);
    auto mk = aie::gt(rm, aie::add(aie::accum<accfloat, 16>(mold[g]), lazy).to_vector<float>());
    mnew[g] = aie::select(mold[g], rm, mk);
    aie::store_v(st + ST_M + 16 * g, mnew[g]);
    chgs += aie::reduce_add(aie::sub(mnew[g], mold[g]));
  }
  const bool chg = chgs > 0.0f;
  st[ST_FLAG] = chg ? 1.0f : 0.0f;
  if (chg) {                                         // alpha = exp(scale (mold - mnew)), row-expanded m and alpha
    for (int g = 0; g < 2; g++) aie::store_v(st + ST_AL + 16 * g, to_f(ex(aie::sub(mold[g], mnew[g]))));
    expand_rows4(st + ST_M, st + ST_M4);
    expand_rows4(st + ST_AL, st + ST_AL4);
  }
  // P = exp(scale (S - m)) as bf16 in A layout, row sums of the bf16 values in fp32
  vf zs = aie::zeros<float, 16>();
  for (int i = 0; i < RB; i++) aie::store_v(st + ST_RS + 16 * i, zs);
#if !(E3_SKIP & 2)
#if E3C_K & 2
  PR(clang loop min_iteration_count(8))
  for (int rb = 0; rb < RB; rb++) {
    vf m4 = aie::load_v<16>(st + ST_M4 + 16 * rb);
    aie::accum<accfloat, 16> rs(aie::zeros<float, 16>());
    LOOPU(E3C_EU)
    for (int kb = 0; kb < KB; kb++) {
      vf slo = aie::load_v<16>(S + ((2 * kb) * RB + rb) * 16), shi = aie::load_v<16>(S + ((2 * kb + 1) * RB + rb) * 16);
      vb elo = ex(aie::sub(slo, m4)), ehi = ex(aie::sub(shi, m4));
      rs = aie::add(rs, elo); rs = aie::add(rs, ehi);
      auto [zlo, zhi] = aie::interleave_zip(elo, ehi, 4);
      aie::store_v(P + (kb * RB + rb) * 32, zlo); aie::store_v(P + (kb * RB + rb) * 32 + 16, zhi);
    }
    aie::store_v(st + ST_RS + 16 * rb, rs.to_vector<float>());
  }
#else
  for (int kb = 0; kb < KB; kb++)
    for (int rb = 0; rb < RB; rb++) {
      vf m4 = aie::load_v<16>(st + ST_M4 + 16 * rb);
      vf slo = aie::load_v<16>(S + ((2 * kb) * RB + rb) * 16), shi = aie::load_v<16>(S + ((2 * kb + 1) * RB + rb) * 16);
      vb elo = ex(aie::sub(slo, m4)), ehi = ex(aie::sub(shi, m4));
      aie::accum<accfloat, 16> rs(aie::load_v<16>(st + ST_RS + 16 * rb));
      rs = aie::add(rs, elo); rs = aie::add(rs, ehi);
      aie::store_v(st + ST_RS + 16 * rb, rs.to_vector<float>());
      auto [zlo, zhi] = aie::interleave_zip(elo, ehi, 4);
      aie::store_v(P + (kb * RB + rb) * 32, zlo); aie::store_v(P + (kb * RB + rb) * 32 + 16, zhi);
    }
#endif
#endif
  for (int g = 0; g < 2; g++) {
    vf t[4];
    for (int k = 0; k < 4; k++) t[k] = aie::load_v<16>(st + ST_RS + 16 * (4 * g + k));
    vf rsum = fold_add(fold_add(t[0], t[1], 2), fold_add(t[2], t[3], 2), 1);
    vf lold = aie::load_v<16>(st + ST_L + 16 * g);
    if (chg) { aie::accum<accfloat, 16> l = aie::mul(lold, aie::load_v<16>(st + ST_AL + 16 * g)); aie::store_v(st + ST_L + 16 * g, aie::add(l, rsum).to_vector<float>()); }
    else aie::store_v(st + ST_L + 16 * g, aie::add(aie::accum<accfloat, 16>(lold), rsum).to_vector<float>());
  }
  aie::set_saturation(saved);
}

void fa_v(const uint8_t *__restrict w, const bfloat16 *__restrict P, float *__restrict oacc, float *__restrict st) {
  const bfloat16 *vt = (const bfloat16 *)(w + 64);
#if !(E3_SKIP & 4)
  if (st[ST_FLAG] != 0.0f)
    for (int rb = 0; rb < RB; rb++) {
      vf a4 = aie::load_v<16>(st + ST_AL4 + 16 * rb);
      for (int nb = 0; nb < NB; nb++) {
        float *p = oacc + (nb * RB + rb) * 16;
        aie::store_v(p, aie::mul(aie::load_v<16>(p), a4).to_vector<float>());
      }
    }
#endif
#if !(E3_SKIP & 8)
  mm(P, vt, oacc);
#endif
}

void fa_fin(bfloat16 *__restrict out, const float *__restrict oacc, float *__restrict st, const float *__restrict S, const bfloat16 *__restrict P) {
#if E3_DBG == 2
  for (int i = 0; i < LQ * LK / 16; i++) aie::store_v(out + 16 * i, to_bf(aie::load_v<16>(S + 16 * i)));
  return;
#elif E3_DBG == 3
  for (int i = 0; i < LQ * LK / 16; i++) aie::store_v(out + 16 * i, aie::load_v<16>(P + 16 * i));
  return;
#endif
  vf l0 = aie::load_v<16>(st + ST_L), l1 = aie::load_v<16>(st + ST_L + 16);
  aie::store_v(st + ST_AL, aie::inv(l0)); aie::store_v(st + ST_AL + 16, aie::inv(l1));
  expand_rows4(st + ST_AL, st + ST_AL4);
  for (int rb = 0; rb < RB; rb++) {
    vf r4 = aie::load_v<16>(st + ST_AL4 + 16 * rb);
    for (int nb = 0; nb < NB; nb++) {
      vf o = aie::load_v<16>(oacc + (nb * RB + rb) * 16);
      #if E3_DBG == 1
      aie::store_v(out + (nb * RB + rb) * 16, to_bf(o)); (void)r4;
#else
      aie::store_v(out + (nb * RB + rb) * 16, aie::mul(o, r4).to_vector<bfloat16>());
#endif
    }
  }
}
}

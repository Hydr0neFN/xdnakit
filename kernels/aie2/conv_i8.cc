//===- conv_i8.cc ----------------------------------------------*- C++ -*-===//
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// int8 x int8 -> int32 accumulate (K1) and bias / requant epilogue (K2).
// The register blocking (4 rows x 2 columns of 4x8x8 products, 8 accumulators)
// follows matmul_vectorized_4x2_mmul of mlir-aie's aie_kernels/aie2/mm.cc,
// Copyright (C) 2025 Advanced Micro Devices, Inc., same licence. Data layouts,
// int32 accumulation, bias and requant are new. See conv_i8.h for the layouts.
//
//===----------------------------------------------------------------------===//
#include "conv_i8.h"
#include <aie_api/aie.hpp>

#define STR_(x) #x
#define MIN_ITER(x) _Pragma(STR_(clang loop min_iteration_count(x)))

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

// ---------------------------------------------------------------- max pooling
// One step = two taps of the window: A in L1 is [K/8][M][8], so channels 0..N-1 (tap 1) are the first M*N bytes and
// channels N..2N-1 (tap 2) the next M*N bytes, both in the output layout [N/8][M][8]. The running max lives in S as
// int8 (first M*N bytes). Overlapping taps are fine (max is idempotent): a 3-wide row is the pairs (0,1) and (1,2).
static_assert(DIM_K == 2 * DIM_N, "max pooling takes two taps of N channels per A tile");
static void kmax(const int8_t *__restrict A, int8_t *__restrict S8, bool first) {
  const v64int8 *__restrict pa = (const v64int8 *)A;
  const v64int8 *__restrict pb = (const v64int8 *)(A + DIM_M * DIM_N);
  v64int8 *__restrict ps = (v64int8 *)S8;
  if (first) {
    MIN_ITER(16)
    for (unsigned i = 0; i < DIM_M * DIM_N / 64; i++) ps[i] = max(pa[i], pb[i]);
  } else {
    MIN_ITER(16)
    for (unsigned i = 0; i < DIM_M * DIM_N / 64; i++) ps[i] = max(ps[i], max(pa[i], pb[i]));
  }
}

static void kmax_out(const int8_t *__restrict S8, bool relu, int8_t *__restrict O) {
  const v64int8 vmin = broadcast_to_v64int8(relu ? 0 : -128);
  const v64int8 *__restrict ps = (const v64int8 *)S8;
  v64int8 *__restrict po = (v64int8 *)O;
  MIN_ITER(16)
  for (unsigned i = 0; i < DIM_M * DIM_N / 64; i++) po[i] = max(ps[i], vmin);
}

#include "conv_bf16.h"

// ---------------------------------------------------------------- exports
static inline const ConvParams *params(const int8_t *W) {
  return (const ConvParams *)(W + DIM_K * DIM_N);
}

extern "C" {

int32_t conv_flags(const int8_t *W) { return *(const volatile int32_t *)&params(W)->flags; }

void conv_k1(const int8_t *__restrict A, const int8_t *__restrict W, int32_t *__restrict S) {
  const ConvParams *P = params(W);
  if (P->flags & F_BF16) {
    if (P->flags & F_CAST)
      k1_cast(A, P->res_block, (float *)S);
    else if (P->flags & F_MAXP)
      k1_maxp_bf16((const bfloat16 *)A, (float *)S, P->flags & F_FIRST);
    else if (P->flags & F_FIRST)
      k1_bf16<true>((const bfloat16 *)A, (const bfloat16 *)W, (const float *)P->bias, (float *)S);
    else if (P->flags & F_MAC)
      k1_bf16<false>((const bfloat16 *)A, (const bfloat16 *)W, (const float *)P->bias, (float *)S);
    return;
  }
  if (P->flags & F_MAXP)
    kmax(A, (int8_t *)S, P->flags & F_FIRST);
  else if (P->flags & F_FIRST)
    k1<true>(A, W, P->bias, S, P->kb);
  else if (P->flags & F_MAC)
    k1<false>(A, W, P->bias, S, P->kb);
}

void conv_k2(const int8_t *__restrict A, const int8_t *__restrict W,
             const int32_t *__restrict S, int8_t *__restrict O) {
  const ConvParams *P = params(W);
  if (P->flags & F_BF16) {
    ::aie::set_rounding(aie::rounding_mode::conv_even);
    (P->flags & F_RES) ? k2_bf16<true>((const float *)S, (const bfloat16 *)A, P->flags & F_RELU, 0, (bfloat16 *)O)
                       : k2_bf16<false>((const float *)S, (const bfloat16 *)A, P->flags & F_RELU, 0, (bfloat16 *)O);
    return;
  }
  if (P->flags & F_MAXP) {
    kmax_out((const int8_t *)S, P->flags & F_RELU, O);
    return;
  }
  const int8_t *R = A + P->res_block * DIM_M * 8;
  bool res = P->flags & F_RES;
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  ::aie::set_saturation(aie::saturation_mode::saturate);
  if (P->rq == RQ_SHIFT8)
    k2<RQ_SHIFT8, false>(S, P, R, O);
  else if (P->rq == RQ_FAST16)
    res ? k2<RQ_FAST16, true>(S, P, R, O) : k2<RQ_FAST16, false>(S, P, R, O);
  else if (P->rq == RQ_MUL16)
    res ? k2<RQ_MUL16, true>(S, P, R, O) : k2<RQ_MUL16, false>(S, P, R, O);
  else
    res ? k2<RQ_MUL32, true>(S, P, R, O) : k2<RQ_MUL32, false>(S, P, R, O);
}

// Second output tile of a bf16 step (pixels 32..63); the core program calls it after conv_k2 when F_BF16 is set.
void conv_k2h(const int8_t *__restrict A, const int8_t *__restrict W,
              const int32_t *__restrict S, int8_t *__restrict O) {
  const ConvParams *P = params(W);
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  (P->flags & F_RES) ? k2_bf16<true>((const float *)S, (const bfloat16 *)A, P->flags & F_RELU, 1, (bfloat16 *)O)
                     : k2_bf16<false>((const float *)S, (const bfloat16 *)A, P->flags & F_RELU, 1, (bfloat16 *)O);
}
}

//===- rowop_tfm.cc --------------------------------------------*- C++ -*-===//
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Transformer row-operation core program: LayerNorm (fp32 statistics) and softmax (scale, padding mask, fp32 sums).
// Same four exports as the conv core (conv_flags / conv_k1 /
// conv_k2 / conv_k2h), so the one-core MLIR design of design/core.py runs it unchanged.
// Derived from mlir-aie (Apache-2.0 WITH LLVM-exception, (C) 2022-2026 AMD): aie_kernels/aie2/layer_norm_aie2.h and
// common/bf16_limbs.h (ln_vendor.h, vendor/), softmax_aie2.h (pass structure) and aie_runtime_lib/AIE2/lut_based_ops.{h,cpp}
// (exp tables, getExpBf16; this version computes exp with integer arithmetic, no tables).
//
// A step with F_ROW: A is the 8 KB tile read linearly as bf16 (the host permutes for the core DMA), ConvParams:
//   rq = RO_*, kb = repetitions (timing), pad0[0] = row length d (multiple of 16), pad0[1] = valid length n (softmax mask),
//   pad0[2] = rows, pad0[3] = softmax scale as two bf16 limbs (hi | lo << 16).
// LN affine: gamma[d], beta[d] bf16 at the start of the W tile. Result: bf16 in S; k2 / k2h copy S[0, 4 KB) / [4 KB, 8 KB).
//
//===----------------------------------------------------------------------===//
#include "conv_tfm.h"
#include <aie_api/aie.hpp>
#include <limits>
#include <stdint.h>

#include "ln_vendor.h"

alignas(32) static const int16_t IOTA16[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
using V16 = aie::vector<bfloat16, 16>;

static inline aie::mask<16> lanes_lt(int rem) {
  return aie::lt(aie::load_v<16>(IOTA16), aie::broadcast<int16_t, 16>((int16_t)rem));
}

// exp2(t) for t <= 0 in 16 lanes, no table and no fixed-point conversion (those switch crSat/crRnd and stop the
// software pipelining): z = t + 1.5 2^23 (round to nearest integer k in the low mantissa bits), r = t - k in [-1/2, 1/2],
// 2^r by a degree 3 polynomial (bf16 operands, fp32 accumulators), k added to the exponent field by integer arithmetic
// ((zbits << 23) = k << 23 mod 2^32). t is clamped at -126 (value 2^-126, negligible).
static inline aie::accum<accfloat, 16> cacc(float c) {
  aie::accum<accfloat, 16> a;
  a.from_vector(aie::broadcast<float, 16>(c));
  return a;
}
static inline V16 exp2_16(const v32bfloat16 s2, v16accfloat negc, V16 x) {
  aie::accum<accfloat, 16> ta = mac_elem_16_2(bf16_pair(x, x), s2, negc);           // t = log2e (scale x - scale max), fp32
  const aie::vector<float, 16> magic = aie::broadcast<float, 16>(12582912.0f);
  aie::vector<float, 16> tv = aie::max(ta.to_vector<float>(), aie::broadcast<float, 16>(-126.0f));
  aie::vector<float, 16> z = aie::add(tv, magic);
  aie::accum<accfloat, 16> ra;
  ra.from_vector(aie::sub(tv, aie::sub(z, magic)));
  const V16 rb = to_v16bfloat16(ra);
  const V16 c3 = aie::broadcast<bfloat16, 16>((bfloat16)0.05439f);
  V16 h = to_v16bfloat16(aie::mac(cacc(0.2402265f), rb, c3));
  h = to_v16bfloat16(aie::mac(cacc(0.6931472f), rb, h));
  aie::accum<accfloat, 16> p = aie::mac(cacc(1.0f), rb, h);
  aie::vector<int32, 16> pb = aie::add(aie::vector_cast<int32>(p.to_vector<float>()),
                                       aie::upshift(aie::vector_cast<int32>(z), 23));
  aie::accum<accfloat, 16> o;
  o.from_vector(aie::vector_cast<float>(pb));
  return to_v16bfloat16(o);
}

// softmax(scale x) over the first n of d elements; the rest of the row is zero. sbits = limbs of scale * log2(e).
static void softmax_row(const bfloat16 *__restrict in, bfloat16 *__restrict out, int d, int n, int32_t sbits) {
  const int nf = n >> 4, rem = n & 15, nvec = (n + 15) >> 4, dv = d >> 4;
  const V16 low = aie::broadcast<bfloat16, 16>(std::numeric_limits<bfloat16>::lowest());
  V16 mx = low;
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(4)
  for (int i = 0; i < nf; i++) mx = aie::max(mx, aie::load_v<16>(in + 16 * i));
  if (rem) mx = aie::max(mx, aie::select(low, aie::load_v<16>(in + 16 * nf), lanes_lt(rem)));
  const bfloat16 m = aie::reduce_max(mx);
  const V16 mv = aie::broadcast<bfloat16, 16>(m);
  const v32bfloat16 s2 = bf16_pair(bf16_lanes(sbits & 0xffff), bf16_lanes((sbits >> 16) & 0xffff));
  const v16accfloat negc = msc_elem_16_2(bf16_pair(mv, mv), s2, aie::zeros<accfloat, 16>());
  aie::accum<accfloat, 16> sum = aie::zeros<accfloat, 16>();
  const int ng = nf >> 2;
  for (int g = 0; g < ng; g++) {                                                    // 4 independent chains per iteration (hides the latency)
    V16 e0 = exp2_16(s2, negc, aie::load_v<16>(in + 64 * g));
    V16 e1 = exp2_16(s2, negc, aie::load_v<16>(in + 64 * g + 16));
    V16 e2 = exp2_16(s2, negc, aie::load_v<16>(in + 64 * g + 32));
    V16 e3 = exp2_16(s2, negc, aie::load_v<16>(in + 64 * g + 48));
    sum = aie::add(aie::add(aie::add(aie::add(sum, e0), e1), e2), e3);
    aie::store_v(out + 64 * g, e0);
    aie::store_v(out + 64 * g + 16, e1);
    aie::store_v(out + 64 * g + 32, e2);
    aie::store_v(out + 64 * g + 48, e3);
  }
  for (int i = 4 * ng; i < nf; i++) {
    V16 e = exp2_16(s2, negc, aie::load_v<16>(in + 16 * i));
    sum = aie::add(sum, e);
    aie::store_v(out + 16 * i, e);
  }
  if (rem) {
    V16 e = exp2_16(s2, negc, aie::load_v<16>(in + 16 * nf));
    e = aie::select(aie::zeros<bfloat16, 16>(), e, lanes_lt(rem));
    sum = aie::add(sum, e);
    aie::store_v(out + 16 * nf, e);
  }
  const float invf = aie::inv(aie::reduce_add(sum.to_vector<float>()));
  const bfloat16 ih = (bfloat16)invf, il = (bfloat16)(invf - (float)ih);              // 1/sum as two limbs
  const v32bfloat16 iv = bf16_pair(aie::broadcast<bfloat16, 16>(ih), aie::broadcast<bfloat16, 16>(il));
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(4)
  for (int i = 0; i < nvec; i++) {
    V16 e = aie::load_v<16>(out + 16 * i);
    aie::store_v(out + 16 * i, V16(to_v16bfloat16(mac_elem_16_2(bf16_pair(e, e), iv, aie::zeros<accfloat, 16>()))));
  }
  for (int i = nvec; i < dv; i++) aie::store_v(out + 16 * i, aie::zeros<bfloat16, 16>());
}


// T0d: bf16 -> int8, x * inv (inv = bf16 bits in pad0[3]), round to nearest even, saturate. n multiple of 16.
static void quant_rows(const bfloat16 *__restrict src, int8_t *__restrict dst, int n, int32_t ibits) {
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  ::aie::set_saturation(aie::saturation_mode::saturate);
  const aie::vector<bfloat16, 16> os = aie::broadcast<bfloat16, 16>(__builtin_bit_cast(bfloat16, (int16_t)ibits));
  for (int i = 0; i < n / 16; i++)
    aie::store_v(dst + 16 * i, aie::to_fixed<int8>(aie::mul(aie::load_v<16>(src + 16 * i), os).template to_vector<float>(), 0));
  ::aie::set_saturation(aie::saturation_mode::none);   // do not leak into the softmax / LN rows
}

static inline const ConvParams *params(const int8_t *W) { return (const ConvParams *)(W + DIM_K * DIM_N); }

static inline void copy4k(const int8_t *__restrict s, int8_t *__restrict o) {
  for (int i = 0; i < 4096 / 64; i++) aie::store_v(o + 64 * i, aie::load_v<64>(s + 64 * i));
}

extern "C" {

int32_t conv_flags(const int8_t *W) { return *(const volatile int32_t *)&params(W)->flags; }

void conv_k1(const int8_t *__restrict A, const int8_t *__restrict W, int32_t *__restrict S) {
  const ConvParams *P = params(W);
  if (!(P->flags & F_ROW)) return;
  ::aie::set_rounding(aie::rounding_mode::conv_even);
  const bfloat16 *in = (const bfloat16 *)A;
  bfloat16 *out = (bfloat16 *)S;
  if (P->rq == RO_LNQ) out = (bfloat16 *)((int8_t *)S + 8192);   // LN result in the upper half of S, int8 result in S[0 .. rows d)
  const int d = P->pad0[0], n = P->pad0[1], rows = P->pad0[2], reps = P->kb;
  for (int r = 0; r < reps; r++) {
    if (P->rq == RO_Q) {
      quant_rows(in, (int8_t *)S, rows * d, P->pad0[3]);
    } else if (P->rq == RO_SOFTMAX) {
      for (int i = 0; i < rows; i++) softmax_row(in + i * d, out + i * d, d, n, P->pad0[3]);
    } else {
      for (int i = 0; i < rows; i++) {
        if (P->rq == RO_LN_AFFINE || P->rq == RO_LNQ) layer_norm<bfloat16, true>(in + i * d, out + i * d, d, 1e-5f, (const bfloat16 *)W, (const bfloat16 *)W + d);
        else layer_norm<bfloat16, false>(in + i * d, out + i * d, d);
      }
      if (P->rq == RO_LNQ) quant_rows(out, (int8_t *)S, rows * d, P->pad0[3]);
    }
  }
}

void conv_k2(const int8_t *__restrict A, const int8_t *__restrict W, const int32_t *__restrict S, int8_t *__restrict O) {
  copy4k((const int8_t *)S, O);
}

void conv_k2h(const int8_t *__restrict A, const int8_t *__restrict W, const int32_t *__restrict S, int8_t *__restrict O) {
  copy4k((const int8_t *)S + 4096, O);
}
}

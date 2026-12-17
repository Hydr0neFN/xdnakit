//===- conv_bench.cc -------------------------------------------*- C++ -*-===//
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// conv_i8.cc plus a cycle-count entry point for the one-core test design.
//
//===----------------------------------------------------------------------===//
#include "conv_i8.cc"

#ifndef TIMER_LOW
#error "pass -DTIMER_LOW=<core tile timer register> (devices/npu1.py)"
#endif

static constexpr int REP = 64;

template <typename F> static inline int32_t cycles(F f) {
  uint32_t t = read_tm(TIMER_LOW);
  for (int i = 0; i < REP; i++)
    f();
  return (int32_t)(read_tm(TIMER_LOW) - t);
}

extern "C" {
// O[0] = REP, then the cycles of REP calls: K1 add, K1 first, K2 by mode (shift8, mul16, mul32),
// K2 with residual (mul16, mul32), an empty body (timer only).
__attribute__((noinline)) void conv_bench(int8_t *A, int8_t *W, int32_t *S, int8_t *Out) {
  ConvParams *P = (ConvParams *)params(W);
  volatile int32_t *O = (volatile int32_t *)Out;
  auto run1 = [&] { conv_k1(A, W, S); };
  auto run2 = [&] { conv_k2(A, W, S, Out + 64); };
  auto set = [&](int32_t f, int32_t rq) { *(volatile int32_t *)&P->flags = f; *(volatile int32_t *)&P->rq = rq; };
  int32_t r[8];
  set(F_MAC, 0), r[0] = cycles(run1);
  set(F_FIRST | F_MAC, 0), r[1] = cycles(run1);
  set(F_LAST, RQ_SHIFT8), r[2] = cycles(run2);
  set(F_LAST, RQ_MUL16), r[3] = cycles(run2);
  set(F_LAST, RQ_MUL32), r[4] = cycles(run2);
  set(F_LAST | F_RES, RQ_MUL16), r[5] = cycles(run2);
  set(F_LAST | F_RES, RQ_MUL32), r[6] = cycles(run2);
  r[7] = cycles([] {});
  O[0] = REP;
  for (int i = 0; i < 8; i++)
    O[1 + i] = r[i];
}
}

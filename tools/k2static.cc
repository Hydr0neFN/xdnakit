// One exported function per K2 mode, for the static schedule view (tools/kcycles.py).
#include "../kernels/aie2/conv_i8.cc"
extern "C" {
#define X(n, rq, res) __attribute__((noinline)) void n(const int32_t *S, const ConvParams *P, const int8_t *R, int8_t *O) { k2<rq, res>(S, P, R, O); }
X(k2_shift8, RQ_SHIFT8, false)
X(k2_fast16, RQ_FAST16, false)
X(k2_fast16_res, RQ_FAST16, true)
X(k2_mul16, RQ_MUL16, false)
X(k2_mul16_res, RQ_MUL16, true)
X(k2_mul32, RQ_MUL32, false)
X(k2_mul32_res, RQ_MUL32, true)
__attribute__((noinline)) void k1_add(const int8_t *A, const int8_t *W, const int32_t *b, int32_t *S) { k1<false>(A, W, b, S, DIM_K / 8); }
__attribute__((noinline)) void k1_first(const int8_t *A, const int8_t *W, const int32_t *b, int32_t *S) { k1<true>(A, W, b, S, DIM_K / 8); }
}

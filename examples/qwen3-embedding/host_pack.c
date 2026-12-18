/* SPDX-License-Identifier: Apache-2.0
 * host_pack.c: host-side helpers of the Qwen3-Embedding NPU engine (qwen3_npu.py). AVX2, no libc.
 * Plain IEEE integer / float ops only, so every result equals the numpy expression it replaces (bf16 = round to nearest even).
 * build: gcc -O3 -mavx2 -mfma -ffp-contract=off -fno-fast-math -fno-builtin -fno-tree-loop-distribute-patterns -fPIC -shared -nostdlib -o host_pack.so host_pack.c
 * qwen3_npu.py falls back to numpy when the .so is missing.
 * Layouts (see qwen3_npu.py): ch [nk][rb][S][64 tok][64 k] bf16; x per column [J][R][S][64][64]; y per column [J][R][2][NC][32][64];
 * acc [nb][J][rb][2][NC][32][64] fp32; out [rows][n] fp32.
 */
#include <stdint.h>
#include <immintrin.h>

typedef int64_t i64;
typedef uint16_t u16;

static inline u16 cvt1(float f) {
    union { float f; uint32_t u; } v; v.f = f;
    return (u16)((v.u + (0x7FFFu + ((v.u >> 16) & 1u))) >> 16);
}

/* 16 floats -> 16 bf16 (RNE) */
static inline __m256i cvt16(const float *p) {
    const __m256i one = _mm256_set1_epi32(1), bias = _mm256_set1_epi32(0x7FFF);
    __m256i a = _mm256_loadu_si256((const __m256i *)p), b = _mm256_loadu_si256((const __m256i *)(p + 8));
    a = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(a, bias), _mm256_and_si256(_mm256_srli_epi32(a, 16), one)), 16);
    b = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(b, bias), _mm256_and_si256(_mm256_srli_epi32(b, 16), one)), 16);
    return _mm256_permute4x64_epi64(_mm256_packus_epi32(a, b), 0xD8);
}

/* a [rows][k] fp32 (row stride k) -> ch [nk][rb][S][64][64] bf16; rows past `rows` and columns past k are zero. kc range [kc0, kc1), row-block range [r0, r1). */
void hp_pack_a(const float *a, i64 rows, i64 k, i64 rb, i64 S, i64 kc0, i64 kc1, i64 r0, i64 r1, u16 *ch) {
    for (i64 kc = kc0; kc < kc1; kc++)
        for (i64 r = r0; r < r1; r++)
            for (i64 s = 0; s < S; s++) {
                u16 *o = ch + ((kc * rb + r) * S + s) * 4096;
                i64 c0 = kc * S * 64 + s * 64;
                for (i64 t = 0; t < 64; t++, o += 64) {
                    i64 tok = r * 64 + t;
                    if (tok >= rows || c0 >= k) { for (i64 i = 0; i < 64; i += 16) _mm256_storeu_si256((__m256i *)(o + i), _mm256_setzero_si256()); continue; }
                    const float *p = a + tok * k + c0;
                    if (c0 + 64 <= k) { for (i64 i = 0; i < 64; i += 16) _mm256_storeu_si256((__m256i *)(o + i), cvt16(p + i)); }
                    else { for (i64 i = 0; i < 64; i++) o[i] = (c0 + i < k) ? cvt1(p[i]) : 0; }
                }
            }
}

/* x [NC][J][R][S*4096] bf16: column c, replica j <- first rb row blocks of src[c] ([rb][S*4096]). n = rb * S * 4096 (elements per replica). */
void hp_fill_x(u16 *x, const u16 *const *src, i64 NC, i64 J, i64 R, i64 rbS4096, i64 S4096) {
    for (i64 c = 0; c < NC; c++)
        for (i64 j = 0; j < J; j++) {
            u16 *d = x + (c * J + j) * R * S4096; const u16 *s = src[c];
            for (i64 i = 0; i < rbS4096; i += 16) _mm256_storeu_si256((__m256i *)(d + i), _mm256_loadu_si256((const __m256i *)(s + i)));
        }
}

/* acc [J][rb][inner] (+)= bf16->fp32 of y [J][R][inner] (first rb blocks per j). init != 0: assign instead of add. inner = 2*NC*32*64, multiple of 16. */
void hp_acc_y(const u16 *y, float *acc, i64 J, i64 R, i64 rb, i64 inner, i64 init) {
    i64 n = rb * inner;
    for (i64 j = 0; j < J; j++) {
        const u16 *s = y + j * R * inner; float *d = acc + j * n;
        if (init) {
            for (i64 i = 0; i < n; i += 8) {
                __m256i v = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(s + i))), 16);
                _mm256_storeu_ps(d + i, _mm256_castsi256_ps(v));
            }
        } else {
            for (i64 i = 0; i < n; i += 8) {
                __m256i v = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(s + i))), 16);
                _mm256_storeu_ps(d + i, _mm256_add_ps(_mm256_loadu_ps(d + i), _mm256_castsi256_ps(v)));
            }
        }
    }
}

/* acc [nb][J][rb][2][NC][32][64] -> out [rows][ldo] fp32 (bf16-rounded): out[r*64+h*32+t][b*J*NC*64 + (j*NC+core)*64 + ch]. nb range [b0, b1), j range [j0, j1). */
void hp_finish(const float *acc, float *out, i64 J, i64 NC, i64 rb, i64 rows, i64 ldo, i64 b0, i64 b1, i64 j0, i64 j1) {
    const __m256i one = _mm256_set1_epi32(1), bias = _mm256_set1_epi32(0x7FFF), mask = _mm256_set1_epi32((int)0xFFFF0000u);
    for (i64 b = b0; b < b1; b++)
        for (i64 j = j0; j < j1; j++)
            for (i64 r = 0; r < rb; r++)
                for (i64 h = 0; h < 2; h++)
                    for (i64 c = 0; c < NC; c++) {
                        const float *s = acc + ((((b * J + j) * rb + r) * 2 + h) * NC + c) * 32 * 64;
                        for (i64 t = 0; t < 32; t++) {
                            i64 tok = r * 64 + h * 32 + t;
                            if (tok >= rows) break;
                            float *d = out + tok * ldo + b * J * NC * 64 + (j * NC + c) * 64;
                            for (i64 i = 0; i < 64; i += 8) {
                                __m256i u = _mm256_loadu_si256((const __m256i *)(s + t * 64 + i));
                                u = _mm256_and_si256(_mm256_add_epi32(_mm256_add_epi32(u, bias), _mm256_and_si256(_mm256_srli_epi32(u, 16), one)), mask);
                                _mm256_storeu_si256((__m256i *)(d + i), u);
                            }
                        }
                    }
}

/* ---------------------------------------------------------------- small ops (fp32, AVX2 + FMA) */
static inline __m256 exp8(__m256 x) {                       /* Cephes expf, rel. error ~1e-7, x clamped to [-87.3, 88.3] */
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x); r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f)); p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f)); p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    __m256 y = _mm256_add_ps(_mm256_fmadd_ps(_mm256_mul_ps(p, r), r, r), _mm256_set1_ps(1.0f));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}
static inline __m256 bf16r8(__m256 f) {
    __m256i u = _mm256_castps_si256(f);
    u = _mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7FFF)), _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1)));
    return _mm256_castsi256_ps(_mm256_and_si256(u, _mm256_set1_epi32((int)0xFFFF0000u)));
}
static inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); s = _mm_add_ps(s, _mm_movehl_ps(s, s)); s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1)); return _mm_cvtss_f32(s);
}

/* out = x / sqrt(mean(x^2) + eps) * w, rows [r0, r1) of x [*][d] (d multiple of 8) */
void hp_rms(const float *x, const float *w, float *out, i64 r0, i64 r1, i64 d, float eps) {
    for (i64 r = r0; r < r1; r++) {
        const float *p = x + r * d; __m256 a = _mm256_setzero_ps();
        for (i64 i = 0; i < d; i += 8) { __m256 v = _mm256_loadu_ps(p + i); a = _mm256_fmadd_ps(v, v, a); }
        __m128 t = _mm_set_ss(hsum8(a) / (float)d + eps); __m256 sc = _mm256_set1_ps(_mm_cvtss_f32(_mm_sqrt_ss(t)));
        for (i64 i = 0; i < d; i += 8) _mm256_storeu_ps(out + r * d + i, _mm256_mul_ps(_mm256_div_ps(_mm256_loadu_ps(p + i), sc), _mm256_loadu_ps(w + i)));
    }
}

/* per token r in [r0, r1) and head h < nh: y = rms(x[r][h][0:128]) * w, NeoX rope with cs[r][0:64], then bf16 rounding -> out [*][nh][128]. x row stride ld floats. */
void hp_qknorm_rope(const float *x, i64 ld, const float *w, const float *cs, const float *sn, float *out, i64 r0, i64 r1, i64 nh, float eps) {
    for (i64 r = r0; r < r1; r++)
        for (i64 h = 0; h < nh; h++) {
            const float *p = x + r * ld + h * 128; float *o = out + (r * nh + h) * 128; __m256 a = _mm256_setzero_ps();
            for (i64 i = 0; i < 128; i += 8) { __m256 v = _mm256_loadu_ps(p + i); a = _mm256_fmadd_ps(v, v, a); }
            __m128 t = _mm_set_ss(hsum8(a) / 128.0f + eps); __m256 sc = _mm256_set1_ps(_mm_cvtss_f32(_mm_sqrt_ss(t)));
            for (i64 i = 0; i < 64; i += 8) {
                __m256 x1 = _mm256_mul_ps(_mm256_div_ps(_mm256_loadu_ps(p + i), sc), _mm256_loadu_ps(w + i));
                __m256 x2 = _mm256_mul_ps(_mm256_div_ps(_mm256_loadu_ps(p + 64 + i), sc), _mm256_loadu_ps(w + 64 + i));
                __m256 c = _mm256_loadu_ps(cs + r * 64 + i), s = _mm256_loadu_ps(sn + r * 64 + i);
                _mm256_storeu_ps(o + i, bf16r8(_mm256_sub_ps(_mm256_mul_ps(x1, c), _mm256_mul_ps(x2, s))));
                _mm256_storeu_ps(o + 64 + i, bf16r8(_mm256_add_ps(_mm256_mul_ps(x2, c), _mm256_mul_ps(x1, s))));
            }
        }
}

/* dst [n][w] = bf16r(src [n][ld]) (w multiple of 8) */
void hp_copy_bf16r(const float *src, i64 ld, float *dst, i64 r0, i64 r1, i64 w) {
    for (i64 r = r0; r < r1; r++) for (i64 i = 0; i < w; i += 8) _mm256_storeu_ps(dst + r * w + i, bf16r8(_mm256_loadu_ps(src + r * ld + i)));
}

/* out = a / (1 + exp(min(-a, 80))) * b, a = gu[r][0:ff], b = gu[r][ff:2ff]; rows [r0, r1) */
void hp_swiglu(const float *gu, float *out, i64 r0, i64 r1, i64 ff) {
    const __m256 one = _mm256_set1_ps(1.0f), cap = _mm256_set1_ps(80.0f), neg = _mm256_set1_ps(-0.0f);
    for (i64 r = r0; r < r1; r++) {
        const float *a = gu + r * 2 * ff, *b = a + ff;
        for (i64 i = 0; i < ff; i += 8) {
            __m256 va = _mm256_loadu_ps(a + i), e = exp8(_mm256_min_ps(_mm256_xor_ps(va, neg), cap));
            _mm256_storeu_ps(out + r * ff + i, _mm256_mul_ps(_mm256_div_ps(va, _mm256_add_ps(one, e)), _mm256_loadu_ps(b + i)));
        }
    }
}

/* causal GQA attention of one sequence for q heads [h0, h1): q [n][nq][128], k, v [n][nkv][128] (all bf16-valued fp32), out [n][nq*128].
 * p = bf16(softmax(q.k / sqrt(128))), out = p.v. sc = scratch of n floats (>= n + 8). */
void hp_attn(const float *q, const float *k, const float *v, float *out, i64 n, i64 nq, i64 nkv, i64 h0, i64 h1, float *sc) {
    const float scale = 0.08838834764831845f;       /* 1/sqrt(128) */
    for (i64 h = h0; h < h1; h++) {
        i64 kh = h / (nq / nkv);
        for (i64 i = 0; i < n; i++) {
            const float *qi = q + (i * nq + h) * 128; __m256 q0 = _mm256_loadu_ps(qi), q1 = _mm256_loadu_ps(qi + 8), q2 = _mm256_loadu_ps(qi + 16), q3 = _mm256_loadu_ps(qi + 24);
            __m256 q4 = _mm256_loadu_ps(qi + 32), q5 = _mm256_loadu_ps(qi + 40), q6 = _mm256_loadu_ps(qi + 48), q7 = _mm256_loadu_ps(qi + 56);
            __m256 q8 = _mm256_loadu_ps(qi + 64), q9 = _mm256_loadu_ps(qi + 72), qa = _mm256_loadu_ps(qi + 80), qb = _mm256_loadu_ps(qi + 88);
            __m256 qc = _mm256_loadu_ps(qi + 96), qd = _mm256_loadu_ps(qi + 104), qe = _mm256_loadu_ps(qi + 112), qf = _mm256_loadu_ps(qi + 120);
            float mx = -3.0e38f;
            for (i64 j = 0; j <= i; j++) {
                const float *kj = k + (j * nkv + kh) * 128;
                __m256 a0 = _mm256_mul_ps(q0, _mm256_loadu_ps(kj)), a1 = _mm256_mul_ps(q1, _mm256_loadu_ps(kj + 8));
                a0 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kj + 16), a0); a1 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(kj + 24), a1);
                a0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(kj + 32), a0); a1 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(kj + 40), a1);
                a0 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(kj + 48), a0); a1 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(kj + 56), a1);
                a0 = _mm256_fmadd_ps(q8, _mm256_loadu_ps(kj + 64), a0); a1 = _mm256_fmadd_ps(q9, _mm256_loadu_ps(kj + 72), a1);
                a0 = _mm256_fmadd_ps(qa, _mm256_loadu_ps(kj + 80), a0); a1 = _mm256_fmadd_ps(qb, _mm256_loadu_ps(kj + 88), a1);
                a0 = _mm256_fmadd_ps(qc, _mm256_loadu_ps(kj + 96), a0); a1 = _mm256_fmadd_ps(qd, _mm256_loadu_ps(kj + 104), a1);
                a0 = _mm256_fmadd_ps(qe, _mm256_loadu_ps(kj + 112), a0); a1 = _mm256_fmadd_ps(qf, _mm256_loadu_ps(kj + 120), a1);
                float s = hsum8(_mm256_add_ps(a0, a1)) * scale; sc[j] = s; if (s > mx) mx = s;
            }
            i64 m = i + 1, m8 = (m + 7) & ~7; for (i64 j = m; j < m8; j++) sc[j] = -3.0e38f;      /* pad: exp -> 0 after the clamp */
            __m256 vm = _mm256_set1_ps(mx), vs = _mm256_setzero_ps();
            for (i64 j = 0; j < m8; j += 8) _mm256_storeu_ps(sc + j, exp8(_mm256_sub_ps(_mm256_loadu_ps(sc + j), vm)));
            for (i64 j = m; j < m8; j++) sc[j] = 0.0f;
            for (i64 j = 0; j < m8; j += 8) vs = _mm256_add_ps(vs, _mm256_loadu_ps(sc + j));
            float tot = hsum8(vs);
            __m256 inv = _mm256_set1_ps(1.0f / tot);
            for (i64 j = 0; j < m8; j += 8) _mm256_storeu_ps(sc + j, bf16r8(_mm256_mul_ps(_mm256_loadu_ps(sc + j), inv)));
            __m256 o0 = _mm256_setzero_ps(), o1 = o0, o2 = o0, o3 = o0, o4 = o0, o5 = o0, o6 = o0, o7 = o0, o8 = o0, o9 = o0, oa = o0, ob = o0, oc = o0, od = o0, oe = o0, of = o0;
            for (i64 j = 0; j < m; j++) {
                const float *vj = v + (j * nkv + kh) * 128; __m256 p = _mm256_set1_ps(sc[j]);
                o0 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj), o0); o1 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 8), o1);
                o2 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 16), o2); o3 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 24), o3);
                o4 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 32), o4); o5 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 40), o5);
                o6 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 48), o6); o7 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 56), o7);
                o8 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 64), o8); o9 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 72), o9);
                oa = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 80), oa); ob = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 88), ob);
                oc = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 96), oc); od = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 104), od);
                oe = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 112), oe); of = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 120), of);
            }
            float *oo = out + i * nq * 128 + h * 128;
            _mm256_storeu_ps(oo, o0); _mm256_storeu_ps(oo + 8, o1); _mm256_storeu_ps(oo + 16, o2); _mm256_storeu_ps(oo + 24, o3);
            _mm256_storeu_ps(oo + 32, o4); _mm256_storeu_ps(oo + 40, o5); _mm256_storeu_ps(oo + 48, o6); _mm256_storeu_ps(oo + 56, o7);
            _mm256_storeu_ps(oo + 64, o8); _mm256_storeu_ps(oo + 72, o9); _mm256_storeu_ps(oo + 80, oa); _mm256_storeu_ps(oo + 88, ob);
            _mm256_storeu_ps(oo + 96, oc); _mm256_storeu_ps(oo + 104, od); _mm256_storeu_ps(oo + 112, oe); _mm256_storeu_ps(oo + 120, of);
        }
    }
}

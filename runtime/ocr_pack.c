// SPDX-License-Identifier: Apache-2.0
// f32 NCHW line batches <-> device layout of x / y of the flat 1x1 segment (bf16, ceil(Ctot/PS) planes of PS channels, plane p at element offset p*pstride, PS elements per pixel; plane p holds channels p*PS .. min(Ctot,(p+1)*PS)-1).
// pack:   nb batches, batch b = float[N_b][C][HW_b]; pixels are numbered batch by batch, image by image, pixel (h*w) within the image.
//         dst[pixel*PS + c] = bf16(src) (round to nearest even, uint32 arithmetic as design/tile.bf16_bits); channels C..PS-1 are not touched.
// unpack: the inverse (bf16 -> f32 is a shift). Only real pixels and C real channels are read / written.
// Build: gcc -O3 -mavx512f -mavx512bw -mavx512vl -shared -fPIC -pthread -o ocr_pack.so ocr_pack.c   (AVX-512F/BW/VL; no libgomp: runs in the npucnn container)
#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TP 64   // pixels per work unit
typedef struct { const void *const *b; const int *n, *hw; int nb, C, PS, nt, nts; void *dst; const void *srcp; int unpack; long ntiles; long *img_start; long *tile_start; long next; long tpp, pstride; } Job;

static inline void tr16(__m512 r[16]) {
    __m512 v[16];
    for (int g = 0; g < 4; g++) {
        __m512 u0 = _mm512_unpacklo_ps(r[4*g], r[4*g+1]), u1 = _mm512_unpackhi_ps(r[4*g], r[4*g+1]);
        __m512 u2 = _mm512_unpacklo_ps(r[4*g+2], r[4*g+3]), u3 = _mm512_unpackhi_ps(r[4*g+2], r[4*g+3]);
        v[0*4+g] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(u0), _mm512_castps_pd(u2)));
        v[1*4+g] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(u0), _mm512_castps_pd(u2)));
        v[2*4+g] = _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(u1), _mm512_castps_pd(u3)));
        v[3*4+g] = _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(u1), _mm512_castps_pd(u3)));
    }
    for (int j = 0; j < 4; j++) {
        __m512 w0 = _mm512_shuffle_f32x4(v[4*j+0], v[4*j+1], 0x88), w1 = _mm512_shuffle_f32x4(v[4*j+0], v[4*j+1], 0xDD);
        __m512 w2 = _mm512_shuffle_f32x4(v[4*j+2], v[4*j+3], 0x88), w3 = _mm512_shuffle_f32x4(v[4*j+2], v[4*j+3], 0xDD);
        r[0*4+j]  = _mm512_shuffle_f32x4(w0, w2, 0x88); r[1*4+j]  = _mm512_shuffle_f32x4(w1, w3, 0x88);
        r[2*4+j]  = _mm512_shuffle_f32x4(w0, w2, 0xDD); r[3*4+j]  = _mm512_shuffle_f32x4(w1, w3, 0xDD);
    }
}

static inline __m256i bf16x16(__m512 x) {
    __m512i u = _mm512_castps_si512(x), one = _mm512_set1_epi32(1), rnd = _mm512_set1_epi32(0x7FFF);
    u = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(u, rnd), _mm512_and_si512(_mm512_srli_epi32(u, 16), one)), 16);
    return _mm512_cvtepi32_epi16(u);
}

// one image: src [C][hw] f32, pixels p0..p0+cnt-1 (cnt <= TP) -> dst + p0*PS (bf16)
static void pack_tile(const float *src, long hw, long p0, int cnt, uint16_t *dst, int C, int PS, int nt_store) {
    for (int c0 = 0; c0 < C; c0 += 32)
        for (int s = 0; s < cnt; s += 16) {
            int m = cnt - s < 16 ? cnt - s : 16; __mmask16 mk = (__mmask16)((1u << m) - 1);
            __m512 a[16], b[16];
            for (int i = 0; i < 16; i++) {
                const float *p = src + (long)(c0 + i) * hw + p0 + s;
                a[i] = m == 16 ? _mm512_loadu_ps(p) : _mm512_maskz_loadu_ps(mk, p);
                b[i] = m == 16 ? _mm512_loadu_ps(p + 16 * hw) : _mm512_maskz_loadu_ps(mk, p + 16 * hw);
            }
            tr16(a); tr16(b);
            for (int i = 0; i < m; i++) {
                __m512i o = _mm512_inserti64x4(_mm512_castsi256_si512(bf16x16(a[i])), bf16x16(b[i]), 1);
                uint16_t *d = dst + (p0 + s + i) * (long)PS + c0;
                if (nt_store) _mm512_stream_si512((void *)d, o); else _mm512_storeu_si512((void *)d, o);
            }
        }
}

static void unpack_tile(const uint16_t *src, float *dst, long hw, long p0, int cnt, int C, int PS) {
    for (int c0 = 0; c0 < C; c0 += 32)
        for (int s = 0; s < cnt; s += 16) {
            int m = cnt - s < 16 ? cnt - s : 16; __mmask16 mk = (__mmask16)((1u << m) - 1);
            __m512 a[16], b[16];
            for (int i = 0; i < 16; i++) {
                if (i < m) {
                    __m512i o = _mm512_loadu_si512((const void *)(src + (p0 + s + i) * (long)PS + c0));
                    a[i] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(o)), 16));
                    b[i] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(o, 1)), 16));
                } else { a[i] = b[i] = _mm512_setzero_ps(); }
            }
            tr16(a); tr16(b);
            for (int i = 0; i < 16; i++) {
                float *p = dst + (long)(c0 + i) * hw + p0 + s;
                if (m == 16) { _mm512_storeu_ps(p, a[i]); _mm512_storeu_ps(p + 16 * hw, b[i]); }
                else { _mm512_mask_storeu_ps(p, mk, a[i]); _mm512_mask_storeu_ps(p + 16 * hw, mk, b[i]); }
            }
        }
}

// tile index -> (plane, batch, image, p0, cnt): tiles are numbered plane by plane, batch by batch, image by image, TP pixels each
static void *worker(void *arg) {
    Job *J = (Job *)arg;
    for (;;) {
        long t = __atomic_fetch_add(&J->next, 4, __ATOMIC_RELAXED);
        for (long u0 = t; u0 < t + 4 && u0 < J->ntiles; u0++) {
            long pl = u0 / J->tpp, u = u0 % J->tpp; int c0 = (int)pl * J->PS, Cn = J->C - c0 < J->PS ? J->C - c0 : J->PS;
            int lo = 0, hi = J->nb - 1;
            while (lo < hi) { int mid = (lo + hi + 1) / 2; if (J->tile_start[mid] <= u) lo = mid; else hi = mid - 1; }
            int b = lo; long hw = J->hw[b], tpi = (hw + TP - 1) / TP, k = u - J->tile_start[b], img = k / tpi, ti = k % tpi;
            long p0 = ti * TP; int cnt = (int)(hw - p0 < TP ? hw - p0 : TP); long pix = J->img_start[b] + img * hw;
            if (J->unpack) unpack_tile((const uint16_t *)J->srcp + pl * J->pstride + pix * J->PS, (float *)J->b[b] + (img * (long)J->C + c0) * hw, hw, p0, cnt, Cn, J->PS);
            else pack_tile((const float *)J->b[b] + (img * (long)J->C + c0) * hw, hw, p0, cnt, (uint16_t *)J->dst + pl * J->pstride + pix * J->PS, Cn, J->PS, J->nts);
        }
        if (t >= J->ntiles) return 0;
    }
}

static int run(int unpack, int nb, const void *const *b, const int *n, const int *hw, int C, int PS, long pstride, void *dst, const void *srcp, int nthr, int nts) {
    int planes = (C + PS - 1) / PS;
    if (PS % 32 || C % 32 || nb < 1) return -1;
    long *is = malloc(sizeof(long) * nb), *ts = malloc(sizeof(long) * (nb + 1)); long px = 0, tl = 0;
    for (int i = 0; i < nb; i++) { is[i] = px; ts[i] = tl; px += (long)n[i] * hw[i]; tl += (long)n[i] * ((hw[i] + TP - 1) / TP); }
    ts[nb] = tl;
    Job J = { b, n, hw, nb, C, PS, nthr, nts, dst, srcp, unpack, tl * planes, is, ts, 0, tl, pstride };
    if (nthr < 1) nthr = 1;
    if (nthr > 64) nthr = 64;
    pthread_t th[64]; int made = 0;
    for (int i = 1; i < nthr; i++) if (pthread_create(&th[made], 0, worker, &J) == 0) made++;
    worker(&J);
    for (int i = 0; i < made; i++) pthread_join(th[i], 0);
    if (nts) _mm_sfence();
    free(is); free(ts); return 0;
}

int o3d_pack(int nb, const float *const *src, const int *n, const int *hw, int C, int PS, long pstride, uint16_t *dst, int nthr, int nt_store) {
    return run(0, nb, (const void *const *)src, n, hw, C, PS, pstride, dst, 0, nthr, nt_store);
}
int o3d_unpack(int nb, float *const *dst, const int *n, const int *hw, int C, int PS, long pstride, const uint16_t *src, int nthr) {
    return run(1, nb, (const void *const *)dst, n, hw, C, PS, pstride, 0, src, nthr, 0);
}
static void *idle(void *a) { return a; }
int o3d_nop(int nthr) {   // thread start + join cost only
    pthread_t th[64]; int made = 0; if (nthr > 64) nthr = 64;
    for (int i = 1; i < nthr; i++) if (pthread_create(&th[made], 0, idle, 0) == 0) made++;
    for (int i = 0; i < made; i++) pthread_join(th[i], 0);
    return 0;
}

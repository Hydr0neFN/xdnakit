//===- conv_bf16.h ---------------------------------------------*- C++ -*-===//
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// bf16 x bf16 -> fp32 accumulate (K1), bias + residual + ReLU -> bf16 (K2), and
// the int8 -> bf16 cast step. Included by conv_i8.cc: one core program runs
// int8 and bf16 steps, chosen per W tile by the F_BF16 flag.
// The 4x4 register blocking of 4x8x4 products follows matmul_vectorized_4x4 of
// mlir-aie's aie_kernels/aie2/mm.cc, Copyright (C) 2025 Advanced Micro
// Devices, Inc., same licence. Layouts, the shuffle of the int8-blocked A tile,
// the epilogue and the cast are new.
//
// The bf16 tile uses the same bytes as the int8 tile (design/tile.py):
//   A: 64 pixels x 64 channels bf16 = 8 KB. The core DMA blocks it by 8 bytes,
//      so in L1 it is [16 blocks of 4 channels][64 pixels][4].
//   W: 64 out x 64 in bf16 = 8 KB, packed [J 4][kk 8][b 4][8 in][4 out]; then
//      the parameter block (bias as fp32 bits in ConvParams::bias).
//   S: fp32 [J 4][Z 4][a 4][b 4][4 px][4 ch] (m = 16Z + 4a + i, n = 16J + 4b + j).
//   O: two tiles per output (pixel halves h = 0, 1). The core DMA sends a tile
//      as 64 rows of 64 bytes from [8 blocks][64 rows][8 bytes]; row r is pixel
//      32h + r/2, channels 32(r%2) .. +32. So O[nb][r][j] = ch 32(r%2) + 4nb + j.
//
//===----------------------------------------------------------------------===//
#ifndef CONV_BF16_H
#define CONV_BF16_H

static constexpr unsigned KB16 = DIM_K / 2; // bf16 channels of one A tile
static_assert(DIM_M == 64 && DIM_N == 64 && KB16 == 64, "bf16 layout assumes 64x64x64");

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
template <bool RES>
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
      if (relu) { v0 = aie::max(v0, zero); v1 = aie::max(v1, zero); }
      auto [o0, o1] = aie::interleave_zip(v0, v1, 4);
      aie::store_v(po + 8 * g * 4, aie::concat(o0, o1));
    }
  }
}

// Cast step: S = float(x) for the 64 int8 channels 8*blk0 .. 8*blk0+63 of the A tile (int8 layout [16][64 px][8]).
// Exact: float(2^23 + x + 128) - (2^23 + 128), all integers below 2^24.
static void k1_cast(const int8_t *__restrict A, int blk0, float *__restrict S) {
  const aie::vector<int32_t, 16> magic = aie::broadcast<int32_t, 16>(0x4B000000 + 128);
  aie::accum<accfloat, 16> off;
  off.from_vector(aie::broadcast<float, 16>(-8388736.0f));
  for (unsigned J = 0; J < 4; J++)
    for (unsigned Z = 0; Z < 4; Z++)
      for (unsigned a = 0; a < 4; a++)
        for (unsigned c = 0; c < 2; c++) {
          const int8_t *pa = A + ((blk0 + 2 * J + c) * 64 + 16 * Z + 4 * a) * 8;
          aie::vector<int8_t, 32> v = aie::load_v<32>(pa);           // 4 px x 8 channels
          aie::vector<int8_t, 16> e[2] = {aie::filter_even(v, 4), aie::filter_odd(v, 4)};
          for (unsigned t = 0; t < 2; t++) {
            aie::vector<int32_t, 16> x = aie::unpack(aie::unpack(e[t]));
            aie::vector<int32_t, 16> bits = aie::add(x, magic);
            aie::accum<accfloat, 16> f;
            f.from_vector(bits.template cast_to<float>());
            f = aie::add(f, off);
            aie::store_v(S + (((J * 4 + Z) * 4 + a) * 4 + 2 * c + t) * 16, f.template to_vector<float>());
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

#endif

# Fused flash attention on XDNA1 (16 cores)

Shape: 1500 tokens, 20 heads, head dim 64, bf16, non-causal (Whisper-large encoder self-attention). One layer = 11.52 GFLOP.
Peak: 4.21 TFLOPS bf16 on 16 cores ([peak-and-roofline.md](peak-and-roofline.md)). "4 columns" on this page means physical columns 1 to 4. Machine: one Ryzen 5 7640U, 1028 MHz.
The code is not in this repository.

## 1. Result

NPU launch time per layer (all 20 heads), minimum of 21 launches (median in brackets):

| Path | ms / layer | TFLOPS | % of 4.21 | cosine min / worst row |
|---|---|---|---|---|
| separate QK^T GEMM + softmax + PV (12 GEMM cores + 4 softmax cores, scores through DDR) | 48.9 | 0.236 | 5.6 | |
| fused, K/V tiled 12x per head on the host | 20.65 (20.75) | 0.555 | 13.2 | 0.99998 / 0.99993 |
| fused, memory-tile replay, kernel unchanged | 21.14 (21.19) | 0.544 | 12.9 | 0.99998 / 0.99992 |
| replay + tuned kernel (unroll 4) | 16.61 (16.97) | 0.693 | 16.5 | 0.99998 / 0.99993 |
| replay + tuned kernel (unroll 8, row max unroll 4), "E3b" | 16.12 (16.38) | 0.715 | 17.0 | 0.99998 / 0.99993 |
| E3c k23: E3b + int32 row max | 13.99 | 0.823 (calc) | 19.6 (calc) | 0.99998 / n.r. |
| k55: + unsigned exp clamp | 13.38 | 0.861 (calc) | 20.5 (calc) | 0.99998 / n.r. |
| k87: k23 + quadratic exp | 12.95 | 0.890 (calc) | 21.1 (calc) | 0.99998 / n.r. |
| k119: clamp + quadratic exp | 12.58 | 0.916 (calc) | 21.8 (calc) | 0.99998 / n.r. |
| k119 + early K release ("split"), minimum of the run, no gain over k119 | 12.53 | 0.919 (calc) | 21.8 (calc) | 0.99998 / n.r. |
| E3d: k119 + grouped-B mmul (section 6), random data, minimum of 4 runs | 11.02 (11.07 to 11.74) | 1.045 (calc) | 24.8 (calc) | 0.99998 / n.r. |
| best kernel, stress data (scale 2, one outlier key x6, lazy-rescale branch active) | 18.73 (18.95) | 0.615 | 14.6 | 0.99999 / 0.9992 |
| tuned kernel with lazy rescale off (standard online softmax) | 29.57 (29.87) | 0.39 | 9.2 | 0.99997 / 0.99986 |

- Reference: fp32 softmax(QK^T / 8)V of the same bf16 inputs; random N(0,1) data; cosine per head over all 20 heads; worst row
  cosine 0.99993; max absolute error 0.004 (first fused design). A re-run gave byte-identical output.
- Target 15 ms: MISS with the E3b kernel (16.12 ms, about 0.9 ms short); the E3c kernel (section 5) reaches 12.53 to 12.58 ms. The E3c
  target of 12 ms: MISS (12.53 to 12.58 ms).
- E3c rows: same shape and reference, 20 heads on 4 columns, minimum of 21 launches. The cosine column shows the minimum over
  heads on random data; the worst-row value is n.r. (not recorded) for these rows. TFLOPS and percent are 11.52 GFLOP divided by the time.
- E3d (section 6) reaches 11.02 to 11.26 ms on random data; the 10 ms stretch target: MISS. The stress and lazy-rescale-off rows
  below were not repeated with E3d. 11.02 ms is 1.045 TFLOPS (calc), above the published ceiling of about 1.03 TFLOPS quoted in section 4,
  so that figure is not a bound for this kernel.
- Real activations: measured for E3c (section 5) and E3d (section 6). int8 Q/K: not measured.

## 2. Design

- A head's Q rows are cut into 32-row blocks (48 per head). Each column of 4 cores works on 5 heads (4 columns x 5 heads = 20);
  a core takes one Q block per round, 12 rounds per head.
- Per column: shim channel 0 -> memory tile -> broadcast of the K/V tile stream to the 4 cores; shim channel 1 -> memory tile -> one
  4 KB Q tile (32 rows) per core and round; core -> memory tile -> shim one 4 KB bf16 tile per round.
- K and V of a head are 8 KB B-operand-packed tiles of 64 keys: 24 blocks, padded to 1536 keys; a 64 B header carries the valid
  key count of the last block (28 valid keys).
- Per key block a core computes S = Q K^T (32x64, fp32), masks padding, takes the row max, computes P = exp((S - m) / 8) as bf16
  with the row sums in fp32, then O += P V into an fp32 accumulator in L1. At the end O / l is written as bf16. Scores, accumulator, m
  and l stay fp32; only P and the mmul operands are bf16. The scale 1/8 is fixed for head dim 64.
- Matrix multiply: bf16 mmul 4x8x4 in a 4x4 block template; bf16 exp built from bf16 multiplies (`exp_diff16`). Both come from the
  AMD mlir-air NPU1 attention kernel (programming_examples/flash_attention/kernel_fusion_based, PR 2066, MIT license), copied with attribution.
- Kernel code 9.2 KB (baseline) to 14.1 KB (best variant) of the 16 KB program memory; L1 use 53 KB of 64 KB.

### Lazy rescale

The reference max m moves only when a row max exceeds it by more than 64 raw score units (so P stays below e^8 and its fp32 sum
stays exact). That removes almost all accumulator rescales: one head on 4 cores 7.04 -> 4.40 ms (first fused design); for a whole
layer with the tuned kernel 29.57 -> 16.61 ms (13 ms per layer). Cost with a branch-active outlier key: +2.6 ms per layer
(18.73 vs 16.12 ms).

### Memory-tile K/V replay

The first fused design re-read the full head once per round of 4 Q blocks, so the host wrote the K/V tiles 12x per head
(95 MB per layer). Now one 396 KB head is loaded once per column into the 512 KB memory tile and a 12-BD chain re-reads it for each
Q round. The host K/V buffer fell from 95 MB to 7.9 MB per layer and the buffer write from 13.4 ms to 2.7 ms. Only one head fits the
memory tile, so there is a 0.4 ms per-layer stall at each head load (no double buffer). A memory-tile BD takes either no lock or one
acquire and one release, so the replay uses a dummy lock; see [dma-rules.md](dma-rules.md).

A tile-granular lock, DMA and stream simulation checked stream order and deadlock before any hardware run (5 seeds pass; the
first design's simulator was shown to fail on a mutated expectation; no mutation test of the replay locks).

## 3. Levers tried

One head on one column (c1h1, 288 K/V pairs), minimum ms, noisy: about 0.2 ms between runs.

| Variant | ms | Note |
|---|---|---|
| first fused design | 4.40 (earlier run) | |
| replay base | 4.54 | |
| zero-init of the QK accumulator | 4.39 | -0.15 |
| row max in 8 independent chains, alone | 4.53 | -0.01 |
| exp reorder + unroll 4, alone | 3.69 | -0.85, the largest single lever |
| all three, unroll 4 ("k7 u4") | 3.60 | |
| k7, unroll 2 | 3.96 | |
| k7, unroll 8 | 3.37 | |
| k7 u4 + row max loop unroll 4 | 3.47 | -0.13 on top of k7 u4 |
| k7 u8 + row max loop unroll 4 (best layer variant) | 3.72 (median 3.91) | slower than k7 u8 on one column (c1h1 is noisy); this variant gave the best layer time measured |
| k7 u8 + row max loop unroll 8 | does not link: 832 B over the 16 KB program memory | |

Pragmas (min iteration count on the mmul loops) changed no code size; effect not measured separately. Subset row max was rejected
(attention sinks). bf16 S or bf16 row max not built: the error grows with |S|; test on real activations first.

Ablation (skip one part, c1h1 minimum ms):

| Removed part | replay base 4.54 | with unroll 4 (3.60) |
|---|---|---|
| QK mmul | 3.84 (-0.70) | 3.19 (-0.43) |
| exp / P / row sum | 2.45 (-2.09) | 2.58 (-1.04) |
| rescale | 4.41 (-0.13) | 3.69 (+0.06) |
| PV mmul | 4.34 (-0.20) | 3.55 (-0.08) |
| row max | 4.03 (-0.51) | 3.07 (-0.56) |

## 4. Where the time goes and bounds

Section 4 describes the first design and the E3b kernel. For the E3c kernel see section 5.

First design, per K/V pair on one core, 15.3 us: QK^T mmul 2.3, exp / P / row sum 5.6, row max 1.25, rescale 0.9, PV mmul 0.35
(visible part; the rest hides behind the next K tile DMA wait). With all parts skipped the pair takes 5.3 us: the K/V stream floor
(two 8256 B tiles at 4 B/cycle = 4.0 us plus latency).

E3b kernel: about 12.4 us per pair (c1h1 3.6 ms / 288 pairs). Softmax vector work (exp 3.6 us, row max 1.9) and the QK mmul (1.5 us)
were assumed serial with the 32-bit DMA stream floor (5.3 us per pair = 7.6 ms per layer) and the 0.4 ms head-load stall; section 5 shows the floor does not bind for E3c. The core is
compute-bound; DDR use is about 5 GB/s (first design).

- Compute floor of the first design: about 4.6 us (two mmul passes at 128 MAC/cycle) + 4.1 us (exp at 2 ns per element, mlir-air figure)
  per pair = 8.7 us, about 13 ms per layer (0.88 TFLOPS) if mmul and exp do not overlap.
- Published roofline for fused attention on XDNA1: about 1.03 TFLOPS compute ceiling (Wang et al., arXiv 2609.21264; 16504
  instructions per 64x64 tile). The E3b kernel is at 0.715; E3c is at 0.919 (calc, section 5).
- Reference for the softmax lever: the mlir-air NPU1 change (PR 2066) cut softmax per 64x64 block from 22.1 to 8.2 us and the block
  from 35.3 to 16.9 us.

End to end (4 columns x 5 heads, tuned kernel unroll 4, host numpy, 8 threads), ms: pack K/V 8.9, pack Q 4.7, buffer writes 2.9,
launch 16.7, read + unpack 4.8, serial total 38.0 (the first fused path was 166.1: per-block Python pack 131.4, write 13.4, launch
20.8, read 0.5). With the host packing layer i+1 while the NPU runs layer i: 20.5 ms per layer (20.15 with the best kernel), bound
by the host (Q pack and unpack, 9 ms). The K/V-only host work (pack 8.9 + write 2.9 = 11.8 ms) hides behind the NPU time. So the
end-to-end time with K/V preparation is the E3b NPU time (16.1 ms) when it overlaps and 28 ms when serial.

## 5. E3c: compute-bound, 12.53 ms per layer

E3c is the E3b kernel with changes in the softmax part only. Layout, memory-tile replay and host buffers are unchanged. Time is the
minimum of 21 launches, 20 heads on 4 columns.

### Levers

| Variant | ms per layer | cosine min | Change |
|---|---|---|---|
| E3b (k7) | 16.12 | 0.99998 | baseline |
| k23: int32 row max | 13.99 | 0.99998 | -2.13; row max in 32-bit integer compare (`vmax_lt.s32`) instead of fp32 |
| k55: + unsigned exp clamp | 13.38 | 0.99998 | -0.61; the exp argument is clamped with an unsigned minimum |
| k87: k23 + quadratic exp, no clamp | 12.95 | 0.99998 | -1.04 against k23; quadratic 2^-f on [-0.5, 0.5], c1 -0.703125, c2 0.240234375, max relative error 2.0e-3 |
| k119: k23 + clamp + quadratic exp | 12.58 | 0.99998 | -0.37 against k87, -0.80 against k55 |
| k119 + split ("e") | 12.53 | 0.99998 | early K release: the core frees the K tile after QK^T, before the softmax; no gain (12.53 vs 12.58 ms), within noise |

Static exp loop per 32x64 block, in VLIW bundles: 439 (k23), 400 (k55), 367 (k87), 330 (k119). Code size 12.1 KB of 16 KB.
The variant numbers are bit flags of the kernel build: k87 has the quadratic exp without the clamp, k119 has both. The levers overlap
(the saving of one depends on which others are on), so the steps are not additive.

Tried without gain (one column, one head; the kernel variant of these runs is not stated in the report): exp loop unroll 2 or 4 and
row max unroll 2 or 8 are 0 to 8 % slower than unroll 8 / row max 4. These timings are noise-limited: the NPU was shared with other jobs and the maximum of a run reached 22 ms.

### Real activations

K, Q and V of layers 0, 16 and 31 of the Whisper-large-based model in [end-to-end.md](end-to-end.md), from an fp32 CPU chain (not the
int8 chain), k119:

| Layer | ms per layer | cosine min | worst row cosine |
|---|---|---|---|
| 0 | 13.07 | 0.999946 | 0.9999 |
| 16 | 12.89 | 0.999981 | 0.9998 |
| 31 | 13.04 | 0.999952 | 0.9996 |

- Lazy rescale fires in 0.21 % / 0.18 % / 0.05 % of the row blocks (layer 0 / 16 / 31), and in 0.5 % of the 32-row blocks when any row
  counts. No rescale cost is visible. The largest raw score magnitude was 271 / 110 / 219 (random data: far below).
- Real-data timing is 0.3 to 0.5 ms above random data. Shared-host noise was not separated from a data effect.

### Compute-bound

Ablation on one column, one head, k119, headers-only K/V stream ("tiny", 288 K/V pairs), minimum ms; "us per pair" is the
saving against the all-parts run divided by 288 (the parts do not add up exactly):

| Run | ms | us per pair |
|---|---|---|
| all parts | 2.51 | 8.7 |
| without QK mmul | 2.06 | 1.6 |
| without exp / P / row sum | 1.80 | 2.5 |
| without PV mmul | 1.91 | 2.1 |
| without all three (row max, mask, loops, locks left) | 0.51 | 1.75 (time left per pair) |

- The tiny stream is only 4 % faster than the real stream (2.75 against 2.87 ms at k23). The core is compute-bound, not
  DMA-bound. The earlier "all parts skipped" stream floor of 5.3 us per pair therefore probably does not add to the compute
  time and does not bind at this speed. This is inferred from the one 2.75 against 2.87 ms comparison, not measured separately.
- Not built, because they target a DMA bound that does not bind: K and V on two core input channels (all 6 + 6 memory-tile
  channels are in use), 64-row Q blocks (estimated 59.6 KB of L1), a double buffer for the head load (odd BD parity at 24
  prevents it). The head-load stall (0.4 ms per layer) is the most they would save.
- Compute levers left (estimate, not built): bf16 S with the subtract fused into exp (the fp32 subtract and convert is emulated), a
  cheaper PV accumulate (2.1 us against 1.6 us for QK^T), skipping padded work (last key block has 28 of 64 keys, the 48th Q
  block is padded: 1500 of 1536 rows, 2.4 %). About 0.4 us per pair would give 12.0 ms.
- Against the published ceiling of about 1.03 TFLOPS (section 4), 12.53 ms is 0.919 TFLOPS (calc).

Checks: hardware cosine on random data and on the real activations above. The tile-granular simulation of section 2 was not re-run
for k119; the hardware output check covers it. int8 Q/K was not tried.

## 6. E3d: grouped-B mmul, 11.0 to 11.3 ms per layer

E3d changes the inner mmul loop of the E3c kernel (k119 with early K release). DMA design, memory-tile replay, host buffers and the
softmax part are unchanged. Time is the minimum of the launches of a run (the number of launches per run is not recorded here);
20 heads on 4 columns (5 heads per column, 4 cores per head, so all 16 cores carry equal work: 1 head on 1 column takes 2.53 ms, 5
heads on 4 columns 2.2 ms per head).

### Lever

Bit 128 of the kernel flag word (k119 + 128 = k247): grouped-B mmul. The 4 B vectors of one key step are contiguous in L1 (the host packs each K/V tile as
[4 groups][8 key blocks][4][32] instead of the earlier order), so the 4x4 mmul block loads A0 to A3 and B0 to B3 with plain vector
loads. The static inner loop goes from 25 to 16 bundles and the kernel object from 12128 to 11168 B. It saves about 1 us per K/V pair
(8.7 to about 7.6 us).

| Variant | ms per layer, min (median) | cosine min |
|---|---|---|
| E3c baseline k119, same window | 12.57 (13.01) | 0.999984 |
| E3d, split, random data, 4 runs in 3 windows | 11.02 / 11.09 / 11.24 / 11.26 (11.07 to 11.74) | 0.999984 |
| E3d, not split, random data | 11.69 (12.20) | 0.999984 |
| E3d, real activations layer 0 | 11.44 (11.93) | 0.999946 |
| E3d, real activations layer 16 | 11.52 / 11.56 (12.05) | 0.999981 |
| E3d, real activations layer 31 | 11.59 / 12.04 (12.11) | 0.999952 |

- Random data: -12 % against the baseline (12.57 to 11.02 ms in the same window). The 10 ms stretch target: MISS.
- Real activations (fp32 CPU chain as in section 5, not the int8 chain): minima 11.4 to 12.0 ms, medians 11.9 to 12.1 ms. They run 0.3
  to 0.9 ms above random data; the layer-31 median is marginally above 12.0 ms. The cause is not known. The lazy rescale fires in
  0.2 % of the row blocks, so it is not that; data-dependent toggling or the exp clamp path are guesses.
- Cosine against fp32 per head: min 0.99995 on real data (0.999946 / 0.999981 / 0.999952), 0.999984 on random; worst row 0.9996 (layer 31).
- Other settings (one run each, random data, k247 base with exp unroll 8 and row max unroll 4): loop pragmas (k255) 11.09 ms, exp
  unroll 16 11.04, row max unroll 2 11.25, exp unroll 4 11.58; all within the +-0.2 ms noise except exp unroll 4. Half-size last key tile (28 of 64 keys valid) would save about 2 %, 0.25 ms; not built.
- Static budget per K/V pair, now about 6.5k cycles (mm0 about 1530, PV about 1650, exp loop 2640, rest of softmax about 564) against
  about 7.6 us measured; about 1.2 us per pair is unexplained stall or latency. The exp loop is the largest block (about 35 %): AIE2
  has no hardware exp2 and the quadratic exp2 takes about 20 cycles per 16 lanes.
- Ways to 10 ms, not built: fewer exp operations (initialise the accumulator with -m to drop the fp32 subtract, fewer moves and
  conversions and spills), the mmul prologue and epilogue (23 + 56 bundles around 128 MAC bundles per block), the stall above, and
  skipping the padded work (2 %).

### In the model

The kernel and the grouped K/V pack replaced E3c in the encoder ("v3" in [end-to-end.md](end-to-end.md) section 5). The encoder
output is bit-identical to the E3c encoder on 53 of 53 windows and on all 32 layers of 5 windows (0 differing elements; per-layer cosine
1.000000): the kernel changes the data movement only and the arithmetic order is unchanged. The text error gate (53 windows) gave
+0.00 pp, interval [+0.00, +0.00]; both arms used the same decode input because the encoder outputs were equal.
Attention per request went from 531 to 480 ms and the pack from 168 to 157 ms; the encoder from 3.263 to 3.198 s (-2.0 %), host CPU
0.610 to 0.600 s. The kernel alone predicted about 42 ms (1.3 ms x 32 layers); 51 ms was measured. The encoder chain keeps 2 hardware contexts.

## 7. Open

- E3b only: about 0.9 ms to the 15 ms target (reached by E3c). The DMA candidates listed then (64-row Q blocks, K and V on two
  input channels, a merged K/V tile) are not worth building at 12.5 ms because the core is compute-bound (section 5). The 0.4 ms
  head-load stall remains (memory tile holds one head).
- int8 Q/K not tried. Outlier keys cost +2.6 ms with the E3b kernel; the E3c lazy-rescale rate on real activations is in section 5.
- The host packs bf16 with uint32 rounding (finite inputs). A real layer would take bf16 from the previous NPU op, then the pack is a transpose.
- The debug dump of P first showed cosine 0.348; that was the host unpacking the dump with the output-tile layout. With the A layout
  the cosine is 0.99999.

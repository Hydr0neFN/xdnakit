# GEMM on XDNA1 (16 cores): results, levers, comparison, bounds

Peak and roofline: [peak-and-roofline.md](peak-and-roofline.md). Machine: one Ryzen 5 7640U (Phoenix), 16 cores, 1028 MHz.
Peaks: int8 8.42 TOPS, bf16 4.21 TFLOPS. TOPS = 2 x M x N x K / measured time. The code is not in this repository.

## 1. Results

| Mode | Best measured | Config | Tile per core step |
|---|---|---|---|
| int8 -> int32 exact sums (output written as bf16 after dequantisation) | **4.442 TOPS**, 3.777 us/step; repeat in a second run 4.438 (3.780) | split slab, memory-tile re-block, S=12 (K=1536 per slab), R=63 (M=4032) | 64x64x128 |
| same, K=1280 slab | 4.367 TOPS (3.842 us/step) | split slab, S=10, R=63 | 64x64x128 |
| int8 -> int8 (per-channel requant, exact int32 sums, bit-exact vs numpy) | **4.698 TOPS**, 3.571 us/step; repeat 4.686 | split slab, S=12, R=63 | 64x64x128 |
| bf16 (fp32 accumulate) | **1.95 TFLOPS** (46% of 4.21) | earlier design (before the split slab), J=20 | 64x64x64 |

- Targets: int8 -> int32 4.42 TOPS reached (4.442); int8 out 5.0 TOPS: MISS (4.698).
- 4.442 TOPS is 52.8% and 4.698 TOPS is 55.8% of the 8.42 peak (calc).
- Median of 21 launches after 5 warm-ups; noise about 0.5 to 1% inside a run, about 5% between runs of the first designs.
- Evidence for "exact": the int8 -> int32 path writes bf16, so it is checked through the bf16 output (cosine, 0.9998 element equality);
  the int8-out path is bit-exact against numpy, which is the stronger check of the exact int32 sums.
- All output tiles were compared with numpy: int8 -> bf16 cosine >= 0.999999 (bf16 equality 0.9998; the rest differ by one bf16 ulp
  at rounding ties); bf16 GEMM cosine >= 0.999999; int8-out bit-exact.
- The bf16 number was not re-measured after the int8 work. The bf16 path was not tuned beyond the first design and the
  launch-amortisation level.
- M=4032 is 63 row blocks of 64; the memory-tile lock value limits R to 63.
- 4096^3 and K > slab need split-K or streaming; they were not run as one problem.

## 2. Design

Weight-reuse GEMM, same on every column:
- The memory tile of a column holds one W slab per core (S steps of K=128 for int8 or K=64 for bf16) and replays it R times.
- A tiles are broadcast to the 4 cores of a column; each core owns 64 output channels.
- Per core and step: 8 KB of A and 8 KB of W for both dtypes, so at peak rate (2048 cycles) the two streams are balanced at
  4 B/cycle.
- The int8 kernel uses a dequantising epilogue (bf16 out) or a requant epilogue (int8 out, per-channel multiplier and shift);
  the epilogue runs once per output tile, that is once per S steps.
- One launch = J x R x S steps per core, J groups of 256 output channels per column.
- Kernel: mmul 4x8x8 (int8), 4x2 block, a 64x64 int32 sum buffer in L1 (16 KB) carried across the K steps.

## 3. Levers tried, with measured effect

us/step = time per core step. "Helped" and "no effect" are both listed.

| Lever | Result | Effect |
|---|---|---|
| Work per launch J, 1 -> 5 (int8) | 2.01 -> 3.85 TOPS; later J=20: 3.99, J=34: 4.03 | helped (largest early lever) |
| Several GEMMs in one launch | saves 0.2 ms per extra GEMM | at most 16% at J=1, 4% at J=5 |
| Replay count R, 6 vs 24 (int8) | 9.65 vs 4.36 us/step | helped; R=6/12/24/48: 5.48 / 4.64 / 4.27 / 3.99 |
| Slab length S, 4 / 10 / 12 (first design) | 8.26 / 4.36 / 4.85 us/step | S=10 best there; later S=12 with split slab was best |
| 12 -> 16 cores | linear per core | helped as expected |
| Per-block kernel call with constant K trip count (V1) | 3.15 vs 3.10 us in-core; 4.03 TOPS both | no effect |
| A broadcast to the 4 columns (one shim stream, four memory-tile destinations) | DDR 12.5 -> 6.5 GB/s; 4.03 TOPS unchanged | no speed effect; shows DDR is not the limit |
| 4x1 register blocking with two accumulator sets, pipelined across blocks | exact; core 3.07 vs 3.14 us/step (-2%); end to end 4.00 vs 3.94 TOPS | small; the compiler spills accumulators (9 accumulator registers; 74 stores per 2 blocks against 32 needed) |
| A tile without re-block DMA (timing only) | 4.13 vs 4.27 us/step | re-block costs 0.14 |
| Re-block moved from core S2MM BD to memory-tile MM2S BD | R=24: 4.196 vs 4.200 (none); R=63: 3.916 vs 4.011 | 0.095 us/step at R=63 |
| Longer R=63 (M=4032) with core re-block | 4.011 us/step (4.18 TOPS) vs 4.267 (3.93) at R=24 | helped (amortises the slab reload) |
| Split slab: two segments with tile-granular locks (48-BD limit respected, 12 or 24 per parity) | R=24 3.971; R=63 3.842 us/step | helped (removes most of the reload stall; about 0.08 us/step left) |
| S=12 (K=1536) with split slab | 3.777 us/step, 4.44 TOPS | helped; S=13 without split slab 3.787, S=12 without split slab 3.824 |
| Pipelined kernel with separated L1 banks | 3.852 / 3.863 vs 3.866 | no effect; pipelined int8-out kernel was worse (4.02 to 4.07 us/step) |
| Second shim channel for W | impossible: all 6 memory-tile S2MM channels are used; column 0 would still gate the array | not built |
| Hold the W slab double-buffered | 2 x 357 KB does not fit the 512 KB memory tile | not built |
| S-load / S-store ablations (two variants) | invalid: the compiler removed the kernel, and the fixed variant did not compile | no result. One valid ablation without the S load: 3.93 us/step (-0.34) |
| Taka-style carried-int8 variant | not built (not exact, not cheap) | not tried |

First int8 run of the first design: the epilogue was not linked, so the output was never written and all tiles mismatched;
those timings were discarded.

## 4. Comparison with Taka et al., arXiv 2512.13282

Reference: Taka et al., GEMM on Ryzen AI NPUs (arXiv 2512.13282). Page numbers are those of the paper.

What the paper reports on XDNA (Table 1 p7, single core; Table 2 p9, whole array; peak taken at 1 GHz, p8):

| Mode (Table 2, p9) | Array tile | Measured | Computed | Sweep max |
|---|---|---|---|---|
| int8 -> int8 | 112x112x112 | 6.52 TOPS (4032^3) | 6.80 | 6.76 (abstract) |
| int8 -> int16 | 96x112x96 | 5.85 | | |
| int8 -> int32 | 80x88x96 | 4.42 TOPS (4160x4224x4224), 146 MAC/cycle | 4.67 | 4.57 |
| bf16 | 96x56x96 | 3.12 TFLOPS | | 3.14 (abstract) |

Single core (Table 1, p7): int8-int8 64x232x64 233 MAC/cycle (91%); int8-int16 64x216x64 217.6; int8-int32 48x280x48 192.0; bf16
64x104x64 112.6.

Method (p3 to 5, p8): A and B double-buffered in L1, C single buffer kept in L1 across the K loop (zero once per reduction,
output DMA once), A broadcast along rows and B along columns of the array, the memory tile loads a contiguous k_mt (448 for
int8-int8), multi-dimensional DMA addressing instead of host pre-tiling, about 15 GB/s effective DDR.

Like-for-like:

| Mode | Ours | Published | Same as ours? |
|---|---|---|---|
| int8 -> int32 | 4.442 TOPS (K=1536 per slab) | 4.42 TOPS (Table 2, p9) | yes, same accumulator class (exact 32-bit sums carried across K) |
| int8 -> int8 | 4.698 TOPS (exact int32 sums, requant at the end) | 6.52 TOPS (Table 2, p9) | no, see below |
| bf16 | 1.95 TFLOPS (46% of peak) | 3.12 TFLOPS (Table 2, p9) | same mode; ours is the earlier design, not tuned further |

Why the int8 -> int8 headline is not comparable:
- The method text (p4) says the single-core kernel "loads previous partial results of mct x nct size, performs accumulation
  and stores the updated results back to the output tiles". The output tile has the output dtype. With an 8-bit output the
  carried partial sum is re-narrowed to 8 bit after every k_ct chunk. Accumulation inside one chunk is full width in the
  accumulator registers. This is a reading of the method text and of the vendor `npu1` int8 matmul example (mmul 4x8x8,
  4x2 blocking, C buffer in the output dtype), not of the authors' source code.
- Inference, not stated in the paper: a 112x112 output in a 61.3 KB L1 leaves one byte per C element, so the 6.52 TOPS row
  accumulates in 8 bits. A 112x112x112 tile with an int32 C needs 49 KB for C alone and does not fit with double-buffered A and W.
- The paper's in-core rate (233 MAC/cycle at K=232 per call) amortises the load and store of the carried sums over a longer K.
  With int32 sums and K=128 per call the same 4x8x8 kernel spends 71 of 199 cycles per 16x16 block on sum load and store.

Caveats on the like-for-like row:
- The paper's K is 4224 per output tile; ours is 1536 per slab (a longer slab amortises the epilogue). At the K=1280 slab the
  best is 4.367 TOPS, 1.2% below 4.42. So the int8 -> int32 match is a match of the number, not of the shape.
- Our int8 -> int32 row writes a bf16 dequantised output, not an int32 output (the sums are exact int32; the bytes written
  differ). DDR is not the limit here (10 to 12.5 GB/s used), so this is not expected to change the time, but it was not measured.
- Earlier in this work the figure was 4.03 TOPS (9% below 4.42); the DMA-side changes of section 3 closed that gap.

## 5. Bounds

In-core, int8 step 64x64x128 (repeat ladder in L1, no extra DMA):

| Kernel | k1 us/step | MAC/cycle | % of 256 |
|---|---|---|---|
| baseline | 3.10 to 3.14 | 164 | 64 |
| V1 per-block call | 3.15 | 163 | 64 |
| 4x1 pipelined | 3.07 | about 167 | 65 |

The epilogue k2dq (bf16 out) costs 2.0 to 2.2 us per 10 steps (0.21 to 0.28 us/step). Static analysis of the AIE2 schedule:
one 16x16 output block needs 128 MAC cycles for K=128 and about 87 cycles of fixed cost (32 serialised 256-bit accumulator loads,
32 to 36 stores, pipeline fill and drain). The step is bound by the int32 sum spill, not by the MACs. L1 (64 KB) cannot hold a
larger K per step: the A and W double buffers, the 16 KB int32 sum buffer, 8 KB output and the stack leave 5 KB.

First-design step decomposition (J=20, R=24, S=10, 4.27 us/step against 3.14 in-core):
- slab reload 0.4 to 0.55: 357 KB per column through one shim channel (wire time 89 us at 4 GB/s, measured 90 to 135 us per
  group); stalls the column because the slab buffer is single. Scales as 1/R.
- A re-block DMA 0.14.
- core and DMA overlap loss 0.2 to 0.3 (lock handshakes, L1 bank traffic; not separated).
- Not a factor: DDR bandwidth, launch cost (0.2 ms of 34 ms), kernel schedule (V1 equal).

Last design (3.777 us/step, int8 -> int32): k1 3.10 to 3.14 + epilogue about 0.25 (absent for int8-out) + remaining reload stall about
0.08 + an unexplained slope loss about 0.4 (not bank conflicts, not the pipelined kernel). These estimates add to about 0.07 us/step
more than the measured 3.777 - 3.12 = 0.66; they are rough, not an exact budget.

Bounds in TOPS:
- 4.42 TOPS needs 3.80 us/step.
- Removing the reload stall alone: 3.7 us/step = 4.5 TOPS; plus the re-block: 3.55 = 4.7 TOPS (first-design estimate; the
  split slab then took most of this).
- 5.0 TOPS needs 3.36 us/step, 0.25 over k1 alone. With the unexplained 0.4 and the epilogue it is not reachable while k1 runs at
  164 MAC/cycle. The paper's single core reaches 233 MAC/cycle at 64x232x64 (Table 1, p7).
- Exceeding 5 TOPS with exact int32 sums needs the accumulator in vector registers across K (a 64x64 int32 tile is 16 KB, far more
  than the registers hold) or a different tile shape.

## 6. Open

- Unexplained loss of about 0.4 us/step over in-core k1.
- A larger-K or larger-tile kernel (K=144, 32x64x224): fits only with a rewrite of the L1 map and the epilogue; estimated at most +5% / +12%.
- Three-segment split slab needs a channel and parity remap (estimated 0.03 us/step).
- Fewer live accumulators (2x2 blocking or manual register control) not tried.
- bf16 not re-measured after the int8 work; split-K or streaming for K beyond the slab (int8 K > 1536, bf16 K > 768) not
  measured; real model weights not used (random data).

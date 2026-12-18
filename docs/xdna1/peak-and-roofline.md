# XDNA1 peak numbers and GEMM roofline

Machine: one Ryzen 5 7640U laptop (Phoenix, `npu1`), 4 columns x 4 compute rows = 16 cores, NPU clock 1028 MHz
(driver default). The GEMM and attention outputs of the measured points were checked against a host (numpy) reference; timing-only runs
(ablations, empty-kernel ladders) and host-side times were not output-checked. The code of the
GEMM and attention experiments is not in this repository; the pages report what was measured.

## 1. Peak numbers

| Quantity | Value | Source |
|---|---|---|
| int8 x int8 MAC per cycle per core | 256 | AM020 "Functional Overview", Table 1 |
| bfloat16 MAC per cycle per core | 128 | same table |
| int16 x int8 / int16 x int16 MAC per cycle | 128 / 64 | same table |
| Core clock | 1028 MHz (driver default); AM020 "Performance" targets 1 GHz | AM020 Performance; driver clock report |
| Core DMA, shim DMA, stream | 32 bit per cycle = 4 B/cycle = 4.1 GB/s per channel at 1028 MHz | AM020 "AIE-ML Array Interface" |
| Core tile | 64 KB L1, 2 MM2S + 2 S2MM DMA channels | AM020 "AIE-ML Memory Module" |
| Core vector memory ports | 2 x 256-bit load + 1 x 256-bit store per cycle | AM020 "AIE-ML Interfaces" |
| Memory tile | 512 KB, 6 MM2S + 6 S2MM channels, about 30 GB/s each direction, 48 BDs, 5-D addressing | AM020 "AIE-ML Memory Tile Overview and Features" |
| Effective DDR | about 15 GB/s sustained (literature); 23 GB/s read, 17 GB/s write, 32 GB/s mixed measured on this board with 4 columns | Taka et al., arXiv 2512.13282; own probe |

AM020 is "Versal Adaptive SoC AIE-ML Architecture Manual" (https://docs.amd.com/r/en-US/am020-versal-aie-ml).

Peak = MAC per cycle x 2 x cores x 1.028 GHz:

| Cores | int8 | bf16 |
|---|---|---|
| 1 | 0.526 TOPS | 0.263 TFLOPS |
| 16 | **8.42 TOPS** | **4.21 TFLOPS** |
| 20 (5 columns) | 10.5 TOPS | 5.26 TFLOPS |

At 1.0 GHz the 16-core int8 peak is 8.19 TOPS (calc). Taka et al. (p8) take their peak at 1 GHz; this page uses 1028 MHz.

## 2. 16 cores or 20

- The Phoenix array is 4 rows x 5 columns. Four columns have shim tiles to main memory; the fifth must route through the shims
  of the other four (arXiv 2504.03083).
- mlir-aie: "The hidden zeroth-column of Phoenix NPUs is irregular and no longer exposed through MLIR-AIE"; `npu1` is
  4 columns (mlir-aie `docs/Devices.md`).
- The upstream kernel driver sets `.first_col = 1` for `npu1` and `max_tops = 2 * total_col`, so its 10 TOPS figure is the
  5-column (20-core) marketing number (Linux `npu1_regs.c`; amd/xdna-driver).
- This work uses 16 cores. The 20-core peak above is arithmetic, not a measurement. The fifth column was not enabled or tried.

## 3. Measured GEMM points (first design, 16 cores)

Design: [gemm.md](gemm.md) section 2. One launch, median of 20, warm-up 5. J = number of 256-channel output groups per launch
(work per launch), S = slab steps per output tile, R = row-block replays of the slab. int8 output is bf16 (dequantised); bf16
cosine against the reference >= 0.999998 on every tile.

| dtype | S | R | J | ms | TOPS | % of 16-core peak | us / step / core | DDR GB/s |
|---|---|---|---|---|---|---|---|---|
| int8 | 10 | 24 | 1 | 2.00 | 2.01 | 23.9 | 8.33 | 6.2 |
| int8 | 10 | 24 | 5 | 5.23 | **3.85** | **45.7** | 4.36 | 11.9 |
| int8 | 10 | 6 | 5 | 2.90 | 1.74 | 20.6 | 9.65 | 7.2 |
| int8 | 4 | 24 | 5 | 3.96 | 2.03 | 24.1 | 8.26 | 8.7 |
| int8 | 12 | 24 | 5 | 6.98 | 3.46 | 41.1 | 4.85 | 10.2 |
| bf16 | 10 | 24 | 1 | 2.05 | 0.98 | 23.4 | 8.53 | 6.1 |
| bf16 | 10 | 24 | 4 | 4.41 | **1.83** | **43.4** | 4.60 | 11.3 |
| bf16 | 10 | 6 | 4 | 3.03 | 0.66 | 15.8 | 12.63 | 5.5 |
| bf16 | 5 | 24 | 4 | 3.49 | 1.15 | 27.4 | 7.27 | 8.9 |

Later designs reach 4.44 TOPS (int8, exact int32 sums) and 4.70 TOPS (int8 out); see [gemm.md](gemm.md).

## 4. Model for the target shapes (first design, superseded in part)

Model: steps per core = ceil(M/64) x ceil(N/64) x ceil(K/Kstep) / 16, time = t0 + steps x s. The fit used two R=24, S=10 points
per dtype: int8 t0 1.19 ms, s 3.36 us/step; bf16 t0 1.26 ms, s 3.28 us/step (ideal 2.00 us). These are MODEL values, not
measurements. Rows marked split-K have a K that does not fit one memory-tile W slab (int8 K > 1536, bf16 K > 768); the
split-K or streaming step cost was not measured. DDR is the ideal one-pass volume (inputs in the input type, bf16 output).

| Shape (M x K x N) | dtype | TOPS | % of peak | steady-state % | DDR MB | ops/byte | basis |
|---|---|---|---|---|---|---|---|
| 4096 x 4096 x 4096 | int8 | 4.78 | 56.8 | 59.2 | 67.1 | 2048 | model, split-K |
| 4096 x 4096 x 4096 | bf16 | 2.50 | 59.3 | 60.7 | 100.7 | 1365 | model, split-K |
| 1500 x 1280 x 1280 | int8 | 2.23 | 26.5 | 57.8 | 7.4 | 664 | model, K fits |
| 1500 x 1280 x 1280 | bf16 | 1.52 | 36.2 | 59.2 | 11.0 | 449 | model, split-K |
| 1500 x 1280 x 3840 | int8 | 3.49 | 41.5 | 57.8 | 18.4 | 803 | model, K fits |
| 1500 x 1280 x 3840 | bf16 | 2.06 | 48.8 | 59.2 | 25.2 | 585 | model, split-K |
| 1500 x 1280 x 5120 | int8 | 3.76 | 44.6 | 57.8 | 23.8 | 825 | model, K fits |
| 1500 x 1280 x 5120 | bf16 | 2.15 | 51.1 | 59.2 | 32.3 | 609 | model, split-K |
| 1500 x 5120 x 1280 | int8 | 3.76 | 44.6 | 57.8 | 18.1 | 1088 | model, split-K |
| 1500 x 5120 x 1280 | bf16 | 2.15 | 51.1 | 59.2 | 32.3 | 609 | model, split-K |

The 1500 x 1280 x N rows are shapes of the Whisper-large encoder (hidden 1280, feed-forward 5120). Measured values for
these shapes (larger-tile design, M=1500 padded to 1536, useful ops only; random data): 1500x1280x1280 2.2 TOPS,
x3840 3.5, x5120 3.7, 1500x5120x1280 about 2.2 (4 split-K launches, host sum not counted).

![roofline](roofline.png)

Caption: the figure shows the first-design model of section 4 (fit line) with its measured points, and for reference the last
design (star, int8 -> int32 4.44 TOPS) and the published results. The 6.76 TOPS line is the int8-in / int8-out sweep maximum of Taka et al.;
it carries 8-bit partial sums (inferred from their method text) and is not comparable with exact int32 sums. The like-for-like published
row is int8 -> int32 at 4.42 TOPS (green). The bf16 line (3.14 TFLOPS) is the same mode as ours. The model is superseded in one respect: the
"fixed 1.2 ms per launch" in the fit was the whole J=1 launch. The fixed part is about 0.2 ms (host dispatch 0.05 to 0.1 ms,
runtime-sequence start 0.15 ms); the rest is 1.0 ms per J (time = 0.2 ms + 1.0 ms x J at J = 1, 5, 20, 34).
Several GEMMs in one launch save 0.2 ms each: at most 16% at J=1, 4% at J=5.

## 5. Roofline reading

- Arithmetic intensity is 450 to 2000 ops per byte on these shapes. Against a DDR roof of 15 GB/s x intensity (7 to 30 TOPS)
  this is above the core peak: the GEMMs are compute-bound, not DDR-bound. Measured DDR use is 10 to 12.5 GB/s.
- A single small launch (Whisper shapes) is launch-bound: the fixed cost is 54% of the modelled time at 1500x1280x1280 (model,
  with the 1.2 ms estimate that section 4 revises).
- Short replay (R=6) or short slab (S=4) loses the amortisation of the W slab fill and of the epilogue: 2x slower per step.
- Going from 12 to 16 cores is linear per core (about 0.24 TOPS per core).
- The limit of the engine is the core kernel and the per-step serial time, not DMA: see [gemm.md](gemm.md) section 5.

# XDNA1 peak numbers and GEMM roofline

Machine: one Ryzen 5 7640U laptop (Phoenix, `npu1`), 5 columns x 4 compute rows = 20 cores; the stock toolchain target uses 4 columns (physical columns 1 to 4) = 16 cores. NPU clock 1028 MHz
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

Measured on 20 cores: 5.549 TOPS int8 (52.7 % of the 20-core peak), see "Using column 0 (20 cores)" in section 2.

At 1.0 GHz the 16-core int8 peak is 8.19 TOPS (calc). Taka et al. (p8) take their peak at 1 GHz; this page uses 1028 MHz.

## 2. 16 cores or 20

- The Phoenix array is 4 rows x 5 columns. Four columns have shim tiles to main memory; the fifth must route through the shims
  of the other four (arXiv 2504.03083).
- mlir-aie: "The hidden zeroth-column of Phoenix NPUs is irregular and no longer exposed through MLIR-AIE"; `npu1` is
  4 columns (mlir-aie `docs/Devices.md`).
- The upstream kernel driver sets `.first_col = 1` for `npu1` and `max_tops = 2 * total_col`, so its 10 TOPS figure is the
  5-column (20-core) marketing number (Linux `npu1_regs.c`; amd/xdna-driver).
- The attention design and most in-model GEMM passes use 16 cores. Since `c26a`, the Whisper FC2 pass uses 20 cores
  ([../whisper-encoder.md](../whisper-encoder.md#fc2-on-20-cores-c26a)). The 20-core peak above is arithmetic. One stand-alone 20-core GEMM was
  built and measured with a locally patched toolchain; the single-core test of the fifth column is in the next subsection, the
  20-core GEMM in "Using column 0 (20 cores)" after it.

### 20 cores: what was tested

Device data read from the driver (query of the AIE metadata): 5 columns, 6 rows (4 core rows, 1 memory-tile row, 1 shim row), so 20
core tiles. Core tile: 2 DMA channels per direction, 16 locks. Memory tile: 6 channels per direction, 64 locks. Shim tile: 2
channels per direction, 16 locks.

- Driver: for a context of 5 columns the placement code forces the start column to 0 (the comment in the driver source reads
  "Force start from col 0"). A context of 4 columns starts at column 1 (measured: start column 1, width 4). So a 5-column context
  starting at column 0 is the only 5-wide placement, and the driver accepts it. The context width comes from the xclbin
  partition field `column_width`. The firmware accepted a 5-wide context in this one test; general acceptance was not checked.
- Test: a design with one core, in virtual column 0, fed by the shim tile and memory tile of virtual column 1 (the int8 GEMM design
  of [gemm.md](gemm.md) cut down to 1 core, K = 1280, 24 row blocks). The xclbin partition was patched to width 5 and the
  context created with start column 0. Output was compared with numpy per tile.

| Run | Context (start, width) | Core / shim + memory tile column | Bad tiles | Cosine min | Median time | Min time |
|---|---|---|---|---|---|---|
| 4-column control | 1, 4 | v0 / v0 | 0 of 1 | 0.9999986 | 1.0860 ms | 1.0704 ms |
| 4-column, core fed from the neighbour column | 1, 4 | v0 / v1 | 0 of 1 | 0.9999986 | 1.0871 ms | 1.0737 ms |
| 5-column context, patched | 0, 5 | v0 (physical column 0) / v1 | 0 of 1 | 0.9999986 | 1.0907 ms | 1.0839 ms |

- A core in column 0 ran correctly in a 5-column context. The time was 1.091 ms against 1.086 ms for the 4-column control (+0.3 %,
  noise). Routing the data through the neighbour column cost nothing measurable at this size. "v0" and "v1" are the virtual columns of the design. The physical column of the core was
  inferred (start column 0 and relative addressing in the configuration data), not probed directly.
- Per core: 0.232 TOPS int8, 44 % of the 0.526 TOPS one-core peak.
- The stock mlir-aie 1.5.0 `npu1` device model has 4 columns (the checker rejects column index 4), and its
  only 5-column model is for the newer AIE2P architecture. A dry compile of the 1-core design for that model gave configuration
  data identical to `npu1` apart from the core program, and an instruction stream that differs in a header byte (device generation
  3 to 4), the column count (4 to 5) and one field in 2 buffer-descriptor words. That dry compile was not run on hardware; the
  patched `npu1` model of the next subsection was.
- Upper bound at that point: 12 to 16 cores scaled linearly in the GEMM measurements (section 5), so 20 cores of the same design
  would give at most 20/16 = 1.25x. The next subsection measures 1.249x.
- A 5-column context uses all 5 columns. No other context (for example a decoder) can run next to it in space, only in turn.

### Using column 0 (20 cores)

The stock `npu1` target model of the toolchain is 4 columns, so a design cannot name column 0 or a fifth column. A local change
to the toolchain lifts this; it is not an upstream feature and not part of this repository.

- Change: in mlir-aie, `lib/Dialect/AIE/IR/AIEDialect.cpp`, the static model `NPUmodel4col(4)` (a virtualised `npu1` target
  model of 4 columns) is built with 5 columns instead. With `columns() = 5` the verifier accepts tiles in column index 4, and
  design column 0 is physical column 0 in a partition of width 5 starting at column 0. The stock checker rejected `aie.tile(4,2)`
  with "column index (4) must be less than the number of columns in the device (4)"; with the change it accepted `aie.tile(4,x)`,
  `aie.shim_tile(0,0)`, `aie.tile(0,2)` and a flow between them under `aie.device(npu1)`. The experiment applied the same change as a
  binary patch of private copies of the three tools (one constant load re-pointed); a source rebuild is the expected equivalent but was not tried.
- Packaging: the patched `aiecc` wrote an empty start-column list in the xclbin partition, so the list was rewritten to `[0]` after
  the build (partition `column_width` 5, start column 0). The driver then created a context with start column 0 and 5 columns.
- Column 0 of this device, as measured: its core tile works and its memory tile works as buffer and router when fed from other
  columns (probe pa and design g5f). The one probe that used the shim DMA of column 0 (pb) hung.

| Probe | Design | Result |
|---|---|---|
| pa | core and memory tile of column 0, fed by the shim of column 1 | correct (0 of 1 tiles bad, cosine min 0.9999986), 1.092 ms, 1.086 ms for the 4-column control |
| pb | the same, with the shim of column 0 as well | hang: the wait on the command timed out after 8 s |
| g4f | GEMM, columns 1 to 4, 16 cores (control) | correct on all 160 tiles, 4.456 TOPS (best 4.472) |
| g5f | GEMM, columns 0 to 4, 20 cores, shim of column 0 unused | correct on all 200 tiles, 5.549 TOPS (best 5.568) |

- **Do not use the shim DMA of column 0.** The pb probe hung. The device recovered by itself after waiting about 90 s, without a
  reboot or a driver reload, and a core test passed afterwards; this is not something to rely on. The toolchain runtime source
  (`AIERT.cpp`) treats the first column of the device as having no shim tile, which is the probable cause; that was not
  confirmed. A design with five independent columns, each with its own shim, was therefore not run.
- Layout g5f: the shim of column 2 reads the A operand once and multicasts it to the 5 memory tiles. The W and output streams
  of the column-0 cores go through the shim of column 1 (its second channel pair). The N dimension is split over the columns.
  The reason for the shared stream: a shim has 2 MM2S and 2 S2MM channels, and all 6 S2MM channels of each memory tile are in use.
- Sizes as for the 4.442 TOPS point (E2c in [gemm.md](gemm.md)): M = 4032, K = 1536 per W slab (12 steps), N = 64 per core with
  10 groups. Check: cosine >= 0.9999 and bf16 equality against the exact int32 sums scaled, per tile, on all tiles including the
  column-0 ones (bf16-equal share at least 0.9997 in both designs).
- Same window, one process, median of 21 runs:

| Design | Cores | Time per launch | TOPS | % of peak | us / step |
|---|---|---|---|---|---|
| g4f (control) | 16 | 28.462 ms | 4.456 | 52.9 | 3.765 |
| g5f | 20 | 28.570 ms | 5.549 | 52.7 | 3.779 |

- Speed-up g5f over g4f, the same-window 16-core control: 1.245 (ideal 1.25). Over the earlier 4.442 TOPS E2c point: 1.249. So the scaling from 16 to 20 cores is close
  to linear. The 20-core design keeps the same fraction of peak (about 53 %) as the 16-core one, so the time per step (about 3.8 us, the same in both)
  limits it, not the fifth column. DDR traffic was 186.6 MB per run (6.5 GB/s).
- Limits: one machine, one run of g5f (no run-to-run spread beyond the 21 runs in the process); the check is the E2c method
  (cosine plus bf16 equality), not a raw int32 read-out; the shim of column 0 and the independent-column layout were not tested.
- The in-model passes of the Whisper encoder ([end-to-end.md](end-to-end.md)) do not use 20 cores yet: they are data-movement
  bound and were not reworked for 5 columns. The 20-core figure is a stand-alone GEMM, not an encoder time.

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
- Going from 16 to 20 cores (column 0 used, shim of column 0 not) is close to linear in the later design: 4.456 to 5.549 TOPS, x1.245 in one window.
- The limit of the engine is the core kernel and the per-step serial time, not DMA: see [gemm.md](gemm.md) section 5.

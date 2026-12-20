# Benchmarks and measured numbers

All numbers below come from the verified machine unless stated otherwise:
one Ryzen 5 7640U laptop, Linux 7.0, `amdxdna` driver, XRT 2.25, default power mode,
NPU clock 1028 MHz, batch size 1.

Source data for all plots lives in [img/figures.json](img/figures.json).
Regenerate charts with `python docs/img/make_figures.py`.

## Load spreading summary

| Workload | Metric | CPU baseline | NPU offload | Notes |
|---|---|---|---|---|
| Whisper-large encoder (per 30 s window) | Host CPU time | ~13 CPU-s | 0.1655 CPU-s | Live artifact `c26a` (~98.7 % freed) |
| Whisper-large encoder (per 30 s window) | Wall time | 3.5 s | 2.256 s | Live artifact `c26a` |
| Whisper-large encoder (while encoding) | Package power | not measured | 13.67 / 14.08 W (31.42 J per window) | Live artifact `c26a`, 53-window encode loop, 2 runs |
| Whisper-large encoder (while encoding) | Package power | 43.1 W | 18.7 W | Older test, 2026-12-16, bf16 NPU encoder (not the int8 chain) |
| Document pipeline (per page, 100 pages) | Wall time | 1.284 s | 0.852 s | -33.7 %; earlier 229 ms backbone build |
| Document pipeline (per page, 100 pages) | Host CPU time | 5.11 CPU-s | 2.29 CPU-s | -54.2 % as reported; earlier 229 ms backbone build |
| OCR recognition (4 pages, 4 runs) | Wall time | 924 to 2009 ms | 868 to 1846 ms | NPU/CPU ratio 0.71 to 1.14; 13 conv segments off CPU |

## iGPU LLM coexistence (older bf16-era test)

Token generation speed of a local LLM on the iGPU while Whisper runs alongside it:

| Run | iGPU LLM decode speed (t/s) |
|---|---|
| LLM alone | 13.7 |
| LLM + Whisper on CPU | 11.9 |
| LLM + Whisper on NPU | 11.5 |

In this older bf16-era test, the NPU run is slightly slower than the CPU run
(11.5 vs 11.9 t/s) because the NPU and iGPU share system memory bandwidth.

Newer test with `c26a` (Qwen3.5-2B Q4_K_XL on the iGPU, Vulkan, `llama-bench` tg128, 10 runs per segment):

| Run | iGPU LLM decode speed (t/s) |
|---|---|
| LLM alone | 49.29 to 49.42 |
| LLM + Whisper `c26a` on NPU, encoder loop at full rate | 44.48 (`c25a` in the same test: 44.74) |
| LLM + Whisper `c26a` on NPU, encoder loop paced (same work as `c25a`) | 45.18 (`c25a`: 45.00) |

At full rate the `c26a` loop encodes 17 windows per 29 s segment instead of 16, so it does more work in the same time.

## NPU service mixed queue (`c27a`)

![NPU service c27a vs c26a: total wall time, host CPU time and package energy of one mixed queue](img/mixed-queue.png)

*The NPU service on the verified machine (not part of this repo) runs layout, OCR and Whisper. Since `c27a`, it keeps the OCR
context loaded between pages (before: one load and one release per OCR page). One mixed queue of 53 Whisper windows, 39 layout
pages and 20 OCR pages (mean of 2 runs per arm, 2026-12-20): total wall time 138.3 to 132.5 s, host CPU 18.75 to 12.82 CPU-s,
package energy 2079 to 1880 J. Outputs are identical (Whisper 53/53, layout and OCR 59/59). The encoder artifact is `c26a` in
both arms.*

## Whisper bf16 vs int8 re-test (2026-12-20)

![Whisper encoder bf16 vs int8 on the NPU: wall time, host CPU, energy and CER per 30 s window](img/bf16-vs-int8.png)

*Re-test of the bf16 NPU encoder with the live `c27a` service. The bf16 encoder uses 5 contexts; the live int8 encoder is the
`c26a` artifact. 53 windows of 30 s, mean of 2 runs per arm.*

| Per 30 s window | int8 (live `c26a`) | bf16 (5 contexts) |
|---|---|---|
| Wall time | 2.258 s | 4.261 s |
| Host CPU | 0.168 CPU-s | 0.709 CPU-s |
| Package energy | 31.7 J | 75.2 J |
| CER (53 windows, paired) | 0.97 % | 0.91 % |

- The CER difference (int8 - bf16) is +0.06 pp, CI95 [-0.32, +0.47] pp. The interval includes 0, so bf16 gives no clear quality gain.
- In one mixed queue (53 Whisper windows, 39 layout pages, 20 OCR pages), bf16 keeps the NPU busy 242.7 s instead of 130.7 s.
  Host CPU is 47.1 instead of 12.7 CPU-s, and energy is 4165 instead of 1860 J. Layout and OCR pages wait about 1.8x longer.
- Feasibility for other models: a full bf16 model runs on XDNA1 with the quality of the reference (Whisper-large
  encoder: same CER as int8; Qwen3-Embedding-0.6B: cosine min 0.9975). Use bf16 when an int8 build fails your quality
  check (int8 Qwen3-Embedding: cosine min 0.982 to 0.985). Expect about 1.9x the wall time, 4.2x the host CPU and 2.4x
  the energy of a tuned int8 chain on this machine.
- Decision for this machine: int8 stays the live encoder. The bf16 encoder is only the fallback for a non-finite int8 output (0 uses since 2026-12-18).
- Checks: 53/53 windows OK in every valid arm. The int8 output is bit-identical to `c26a` (53/53). dmesg shows 0 `-19` errors.
  The service socket was active again after the run.
- Known limit: a bf16 run with 2 contexts (the fallback setup) was stopped at window 13 by the 5 GiB memory limit of its
  container (`-12` out-of-memory). That arm is not counted.

### Qwen3-Embedding-0.6B: NPU vs iGPU (2026-12-20)

| Batch | NPU wall | iGPU wall | NPU host CPU | iGPU host CPU | NPU energy | iGPU energy |
|---|---|---|---|---|---|---|
| 8 texts | 1.70 s | 0.50 s | 1.91 CPU-s | 0.12 CPU-s | 52.9 J | 20.0 J |
| 32 texts | 7.52 s | 2.07 s | 8.89 CPU-s | 0.51 CPU-s | 231.7 J | 85.4 J |

- Output quality is the same: cosine vs the live embeddings min 0.9975, mean 0.9994 (330 texts).
- The NPU path is 3.4 to 3.6x slower and uses 15 to 17x the host CPU. It does not move load off the CPU, so the embedding stays on the iGPU.

## ResNet-50vd layout backbone

Model: `docling-project/docling-layout-heron`, 640x640 page, bf16, whole graph = 1 run,
290 passes (production graph `bb640__dl`, 2026-12-17):

| Metric | Value |
|---|---|
| Backbone on NPU | 116.0 ms/page (previous engine version: 133.6 ms) |
| Of which compute / fixed per-pass cost | about 80 ms / about 33 ms (290 passes x 0.115 ms) |
| Work | 70.6 GFLOP/page, about 609 GFLOP/s sustained |
| Boxes vs the CPU reference, 100 pages | 98.53 % agree (same label, IoU >= 0.9), one lost box accepted |
| bf16 NPU vs fp32 CPU | 98.65 % agree; vs bf16 CPU 98.13 % |

![Backbone time per page: previous engine 133.6 ms, current 116.0 ms split into compute and fixed pass cost](img/backbone-time.png)

*Current engine runs the backbone in 116.0 ms/page (290 passes); split values are approximate.*

### Server check

Run with `python -m server --backend npu` in the container of [toolchain.md](toolchain.md),
using an xclbin built from a clean clone with the public image (23 pages of 17 PDFs, 2026-12-17):

- NPU time per page: 116.6 ms (median).
- All 286 boxes of the CPU backend found again (same label, IoU >= 0.9).
- Whole request: about 0.5 s with 4 CPU threads on a machine that was not idle. The encoder and
  decoder run on the CPU and are the larger part.
- CPU-only smoke test: about 0.7 s for the model on a 7640U CPU.

## OCR (PP-OCRv6 small)

Measured on 5 pages of 4 PDFs rendered at 150 dpi, server in a container with 4 CPUs,
4 threads, median of 3 requests, 2026-12-17. Recognition artifacts built with `tools/build_ocr.py`;
the lab-built artifacts gave the same texts and the same range of times (4 runs in all).

| Metric | CPU recognition | NPU recognition |
|---|---|---|
| Recognition time per page (4 pages that the NPU takes) | 924 to 2009 ms | 868 to 1846 ms; NPU / CPU time 0.71 to 1.14 in 4 runs, no clear gain |
| Time in NPU runs per page | - | 454 to 712 ms |
| Characters vs the CPU text | - | mean 0.08 % wrong (0, 0, 0.04, 0.28 %), the 5th page is too small for the NPU and ran on the CPU (same text) |
| Contexts (layout NPU + OCR NPU in one server) | - | 2 of 6; all requests of both routes answered, no kernel error |

Method notes:

- The wall time was measured on a machine that was not idle (other jobs ran), so the ratio moves
  by about 0.2 between runs. NPU recognition is not reliably faster in wall time here.
- What it does is take the 13 big conv segments off the CPU.
- Detection (about 240 to 290 ms per page) always runs on the CPU.
- Pages below `MIN_Q` (a small page, here 929 characters) are recognized on the CPU because the
  NPU has a fixed cost per page.
- CER compares the NPU text with the CPU text of the same server, not with the true text.
- Five pages of four PDFs are a small test.

## Whole document pipeline (100 pages)

Docling layout inside a PDF-to-markdown service, 100 pages. Measured with an earlier engine version
at 229 ms backbone, not re-measured with the 116 ms one (2026-12-16/17):

| Metric | CPU only | NPU backbone | Change |
|---|---|---|---|
| Wall s/page | 1.284 | 0.852 | -33.7 % |
| CPU-seconds/page | 5.11 | 2.29 | -54.2 % |

The point of the NPU here is to free CPU time: the backbone costs about 2.0 CPU-s/page on the CPU
and close to none on the NPU.

## GEMM ceilings and engine blocks

Measured microbenchmarks with data in L1 (NPU clock 1028 MHz, 2026-12-16/17):

| dtype | GEMM peak | with weights reused | Package power |
|---|---|---|---|
| bf16 | 1612 GFLOPS | 1288 GFLOPS | 13.2 W |
| int8 | 5100 GOPS | 4222 GOPS | 13.5 W |

- int8 is 3.3x faster than bf16 at about the same power.
- Engine blocks: ResNet stage-3 bf16 block 1098 GFLOPS (68 % of the bf16 ceiling).
- Stage-3 int8 bottleneck block: 1.677 ms, 2126 GOPS (41.7 %), bit-exact against the CPU model.

![GEMM ceilings and engine blocks, bf16 in GFLOPS and int8 in GOPS](img/gemm-ceilings.png)

*GEMM peak ceilings vs measured engine blocks; int8 has no whole-backbone run yet.*

### int8 backbone status

The int8 conv path exists and is bit-exact per block. A whole-backbone int8 run on the NPU has not
been done. int8 accuracy for the backbone is simulated on the CPU only (weights int8, activations
bf16 in the first two stages: 98.2 % agreement with bf16). v0.1 therefore serves bf16.

## Large-GEMM, attention, and roofline notes

Measurements on the same machine:

- int8 large GEMM: 4.44 TOPS with int32 sums and bf16 output; 4.70 TOPS with int8 out.
- bf16 large GEMM: 1.95 TFLOPS (from an earlier design, not re-measured).
- Fused attention: 11.0 ms per Whisper-large encoder layer on random data (12.53 ms before E3d).
- Whisper-large encoder end to end: 2.256 s per 30 s window with `c26a` (2.40 s with `c23a`/`c23b`,
  2.69 s with `c20f`, 3.20 s before the data-movement rework of the GEMM passes).
  See [whisper-encoder.md](whisper-encoder.md) and
  [../examples/whisper-encoder/README.md](../examples/whisper-encoder/README.md).
- Stand-alone int8 GEMM on all 20 cores (column 0 included, with a locally patched toolchain;
  shim DMA of column 0 avoided because the one probe that used it hung): 5.55 TOPS, 1.245x a
  16-core run in the same test session. Since `c26a`, the encoder FC2 pass runs on 20 cores (column 0 included):
  705 to 585 ms per window. Its lab scripts are in
  [../examples/whisper-encoder/c26a/](../examples/whisper-encoder/c26a/); the stand-alone GEMM probe code is not in this repo.

For peaks, rooflines, levers, and bounds see [xdna1/README.md](xdna1/README.md) and
[xdna1/peak-and-roofline.md](xdna1/peak-and-roofline.md).

## NPU array schematic

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design.

![NPU columns: each of the 4 columns has a shim tile, a 512 KB memory tile and 4 cores, fed from DDR](img/npu-columns.png)

*Schematic of the 4-column XDNA1 array as used by the engine; not to scale.*

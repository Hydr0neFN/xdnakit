# XDNA1 performance notes

Measured on one Ryzen 5 7640U laptop (Phoenix, `npu1`, 16 cores in 4 columns, NPU clock 1028 MHz). Numbers come from
measurement reports of a research workspace; the GEMM and attention experiment code is not in this repository, so these pages
describe results, designs and limits, not a reproducible build. GEMM and attention outputs were checked against a host reference in the runs that produce output. Timing-only runs (skipped-part
ablations, empty-kernel and repeat ladders), single-column timings and host-side times were not output-checked. Tables say MODEL or calc where a value is not measured. Nothing here is a claim about other machines.

| Page | Content |
|---|---|
| [peak-and-roofline.md](peak-and-roofline.md) | Peak numbers with AM020 sources, 16 versus 20 cores, measured points, roofline model |
| [gemm.md](gemm.md) | int8 -> int32 sums 4.44 TOPS, int8 out 4.70 TOPS, bf16 1.95 TFLOPS (earlier design); levers tried, comparison with Taka et al. (arXiv 2512.13282), bounds |
| [attention.md](attention.md) | Fused flash attention, 20 heads, 16.12 ms per layer (48.9 ms before); design, lazy rescale, memory-tile K/V replay, bounds |
| [dma-rules.md](dma-rules.md) | BD, lock and memory-tile limits met in these designs (hang rules: [../dma-rules.md](../dma-rules.md)) |

Summary against the 16-core peak (8.42 TOPS int8, 4.21 TFLOPS bf16):

| Item | Result | Published (Taka et al., Table 2 p9) |
|---|---|---|
| int8 -> int32 sums, bf16 output, K=1536 per slab | 4.44 TOPS (4.37 at a K=1280 slab) | 4.42 TOPS, int32 output, K=4224 (same accumulator class; shapes differ) |
| int8 -> int8, exact int32 sums | 4.70 TOPS | 6.52 TOPS (8-bit carried partial sums, inferred from the method text p4; not comparable) |
| bf16 | 1.95 TFLOPS (earlier design, not re-measured) | 3.12 TFLOPS |
| attention, Whisper-large encoder layer, bf16 | 16.12 ms per layer, 0.715 TFLOPS | none for this shape |

Status: v0.1 notes. Single machine, random test data, no real-model accuracy test of the GEMM or attention kernels. Targets that were
not reached are marked MISS in the pages (int8-out 5.0 TOPS, attention 15 ms).

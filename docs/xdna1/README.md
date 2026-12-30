# XDNA1 performance notes

Measured on one Ryzen 5 7640U laptop (Phoenix, `npu1`, NPU clock 1028 MHz). The array has 20 cores in 5 columns; the stock toolchain target uses 16 cores in physical columns 1 to 4. Numbers come from
measurement reports of a research workspace; the GEMM and attention experiment code is not in this repository, so these pages
describe results, designs and limits, not a reproducible build. GEMM and attention outputs were checked against a host reference in the runs that produce output. Timing-only runs (skipped-part
ablations, empty-kernel and repeat ladders), single-column timings and host-side times were not output-checked. Tables say MODEL or calc where a value is not measured. Nothing here is a claim about other machines.

| Page | Content |
|---|---|
| [peak-and-roofline.md](peak-and-roofline.md) | Peak numbers with AM020 sources, 16 versus 20 cores (a 5-column context with a patched toolchain: 5.55 TOPS on 20 cores, the one probe that used the column-0 shim DMA hung), measured points, roofline model |
| [gemm.md](gemm.md) | int8 -> int32 sums 4.44 TOPS, int8 out 4.70 TOPS, bf16 1.95 TFLOPS (earlier design); levers tried, comparison with Taka et al. (arXiv 2512.13282), bounds |
| [attention.md](attention.md) | Fused flash attention, 20 heads, 11.0 ms per layer on random data, 11.9 to 12.1 ms median on real activations (12.53 ms with E3c, 16.12 ms before, 48.9 ms unfused); design, lazy rescale, memory-tile K/V replay, E3c softmax levers, E3d grouped-B mmul, real activations, compute-bound ablation |
| [end-to-end.md](end-to-end.md) | Whisper-large encoder on the NPU with the int8 GEMM and fused attention: 4.534 s (mean) to 2.90 s (median) per 30 s window (v4a; the example library `c23b` reaches 2.40 s, the live artifact `c26a` 2.26 s), host CPU 1.02 s to 0.62 s per request, data-movement accounting of the in-model GEMM passes (A-traffic bound; E2c-structure passes 1.7x to 2.8x, FC2 attempt and why it was not adopted), quality gate (CER against the bf16 path) |
| [dma-rules.md](dma-rules.md) | BD, lock and memory-tile limits met in these designs (hang rules: [../dma-rules.md](../dma-rules.md)) |
| [c45b-and-v020-plan.md](c45b-and-v020-plan.md) | Whisper encoder `c39a`–`c45b` measured evolution (`1.012 s/win` idle at `c41a`, `21.2 ms/layer` at `c45b`), `v5w5` layout update, and v0.2.0 targets |
| [../../examples/qwen3-embedding/README.md](../../examples/qwen3-embedding/README.md) | Qwen3-Embedding-0.6B (bf16) text embeddings on the NPU (preliminary numbers) |

Summary against the 16-core peak (8.42 TOPS int8, 4.21 TFLOPS bf16); the 20-core row uses the 20-core peak (10.5 TOPS):

| Item | Result | Published (Taka et al., Table 2 p9) |
|---|---|---|
| int8 -> int32 sums, bf16 output, K=1536 per slab | 4.44 TOPS (4.37 at a K=1280 slab) | 4.42 TOPS, int32 output, K=4224 (same accumulator class; shapes differ) |
| int8 -> int32 sums, same shape, 20 cores (5 columns, patched toolchain, shim of column 0 unused) | 5.55 TOPS, 1.245x the same-window 16-core control; since `c26a` the encoder FC2 pass uses 20 cores | none |
| int8 -> int8, exact int32 sums | 4.70 TOPS | 6.52 TOPS (8-bit carried partial sums, inferred from the method text p4; not comparable) |
| bf16 | 1.95 TFLOPS (earlier design, not re-measured) | 3.12 TFLOPS |
| attention, Whisper-large encoder layer, bf16 | 11.02 ms per layer (random data; 11.9 to 12.1 ms median on real activations), 1.045 TFLOPS (calc, random data); 12.53 ms with E3c; 16.12 ms, 0.715 TFLOPS before E3c | none for this shape |
| Whisper-large encoder, int8 GEMM + fused attention, per 30 s window | 2.90 s median in the v4a state of these pages (3.26 s with E3c and the earlier GEMM passes; bf16 path 4.534 s mean); host CPU 0.62 s per request (1.02 s). Later artifacts of [examples/whisper-encoder](../../examples/whisper-encoder/README.md): 2.40 s per window, 0.40 CPU-s | none |

Status: v0.1 notes. Single machine. The GEMM and attention kernels were measured on random data; the attention kernel (E3c) was also
checked on real activations of 3 layers, and the whole encoder was checked by text error rate: E3b on 153 windows of read speech
(Mandarin and English), E3c on 53 windows (CI [-0.47, +0.12] pp; the E3d and E2c-structure encoder outputs are bit-identical to E3c on 53 windows, so that result carries over); first 30 s chunks only; [end-to-end.md](end-to-end.md) lists the limits). Targets that were not reached are marked
MISS in the pages (int8-out 5.0 TOPS, attention 12 ms with E3c and 10 ms with E3d; the earlier 15 ms target was missed by E3b and reached by E3c; encoder 2.8 s missed at 2.90 s (later reached: 2.40 s with the example artifacts), FC2 on the E2c structure missed its speed target and failed the text-error gate).

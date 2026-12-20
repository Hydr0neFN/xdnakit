# History: older tests and superseded numbers

This page keeps measurements that newer tests replaced. The numbers are true for their date and build.
Current numbers: [benchmarks.md](benchmarks.md) and [whisper-encoder.md](whisper-encoder.md).
Machine for all rows: one Ryzen 5 7640U laptop, XDNA1 (`npu1`).

## iGPU LLM next to Whisper, bf16-era test (before 2026-12-19)

Moved from the README and from benchmarks.md on 2026-12-20. This test used the bf16-era NPU encoder, not the int8 chain.
It was added to the repo on 2026-12-19; the exact run date is not recorded.

![Older bf16-era test: iGPU LLM decode speed alone and next to the Whisper encoder on CPU or NPU](img/llm-coexist.png)

| Run | iGPU LLM decode speed (t/s) |
|---|---|
| LLM alone | 13.7 |
| LLM + Whisper on CPU | 11.9 |
| LLM + Whisper on NPU | 11.5 |

In this test, the NPU run is slightly slower than the CPU run (11.5 vs 11.9 t/s) because the NPU and iGPU share system
memory bandwidth. The table shows LLM speed only; it does not show the Whisper output or the host CPU that each arm used.
The newer test with the int8 encoder `c26a` is in [benchmarks.md](benchmarks.md#igpu-llm-next-to-the-npu-whisper-encoder-c26a).

## Package power, CPU encoder vs bf16 NPU encoder (2026-12-16)

Moved from the README and from the load-spreading summary of benchmarks.md on 2026-12-20.

| Whisper-large encoder, while encoding | CPU encoder | NPU encoder (bf16, not the int8 chain) |
|---|---|---|
| Package power | 43.1 W | 18.7 W |

The int8 chain (`c26a`) draws 13.67 / 14.08 W package (31.42 J per window, 2 runs). No CPU arm was measured with that method,
so no current CPU and NPU power pair exists. Until 2026-12-20, `whisper-cpu-vs-npu.png` showed this pair as its power panel.

## Whisper encoder step history in the README (until 2026-12-20)

The README showed the step chart `c20f` to `c26a` and the output change of `c24a`. Both now live in
[whisper-encoder.md](whisper-encoder.md#step-history-and-measurements) and
[../examples/whisper-encoder/README.md](../examples/whisper-encoder/README.md#step-history):

- Wall time per 30 s window: 2.69 s (`c20f`) to 2.26 s (`c26a`). Host CPU: 0.61 to 0.17 CPU-s per window (`c22a` has no value).
- `c20f` to `c23b` and `c24a` to `c26a` are bit-identical step to step (53 of 53 windows).
- `c24a` changes the output (convolution stem on the NPU in bf16): 0 of 53 windows bit-identical to `c23b`, character error
  rate 0.74 % to 0.97 % (+0.23 percentage points, limit +0.3).

## NPU service mixed queue in the README (until 2026-12-20)

The README "Who runs what" section quoted the `c27a` mixed-queue result. It now lives only in
[benchmarks.md](benchmarks.md#npu-service-mixed-queue-c27a): one queue of 53 Whisper windows, 39 layout pages and 20 OCR pages
takes 132.5 instead of 138.3 s, 12.82 instead of 18.75 host CPU-s, and 1880 instead of 2079 J (2026-12-20).

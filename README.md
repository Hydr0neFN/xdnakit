# xdnakit

xdnakit moves ML work off the host CPU and iGPU onto the idle XDNA1 NPU. Speed and power savings come second.

Unofficial project, not affiliated with or endorsed by AMD. Status: v0.1, verified on one machine.

![Before and after load spreading across CPU, iGPU, and NPU](docs/img/load-spreading.png)

*Three ML workloads move off the host CPU to the NPU. Whisper (live `c26a`) uses 0.17 instead of ~13 host CPU-s per window, and the package draws 13.7 to 14.1 W while it encodes. Documents use the earlier 229 ms build.*

## Who runs what

![Workload placement across Host CPU, iGPU, and the XDNA1 NPU service](docs/img/who-runs-what.png)

One NPU service on the verified machine (not part of this repo) runs all three models. Live version `c27a`, Whisper encoder artifact `c26a`.
Since `c27a`, the service keeps the OCR context loaded between pages.
One mixed queue (53 Whisper windows, 39 layout pages, 20 OCR pages) then takes 132.5 instead of 138.3 s, 12.82 instead of 18.75 host CPU-s, and 1880 instead of 2079 J. The outputs are identical.
Chart: [docs/benchmarks.md](docs/benchmarks.md#npu-service-mixed-queue-c27a).

| NPU program in the service | Hardware contexts | When loaded |
|---|---|---|
| Layout backbone | 1 | at service start; stays loaded |
| Whisper int8 chain (contexts A, X, E3f) | 3 | at service start; stays loaded |
| OCR recognition | 1 | at the first OCR page; stays loaded (`c27a`). Released after 60 s with no OCR page, or before a bf16 fallback run |
| Whisper bf16 fallback | 0 (up to 2) | only on demand, when the int8 chain gives a non-finite output |
| Total | 5 in steady state, at most 6 | the device limit is 6 |

## Offload scorecard

![Host CPU-seconds freed per unit of work for Whisper and documents](docs/img/offload-scorecard.png)

*Two linear panels start at zero, so 0.17 CPU-s stays visible. Whisper (`c26a`) frees ~98.7 % of host CPU-s per window. Documents free 54.2 % per page (earlier 229 ms build). OCR wall time is about equal.*

## Workloads

### Documents (layout)

One static xclbin runs the ResNet-50vd backbone of `docling-project/docling-layout-heron` on the NPU (290 passes, 1 host call, 116.0 ms/page on current engine).
The encoder, decoder, stem `im2col`, and bf16 packing stay on the CPU.
Full accuracy, server check, and GEMM ceiling tables live in [docs/benchmarks.md](docs/benchmarks.md).

![Document pipeline wall time and host CPU-seconds per page](docs/img/pipeline-cpu-vs-npu.png)

*NPU backbone cuts wall time from 1.284 to 0.852 s/page and host CPU from 5.11 to 2.29 CPU-s/page; measured with the earlier 229 ms backbone build (100 pages).*

### OCR

PP-OCRv6 small runs text detection on the CPU (240 to 290 ms/page) and moves 13 flat 1x1 conv segments of text recognition to the NPU.
Small pages below `MIN_Q` run fully on the CPU.
Full breakdown and character-error notes live in [docs/benchmarks.md](docs/benchmarks.md).

![OCR recognition time ranges per page on CPU and NPU](docs/img/ocr-ranges.png)

*NPU recognition (868 to 1846 ms/page) matches CPU wall time (924 to 2009 ms/page, ratio 0.71 to 1.14, 4 pages, 4 runs) while freeing CPU for 13 conv segments.*

### Whisper-large encoder

Runs the 32-layer int8 Whisper-large encoder (Breeze-ASR-25) on the NPU. Since `c24a`, the convolution stem also runs on the NPU (bf16). The host makes the log-mel input, and the decoder stays on the CPU.
Live artifact `c26a` uses 0.17 host CPU-s and 2.26 s wall per 30 s window (CPU encoder: ~13 CPU-s and 3.5 s). The package draws 13.7 to 14.1 W (31.4 J per window) while it encodes.
An older test (2026-12-16, bf16 NPU encoder) measured 18.7 W on the NPU vs 43.1 W on the CPU. No CPU run was measured with the `c26a` method.
A bf16 encoder also runs; see [bf16 or int8](#bf16-or-int8).
`c24a` changes the output: 0 of 53 windows are bit-identical to `c23b`, and the character error rate goes from 0.74 % to 0.97 % (+0.23 percentage points, limit +0.3). `c25a` and `c26a` are bit-identical to `c24a` (53 of 53).
See [examples/whisper-encoder/](examples/whisper-encoder/README.md) and [docs/whisper-encoder.md](docs/whisper-encoder.md).

![Whisper NPU step history for wall time and host CPU-seconds from c20f to c26a](docs/img/whisper-offload-steps.png)

*Wall time drops from 2.69 to 2.26 s per window and host CPU from 0.61 to 0.17 CPU-s per window (`c22a` has no host CPU-s value). The steps `c20f` to `c23b` and `c24a` to `c26a` are bit-identical (53/53). `c24a` changes the output (0/53, CER +0.23 pp).*

## bf16 or int8

bf16 models run on XDNA1. On this hardware, int8 is the suggested precision.

| Model (re-test 2026-12-20) | bf16 on the NPU | int8 on the NPU |
|---|---|---|
| Whisper-large encoder, per 30 s window | runs; CER 0.91 %; 4.26 s, 0.709 CPU-s, 75.2 J | suggested; CER 0.97 %; 2.26 s, 0.168 CPU-s, 31.7 J |
| Qwen3-Embedding-0.6B | runs; cosine min 0.9975 vs the reference | fails the quality check (cosine min 0.982 to 0.985) |

- Use int8 when the int8 build passes your quality check. It needs about 1/2 the time, 1/4 the host CPU and 1/2 the energy of bf16.
- Use bf16 when the int8 build fails your quality check. The model then still runs on the NPU.
- The CER difference of the Whisper encoder (int8 - bf16) is +0.06 percentage points, CI95 -0.32 to +0.47. The interval includes 0.

Chart and checks: [docs/benchmarks.md](docs/benchmarks.md#whisper-bf16-vs-int8-re-test-2026-12-20).

## Coexistence with an iGPU LLM

![iGPU LLM token generation speed alone and alongside Whisper on CPU or NPU](docs/img/llm-coexist.png)

*Older bf16-era test in tokens/s: LLM alone 13.7, + Whisper on CPU 11.9, + Whisper on NPU 11.5 (NPU is slightly slower here due to shared memory bandwidth).*

Newer test with `c26a` (Qwen3.5-2B on the iGPU, tg128): LLM alone 49.29 to 49.42 t/s; next to the `c26a` encoder loop 44.48 t/s (loop at full rate) and 45.18 t/s (loop paced). Detail: [docs/benchmarks.md](docs/benchmarks.md).

## Supported hardware

| Item | Status |
|---|---|
| XDNA1 (`npu1`, AIE2) — Phoenix (7040) / Hawk Point (8040) | Supported (`devices/npu1.py`) |
| Verified machine | Ryzen 5 7640U laptop, Linux 7.0, `amdxdna`, XRT 2.25, 1028 MHz |
| XDNA2 (`npu4`) | Not supported, not tested |
| Host CPU for NPU OCR | Requires AVX-512 (Zen 4 has it) |

## Quick start

Needs an XDNA1 laptop with `amdxdna`, XRT (`pyxrt`), and Python 3 (tested with 3.14). Full steps and OCR/container commands: [docs/toolchain.md](docs/toolchain.md) and [docs/api.md](docs/api.md).

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python tools/prepare_model.py work/ --convert
python -m server --model-dir work/model --backend cpu   # CPU smoke check

# NPU layout server (builds xclbin in toolchain container)
docker build --network host -t npucnn:pub -f docker/Dockerfile docker/
BUILD=build150 tools/dk.sh python3 design/build.py bb640__dl_g0of1
tools/make_artifacts.py --build build150 --weights work/engine/bb640_weights.bin --out work/artifacts
python -m server --model-dir work/model --backend npu --artifacts work/artifacts
```

Tests without an NPU: `python -m pytest -q tests`.

## Limits

- XDNA1 only; verified on one Ryzen 5 7640U laptop. XDNA2 is untested.
- A hung NPU design needs a reboot. Never reset the PCI device or reload `amdxdna` ([docs/safety.md](docs/safety.md)).
- The device has 6 hardware contexts shared across NPU programs. Live use: layout 1, Whisper int8 chain 3, OCR 1, bf16 fallback 0 to 2 on demand; at most 6 (table in [Who runs what](#who-runs-what)).
- Static batch-1 shapes only (layout 640x640; Whisper 1536 padded / 1500 valid); parts of each model stay on the CPU.
- The server binds `127.0.0.1` with no authentication; do not expose it. Full limits list: [docs/safety.md](docs/safety.md).

## Examples and docs

- [examples/whisper-encoder/](examples/whisper-encoder/README.md) — int8 Whisper-large encoder on XDNA1 (library and build: `c23b`; lab scripts of `c24a` to `c26a`; live: `c27a` service, `c26a` artifact).
- [examples/qwen3-embedding/](examples/qwen3-embedding/README.md) — bf16 Qwen3-Embedding-0.6B on XDNA1.
- [docs/benchmarks.md](docs/benchmarks.md) — full tables, accuracy, GEMM ceilings, backbone and array figures.
- [docs/whisper-encoder.md](docs/whisper-encoder.md) — Whisper stages, DMA notes, negative results, validation, build detail.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — engine design (implicit GEMM, memory tile, static planner).
- [docs/api.md](docs/api.md) — HTTP server endpoints (`/health`, `/v1/models`, `/v1/layout`, `/v1/ocr`).
- [docs/toolchain.md](docs/toolchain.md) — container toolchain and running the server in Docker.
- [docs/safety.md](docs/safety.md) — hang recovery rules and full operational limits.
- [docs/xdna1/](docs/xdna1/README.md) — peak, roofline, levers, and hardware bounds.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Redistributions must keep copyright notices, the NOTICE file (credit to Hydr0neFN), and mark changed files. See [CITATION.cff](CITATION.cff) for optional citation info.

Two kernel files derived from mlir-aie (`kernels/aie2/conv_i8.cc`, `kernels/aie2/conv_bf16.h`) keep Apache-2.0 WITH LLVM-exception ([LICENSES/LLVM-exception.txt](LICENSES/LLVM-exception.txt)).
Third-party parts (mlir-aie, the docling model, whisper-xdna, FastFlowLM, mlir-air under MIT in [LICENSES/MIT.txt](LICENSES/MIT.txt)) are listed in [NOTICE](NOTICE). Model weights are not included and keep their own license.

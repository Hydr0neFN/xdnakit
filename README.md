# xdnakit

xdnakit moves ML work from the CPU and iGPU to the idle XDNA1 NPU. The machine then does more work at the same time. Time and power come second.

Example: the Whisper-large encoder needs 0.17 instead of ~13 host CPU-s per 30 s window on the NPU. An LLM on the iGPU keeps 90 % of its decode speed while the NPU encodes 25 windows per minute next to it. With the encoder on the CPU, the LLM keeps 86 % and only 6 windows per minute get done.

Unofficial; not affiliated with AMD. v0.1, verified on one machine (Ryzen 5 7640U).

![Before and after load spreading across CPU, iGPU, and NPU](docs/img/load-spreading.png)

*Layout, OCR, and the Whisper encoder move from the CPU to the NPU. The CPU keeps the orchestration and the small rest, and the iGPU keeps the LLM. The NPU programs take turns on the whole array. The document numbers come from an earlier 229 ms backbone build.*

## Who runs what

![Workload placement: host CPU, iGPU LLM, and one XDNA1 NPU array that the loaded programs share in time](docs/img/who-runs-what.png)

The host CPU runs the orchestration and the parts of each model that stay on the host. The iGPU runs a local LLM. One NPU service on the verified machine (not part of this repo) runs layout, OCR, and the Whisper encoder on the NPU.

The NPU does not split its cores between these programs. Since `c25a`, every program of the service has a partition of all 5 columns from column 0, i.e. the whole 20-core array. The programs take turns on the whole array (time sharing); they are not spatial slices. Layout, OCR, and most Whisper passes compute on columns 1 to 4 (16 cores) inside that partition. The Whisper FC2 pass computes on all 20 cores (`c26a`). Detail: [docs/whisper-encoder.md](docs/whisper-encoder.md#contexts-5-columns-wide-c25a).

A hardware context is a loaded program, ready to run. It is not a share of the cores. The device holds at most 6.

| Loaded program (hardware contexts) | Contexts | When loaded |
|---|---|---|
| Layout backbone | 1 | at service start; stays loaded |
| Whisper int8 chain (contexts A, X, E3f) | 3 | at service start; stays loaded |
| OCR recognition | 1 | at the first OCR page; stays loaded. Released after 60 s with no OCR page, or before a bf16 fallback run |
| Whisper bf16 fallback | 0 (up to 2) | only on demand, when the int8 chain gives a non-finite output |
| Total | 5 in steady state, at most 6 | the device limit is 6 |

A mixed queue of all three workloads on one NPU: [docs/benchmarks.md](docs/benchmarks.md#npu-service-mixed-queue-c27a).

## Coexistence with an iGPU LLM

The LLM on the iGPU and the Whisper encoder on the NPU work at the same time. The machine gets more total work done than with the encoder on the CPU.

![iGPU LLM decode speed, Whisper windows per minute, and free CPUs for four setups](docs/img/llm-coexist.png)

| Setup (300 s per arm, mean of 2 rounds) | LLM decode (t/s) | Whisper windows/min | Free CPUs (of 12) |
|---|---|---|---|
| LLM alone | 49.3 | none | 11.3 |
| LLM + Whisper on CPU | 42.5 (−14 %) | 6.0 | 7.4 |
| LLM + Whisper on NPU, full rate | 44.5 (−10 %) | 25.4 | 11.1 |
| LLM + Whisper on NPU, paced to the CPU rate | 48.2 (−2 %) | 6.0 | 11.2 |

- Encoder on the NPU instead of the CPU: the encoder does 4.2x the windows, and the LLM is also faster (44.5 vs 42.5 t/s).
- Same encoder work (6 windows/min): the LLM loses 2 % next to the NPU and 14 % next to the CPU encoder.
- The LLM loses a little speed next to the NPU because the iGPU and the NPU share the memory bandwidth. The CPU cores stay free.
- Package power is about 43 W in all four setups (the power limit), so the extra work costs no extra package power.

Test: Ryzen 5 7640U, live NPU service `c27a`, 2026-12-20. Qwen3.5-2B on the iGPU (`llama-bench` tg128); Whisper-large encoder, one 30 s window in flight.

Detail: [docs/benchmarks.md](docs/benchmarks.md#total-output-igpu-llm--whisper-encoder-c27a). Older tests: [docs/history.md](docs/history.md).

## Workloads

### Documents (layout)

One static xclbin runs the ResNet-50vd backbone of `docling-project/docling-layout-heron` on the NPU (290 passes, 1 host call, 116.0 ms/page).
The encoder, decoder, stem `im2col`, and bf16 packing stay on the CPU.

![Document pipeline wall time and host CPU-seconds per page](docs/img/pipeline-cpu-vs-npu.png)

*The NPU backbone cuts host CPU from 5.11 to 2.29 CPU-s/page and wall time from 1.284 to 0.852 s/page. Measured with the earlier 229 ms backbone build (100 pages).*

### OCR

PP-OCRv6 small runs text detection on the CPU (240 to 290 ms/page) and moves 13 flat 1x1 conv segments of text recognition to the NPU.
Small pages below `MIN_Q` run fully on the CPU.

![OCR recognition time ranges per page on CPU and NPU](docs/img/ocr-ranges.png)

*NPU recognition (868 to 1846 ms/page) takes about the CPU wall time (924 to 2009 ms/page, ratio 0.71 to 1.14, 4 pages, 4 runs) and takes the 13 conv segments off the CPU.*

### Whisper-large encoder

The 32-layer int8 Whisper-large encoder (Breeze-ASR-25) and its convolution stem run on the NPU. The host makes the log-mel input, and the decoder stays on the CPU.
Per 30 s window, the encoder uses 0.17 host CPU-s and 2.26 s on the NPU, against ~13 CPU-s and 3.5 s on the CPU. It uses 31.4 J of package energy per window on the NPU. A bf16 encoder also runs; see [bf16 or int8](#bf16-or-int8).

![Whisper-large encoder CPU vs NPU: wall time and host CPU time per 30 s window](docs/img/whisper-cpu-vs-npu.png)

*The live artifact `c26a` uses ~98.7 % less host CPU and 36 % less wall time than the CPU encoder. Step history and validation: [docs/whisper-encoder.md](docs/whisper-encoder.md) and [examples/whisper-encoder/](examples/whisper-encoder/README.md).*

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
- The device holds at most 6 hardware contexts (loaded programs). They take turns on the whole array; only one runs at a time. Live use: 5 in steady state, at most 6 ([Who runs what](#who-runs-what)).
- Static batch-1 shapes only (layout 640x640; Whisper 1536 padded / 1500 valid); parts of each model stay on the CPU.
- The server binds `127.0.0.1` with no authentication; do not expose it. Full limits list: [docs/safety.md](docs/safety.md).

## Examples and docs

- [examples/whisper-encoder/](examples/whisper-encoder/README.md) — int8 Whisper-large encoder on XDNA1 (library, build, and lab scripts).
- [examples/qwen3-embedding/](examples/qwen3-embedding/README.md) — bf16 Qwen3-Embedding-0.6B on XDNA1.
- [docs/benchmarks.md](docs/benchmarks.md) — full tables, accuracy, GEMM ceilings, backbone and array figures.
- [docs/whisper-encoder.md](docs/whisper-encoder.md) — Whisper stages, DMA notes, negative results, validation, build detail.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — engine design (implicit GEMM, memory tile, static planner).
- [docs/api.md](docs/api.md) — HTTP server endpoints (`/health`, `/v1/models`, `/v1/layout`, `/v1/ocr`).
- [docs/toolchain.md](docs/toolchain.md) — container toolchain and running the server in Docker.
- [docs/safety.md](docs/safety.md) — hang recovery rules and full operational limits.
- [docs/xdna1/](docs/xdna1/README.md) — peak, roofline, levers, and hardware bounds.
- [docs/history.md](docs/history.md) — older tests and superseded numbers, with dates.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Redistributions must keep copyright notices, the NOTICE file (credit to Hydr0neFN), and mark changed files. See [CITATION.cff](CITATION.cff) for optional citation info.

Two kernel files derived from mlir-aie (`kernels/aie2/conv_i8.cc`, `kernels/aie2/conv_bf16.h`) keep Apache-2.0 WITH LLVM-exception ([LICENSES/LLVM-exception.txt](LICENSES/LLVM-exception.txt)).
Third-party parts (mlir-aie, the docling model, whisper-xdna, FastFlowLM, mlir-air under MIT in [LICENSES/MIT.txt](LICENSES/MIT.txt)) are listed in [NOTICE](NOTICE). Model weights are not included and keep their own license.

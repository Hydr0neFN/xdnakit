# xdnakit

xdnakit moves ML work off the host CPU and iGPU onto the idle XDNA1 NPU. Speed and power savings come second.

Unofficial project, not affiliated with or endorsed by AMD. Status: v0.1, verified on one machine.

![Before and after load spreading across CPU, iGPU, and NPU](docs/img/load-spreading.png)

*Three ML workloads move off the host CPU to the NPU, freeing CPU-seconds and cutting Whisper power to 18.7 W; documents use the earlier 229 ms build.*

## Who runs what

```mermaid
flowchart LR
    subgraph CPU["Host CPU"]
        orch["Orchestration, layout enc/dec,<br/>OCR det, Whisper stem + decoder"]
    end
    subgraph IGPU["iGPU"]
        llm["Local LLM"]
    end
    subgraph NPU["XDNA1 NPU service (6 contexts)"]
        layout["Layout backbone<br/>(ResNet-50vd, bf16)"]
        ocr["OCR recognition<br/>(13 conv segments)"]
        whisper["Whisper-large encoder<br/>(int8, c23b)"]
    end
    orch --> layout
    orch --> ocr
    orch --> whisper
    orch --> llm
```

## Offload scorecard

![Host CPU-seconds freed per unit of work for Whisper and documents](docs/img/offload-scorecard.png)

*Two linear panels starting at zero so 0.40 CPU-s stays visible: Whisper frees ~97 % of host CPU-s/window and documents free 54.2 % per page (earlier 229 ms build); OCR wall time is about equal.*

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

Runs the 32-layer int8 Whisper-large encoder (Breeze-ASR-25) on the NPU; the convolution stem and decoder stay on the CPU.
Live build `c23b` uses 2.40 s wall, 0.40 host CPU-s, and 18.7 W per 30 s window (vs 3.5 s, ~13 CPU-s, and 43.1 W on CPU).
See [examples/whisper-encoder/](examples/whisper-encoder/README.md) and [docs/whisper-encoder.md](docs/whisper-encoder.md).

![Whisper NPU step history for wall time and host CPU-seconds from c20f to c23b](docs/img/whisper-offload-steps.png)

*Wall time drops from 2.69 to 2.40 s/window and host CPU from 0.61 to 0.40 CPU-s/window (`c22a` has no host CPU-s value); every step is bit-identical across 53/53 windows.*

## Coexistence with an iGPU LLM

![iGPU LLM token generation speed alone and alongside Whisper on CPU or NPU](docs/img/llm-coexist.png)

*Older bf16-era test in tokens/s: LLM alone 13.7, + Whisper on CPU 11.9, + Whisper on NPU 11.5 (NPU is slightly slower here due to shared memory bandwidth).*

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
- The device has 6 hardware contexts shared across NPU programs; layout takes 1, OCR takes 1, and Whisper `c23a` takes 3 (`c23b` takes one fewer).
- Static batch-1 shapes only (layout 640x640; Whisper 1536 padded / 1500 valid); parts of each model stay on the CPU.
- The server binds `127.0.0.1` with no authentication; do not expose it. Full limits list: [docs/safety.md](docs/safety.md).

## Examples and docs

- [examples/whisper-encoder/](examples/whisper-encoder/README.md) — int8 Whisper-large encoder on XDNA1 (`c23b`).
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

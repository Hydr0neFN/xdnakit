# xdnakit

Unofficial project, not affiliated with or endorsed by AMD.

A CNN inference engine for the XDNA1 NPU (`npu1`, AIE2) in Linux laptops, plus a small local
OpenAI-style HTTP server that serves document layout detection and OCR (text lines) on it.

- Engine: one static xclbin runs any conv/pool/residual graph. A planner turns a graph JSON into
  passes, and one host call runs the whole network (one instruction stream, no per-layer launch).
- Both bf16 (fp32 accumulate) and int8 (requantize epilogue) are first-class per layer.
- Server: `GET /v1/models`, `POST /v1/layout`, `POST /v1/ocr`, `GET /health`.
  Layout model: `docling-project/docling-layout-heron` (RT-DETRv2, ResNet-50vd backbone on the NPU,
  encoder and decoder on the CPU). OCR model: PP-OCRv6 small (PaddleOCR): text detection on the CPU, text
  recognition on the NPU (13 flat 1x1 conv segments of the network; the rest on the CPU) or fully on the CPU.
- Weights and xclbins are not in the repo. `tools/prepare_model.py` downloads the public model at a
  pinned revision, checks sha256, and converts it.

Status: v0.1. Verified on one machine (below). Use at your own risk: a bad design can hang the NPU
and the only recovery found is a reboot (see [docs/safety.md](docs/safety.md)).

## Supported hardware

XDNA1 (`npu1`, AIE2) with the `amdxdna` kernel driver and XRT 2.25: Phoenix (7040 series) and Hawk
Point (8040 series) laptops. XDNA2 (`npu4`) is not supported and not tested. The device constants
live in `devices/npu1.py`.

Verified machine: one Ryzen 5 7640U laptop, Linux 7.0, amdxdna driver, XRT 2.25, default power mode,
NPU clock 1028 MHz. Nothing else has been tested.

## Measured numbers

All on the verified machine, 2026-12-16 and 2026-12-17, batch 1.

ResNet-50vd backbone of docling-layout-heron, 640x640 page, bf16, whole graph = 1 run, 290 passes
(production graph `bb640__dl`, 2026-12-17):

| Metric | Value |
|---|---|
| Backbone on NPU | 116.0 ms/page (previous engine version: 133.6 ms) |
| Of which compute / fixed per-pass cost | about 80 ms / about 33 ms (290 passes x 0.115 ms) |
| Work | 70.6 GFLOP/page, about 609 GFLOP/s sustained |
| Boxes vs the CPU reference, 100 pages | 98.53 % agree (same label, IoU >= 0.9), one lost box accepted |
| bf16 NPU vs fp32 CPU | 98.65 % agree; vs bf16 CPU 98.13 % |

![Backbone time per page: previous engine 133.6 ms, current 116.0 ms split into compute and fixed pass cost](docs/img/backbone-time.png)

*Figure: backbone time per page, Ryzen 5 7640U, 2026-12-17.*

Server check (`python -m server --backend npu` in the container of docs/toolchain.md, xclbin built from a clean clone with the
public image, 23 pages of 17 PDFs, 2026-12-17): NPU time per page 116.6 ms (median); all 286 boxes of the CPU backend found
again (same label, IoU >= 0.9). A whole request took about 0.5 s with 4 CPU threads on a machine that was not idle: the encoder
and decoder run on the CPU and are the larger part.

OCR (PP-OCRv6 small, 5 pages of 4 PDFs rendered at 150 dpi, server in a container with 4 CPUs, 4 threads, median of 3 requests,
2026-12-17; recognition artifacts built with `tools/build_ocr.py`; the lab-built artifacts gave the same texts and the same range of times, 4 runs in all):

| Metric | CPU recognition | NPU recognition |
|---|---|---|
| Recognition time per page (4 pages that the NPU takes) | 924 to 2009 ms | 868 to 1846 ms; NPU / CPU time 0.71 to 1.14 in 4 runs, no clear gain |
| Time in NPU runs per page | - | 454 to 712 ms |
| Characters vs the CPU text | - | mean 0.08 % wrong (0, 0, 0.04, 0.28 %), the 5th page is too small for the NPU and ran on the CPU (same text) |
| Contexts (layout NPU + OCR NPU in one server) | - | 2 of 6; all requests of both routes answered, no kernel error |

The wall time was measured on a machine that was not idle (other jobs ran), so the ratio moves by about 0.2 between runs; the NPU
recognition is not reliably faster in wall time here. What it does is take the 13 big conv segments off the CPU. The detection (about 240 to 290 ms per page) always runs on the CPU. Pages below `MIN_Q` (a small page, here 929 characters)
are recognized on the CPU because the NPU has a fixed cost per page. The CER compares the NPU text with the CPU text of the same
server, not with the true text. Five pages of four PDFs are a small test.

![OCR time per page: detection on the CPU, recognition on the CPU and on the NPU, time in NPU runs](docs/img/ocr-ranges.png)

*Figure: OCR time ranges per page, Ryzen 5 7640U in a container with 4 CPUs, 2026-12-17.*

Whole pipeline (docling layout inside a PDF-to-markdown service, 100 pages; measured with an
earlier engine version at 229 ms backbone, not re-measured with the 116 ms one):

| Metric | CPU only | NPU backbone | Change |
|---|---|---|---|
| Wall s/page | 1.284 | 0.852 | -33.7 % |
| CPU-seconds/page | 5.11 | 2.29 | -54.2 % |

The point of the NPU here is to free CPU time: the backbone costs about 2.0 CPU-s/page on the CPU
and close to none on the NPU.

![Whole pipeline, CPU only vs NPU backbone: wall seconds and CPU-seconds per page](docs/img/pipeline-cpu-vs-npu.png)

*Figure: 100 pages, Ryzen 5 7640U, 2026-12-16/17, earlier engine version (229 ms backbone).*

GEMM ceilings (measured microbenchmarks, data in L1):

| dtype | GEMM peak | with weights reused | Package power |
|---|---|---|---|
| bf16 | 1612 GFLOPS | 1288 GFLOPS | 13.2 W |
| int8 | 5100 GOPS | 4222 GOPS | 13.5 W |

int8 is 3.3x faster than bf16 at about the same power. Engine blocks: ResNet stage-3 bf16 block
1098 GFLOPS (68 % of the bf16 ceiling); stage-3 int8 bottleneck block 1.677 ms, 2126 GOPS (41.7 %),
bit-exact against the CPU model.

![GEMM ceilings and engine blocks, bf16 in GFLOPS and int8 in GOPS](docs/img/gemm-ceilings.png)

*Figure: GEMM ceilings and what the engine reaches, Ryzen 5 7640U, NPU clock 1028 MHz, 2026-12-16/17.*

int8 status: the int8 conv path exists and is bit-exact per block. A whole-backbone int8 run on the
NPU has not been done; int8 accuracy for the backbone is simulated on the CPU only (weights int8,
activations bf16 in the first two stages: 98.2 % agreement with bf16). v0.1 therefore serves bf16.

Large-GEMM and fused-attention measurements on the same machine (int8 4.44 TOPS with int32 sums and bf16 output, 4.70 TOPS with int8 out, bf16 1.95 TFLOPS from an earlier design, not re-measured;
attention 11.0 ms per Whisper-large encoder layer on random data, 12.53 ms before the E3d kernel; Whisper-large encoder end to end 2.40 s per 30 s window with the c23a artifact (2.69 s with the c20f artifact in the same test session, 3.20 s before the data-movement rework of the GEMM passes; see [examples/whisper-encoder/](examples/whisper-encoder/README.md))), with the peak, roofline,
levers and bounds: [docs/xdna1/](docs/xdna1/README.md).
A stand-alone int8 GEMM on all 20 cores (column 0 included, with a locally patched toolchain; the shim DMA of column 0 is avoided because the one probe that used it hung) reaches 5.55 TOPS, 1.245x a 16-core run in the same test session; the encoder passes do not use 20 cores yet.
That code is not in this repo; the pages report results.

## Quick start

You need an XDNA1 laptop with the `amdxdna` driver and XRT (`pyxrt` importable), and Python 3 (tested with 3.14).

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # numpy, fastapi, uvicorn, pillow, torch (CPU), transformers, onnxruntime, opencv

# 1. model: download (pinned revision, sha256 checked) and convert to engine weights
python tools/prepare_model.py work/ --convert

# 2. CPU only, no NPU needed (slow: about 0.7 s for the model on a 7640U CPU in a smoke test)
python -m server --model-dir work/model --backend cpu

# 3. NPU: build the xclbin in the toolchain container (docs/toolchain.md), then pack the artifacts
docker build --network host -t npucnn:pub -f docker/Dockerfile docker/   # once: public image, needs network
BUILD=build150 tools/dk.sh python3 design/build.py bb640__dl_g0of1
tools/make_artifacts.py --build build150 --weights work/engine/bb640_weights.bin --out work/artifacts
python -m server --model-dir work/model --backend npu --artifacts work/artifacts

# 4. OCR (optional): download the public PP-OCRv6 small models (pinned release, sha256 checked), serve them on the CPU
python tools/prepare_ocr.py work/ocr
python -m server --ocr-dir work/ocr                                  # /v1/ocr, recognition on the CPU
# NPU recognition: needs onnx (pip install onnx), the toolchain image of step 3 and a few minutes (25 designs)
python tools/build_ocr.py work/ocr work/ocr-npu --build build            # host parts + weights, 25 designs in the container, artifacts
python -m server --model-dir work/model --backend npu --artifacts work/artifacts --ocr-dir work/ocr --ocr-artifacts work/ocr-npu

# pyxrt not importable by your Python? Run the server in a container: docs/toolchain.md "Server in a container"

curl -s localhost:8080/health
curl -s localhost:8080/v1/layout -H 'content-type: image/png' --data-binary @page.png
curl -s localhost:8080/v1/ocr -H 'content-type: image/png' --data-binary @page.png
```

The server listens on 127.0.0.1 only unless you pass `--host`. It has no authentication; do not
expose it. Details of the endpoints: [docs/api.md](docs/api.md). Examples: [examples/](examples/).

- [examples/qwen3-embedding/](examples/qwen3-embedding/): Qwen3-Embedding-0.6B (bf16) text embeddings on the NPU with `transformer/` and `kernels/aie2/transformer/`.
- [examples/whisper-encoder/](examples/whisper-encoder/README.md): Whisper-large encoder (int8, 32 layers) on the NPU, 2.40 s per 30 s window; attention data layout done in the DMA descriptors, build scripts and layout checker included.

  ![Whisper-large encoder on XDNA1: seconds per 30 s window, c20f 2.69, c21f 2.58, c22a 2.50, c22c 2.48, c23a 2.40](docs/img/whisper-steps.png)


Tests that need no NPU: `python -m pytest -q tests` (CPU planner, functional simulator, server with
a fake backend, pre/post-processing; `tests/test_heron_real.py` also runs when `HERON_MODEL_DIR`
points at the downloaded model).

## How it works

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). In short: conv as implicit GEMM on the AIE2 matrix
unit, halo-patch data path, tap views cut in the memory tile, weights streamed per pass, the
planner fits every pass into the 512 KB memory tile.

```mermaid
flowchart LR
    P[Page image] --> H[Host: stem im2col, bf16 pack]
    H --> N["NPU: ResNet-50vd backbone<br/>290 passes, 1 host call"]
    N --> F["Feature maps S3, S4, S5"]
    F --> C["CPU: encoder, decoder,<br/>post-processing"]
    C --> B["Boxes and labels<br/>POST /v1/layout"]
    P --> D["CPU: text detection"]
    D --> R["Recognition: 13 conv segments on the NPU,<br/>the rest on the CPU (or all on the CPU)"]
    R --> T["Text lines<br/>POST /v1/ocr"]
```

![NPU columns: each of the 4 columns has a shim tile, a 512 KB memory tile and 4 cores, fed from DDR](docs/img/npu-columns.png)

*Figure: schematic of the array as the engine uses it (not to scale), see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).*

## Limits

- XDNA1 only. One verified machine. XDNA2 untested.
- Only the backbone (ResNet-50vd, about 70 GFLOP of the model) runs on the NPU. The encoder and
  decoder run on the CPU, and the host still does the stem im2col and the bf16 packing.
- The static design takes one page at a time (batch 1, 640x640). No dynamic shapes.
- The NPU has 6 hardware contexts per device. If another program (for example a speech model)
  holds them, the engine cannot start. The server serializes its own requests.
- A hung design needs a reboot. Never reset the PCI device or reload the driver
  ([docs/safety.md](docs/safety.md)). If the NPU hangs, `/v1/layout` answers 503 until restarted and
  does not fall back to the CPU on its own; `/v1/ocr` goes on with the CPU recognizer.
- Boxes are returned as the model gives them (not clipped to the page).
- OCR on the NPU needs recognition artifacts (`work/ocr-npu`, 25 designs of one xclbin, about 115 MB; `tools/build_ocr.py`, see
  Quick start). Without artifacts `/v1/ocr` runs fully on the CPU. The NPU recognition also needs a host CPU with AVX-512
  (the pack library `ocr_pack.so`, built from `runtime/ocr_pack.c` with `-mavx512f -mavx512bw -mavx512vl`). Zen 4 has it (Ryzen
  7040 and 8040 series, so every XDNA1 laptop of the verified kind); `grep avx512 /proc/cpuinfo` tells.
- OCR differs from the RapidOCR defaults in three places: there is no angle classifier (a line upside down is not read), there is
  no score filter (RapidOCR drops lines with a score below 0.5; here every line with text is returned with its `score`, filter in
  the client), and very flat images are not padded. One request at a time; only the PP-OCRv6 small model.
- The OCR recognizer takes one hardware context (the layout backbone takes one): both together need 2 of the 6.
- The toolchain image is built from `docker/Dockerfile` (public Debian base, pinned mlir-aie 1.5.0,
  Peano and XRT; see [docs/toolchain.md](docs/toolchain.md)). A clean clone builds the production
  design with it; the first run takes a few minutes of downloads. Building was verified on one machine only.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Free to use, change and redistribute, also
commercially. Redistributions must keep the copyright notices and the NOTICE file (credit to
Hydr0neFN) and must mark the files you changed. Credit in a README or paper is appreciated (a
request, not a license term; see [CITATION.cff](CITATION.cff)).

Two kernel files derived from mlir-aie (`kernels/aie2/conv_i8.cc`, `kernels/aie2/conv_bf16.h`) keep
their own license, Apache-2.0 WITH LLVM-exception ([LICENSES/LLVM-exception.txt](LICENSES/LLVM-exception.txt)).
Other third-party parts (mlir-aie, the docling model, and for examples/whisper-encoder whisper-xdna, FastFlowLM and mlir-air under MIT, text in [LICENSES/MIT.txt](LICENSES/MIT.txt)) are listed in NOTICE. The model weights are not
part of this repo and keep their own license.

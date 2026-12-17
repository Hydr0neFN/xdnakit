# xdnakit

Unofficial project, not affiliated with or endorsed by AMD.

A CNN inference engine for the XDNA1 NPU (`npu1`, AIE2) in Linux laptops, plus a small local
OpenAI-style HTTP server that serves document layout detection on it.

- Engine: one static xclbin runs any conv/pool/residual graph. A planner turns a graph JSON into
  passes, and one host call runs the whole network (one instruction stream, no per-layer launch).
- Both bf16 (fp32 accumulate) and int8 (requantize epilogue) are first-class per layer.
- Server: `GET /v1/models`, `POST /v1/layout`, `POST /v1/ocr` (501 until OCR lands), `GET /health`.
  First model: `docling-project/docling-layout-heron` (RT-DETRv2, ResNet-50vd backbone on the NPU,
  encoder and decoder on the CPU).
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

Server check (`python -m server --backend npu` in the container of docs/toolchain.md, xclbin built from a clean clone with the
public image, 23 pages of 17 PDFs, 2026-12-17): NPU time per page 116.6 ms (median); all 286 boxes of the CPU backend found
again (same label, IoU >= 0.9). A whole request took about 0.5 s with 4 CPU threads on a machine that was not idle: the encoder
and decoder run on the CPU and are the larger part.

Whole pipeline (docling layout inside a PDF-to-markdown service, 100 pages; measured with an
earlier engine version at 229 ms backbone, not re-measured with the 116 ms one):

| Metric | CPU only | NPU backbone | Change |
|---|---|---|---|
| Wall s/page | 1.284 | 0.852 | -33.7 % |
| CPU-seconds/page | 5.11 | 2.29 | -54.2 % |

The point of the NPU here is to free CPU time: the backbone costs about 2.0 CPU-s/page on the CPU
and close to none on the NPU.

GEMM ceilings (measured microbenchmarks, data in L1):

| dtype | GEMM peak | with weights reused | Package power |
|---|---|---|---|
| bf16 | 1612 GFLOPS | 1288 GFLOPS | 13.2 W |
| int8 | 5100 GOPS | 4222 GOPS | 13.5 W |

int8 is 3.3x faster than bf16 at about the same power. Engine blocks: ResNet stage-3 bf16 block
1098 GFLOPS (68 % of the bf16 ceiling); stage-3 int8 bottleneck block 1.677 ms, 2126 GOPS (41.7 %),
bit-exact against the CPU model.

int8 status: the int8 conv path exists and is bit-exact per block. A whole-backbone int8 run on the
NPU has not been done; int8 accuracy for the backbone is simulated on the CPU only (weights int8,
activations bf16 in the first two stages: 98.2 % agreement with bf16). v0.1 therefore serves bf16.

## Quick start

You need an XDNA1 laptop with the `amdxdna` driver and XRT (`pyxrt` importable), and Python 3 (tested with 3.14).

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # numpy, fastapi, uvicorn, pillow, torch (CPU), transformers

# 1. model: download (pinned revision, sha256 checked) and convert to engine weights
python tools/prepare_model.py work/ --convert

# 2. CPU only, no NPU needed (slow: about 0.7 s for the model on a 7640U CPU in a smoke test)
python -m server --model-dir work/model --backend cpu

# 3. NPU: build the xclbin in the toolchain container (docs/toolchain.md), then pack the artifacts
docker build --network host -t npucnn:pub -f docker/Dockerfile docker/   # once: public image, needs network
BUILD=build150 tools/dk.sh python3 design/build.py bb640__dl_g0of1
tools/make_artifacts.py --build build150 --weights work/engine/bb640_weights.bin --out work/artifacts
python -m server --model-dir work/model --backend npu --artifacts work/artifacts

# pyxrt not importable by your Python? Run the server in a container: docs/toolchain.md "Server in a container"

curl -s localhost:8080/health
curl -s localhost:8080/v1/layout -H 'content-type: image/png' --data-binary @page.png
```

The server listens on 127.0.0.1 only unless you pass `--host`. It has no authentication; do not
expose it. Details of the endpoints: [docs/api.md](docs/api.md). Examples: [examples/](examples/).

Tests that need no NPU: `python -m pytest -q tests` (CPU planner, functional simulator, server with
a fake backend, pre/post-processing; `tests/test_heron_real.py` also runs when `HERON_MODEL_DIR`
points at the downloaded model).

## How it works

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). In short: conv as implicit GEMM on the AIE2 matrix
unit, halo-patch data path, tap views cut in the memory tile, weights streamed per pass, the
planner fits every pass into the 512 KB memory tile.

## Limits

- XDNA1 only. One verified machine. XDNA2 untested.
- Only the backbone (ResNet-50vd, about 70 GFLOP of the model) runs on the NPU. The encoder and
  decoder run on the CPU, and the host still does the stem im2col and the bf16 packing.
- The static design takes one page at a time (batch 1, 640x640). No dynamic shapes.
- The NPU has 6 hardware contexts per device. If another program (for example a speech model)
  holds them, the engine cannot start. The server serializes its own requests.
- A hung design needs a reboot. Never reset the PCI device or reload the driver
  ([docs/safety.md](docs/safety.md)). If the NPU hangs, the server answers 503 until restarted and
  does not fall back to the CPU on its own.
- Boxes are returned as the model gives them (not clipped to the page).
- `/v1/ocr` returns 501. OCR is planned, not part of v0.1.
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
Other third-party parts (mlir-aie, the docling model) are listed in NOTICE. The model weights are not
part of this repo and keep their own license.

# xdnakit

Ryzen 7040 and 8040 laptops carry an XDNA1 NPU next to the CPU and iGPU. xdnakit gives it real work, taken off the CPU: document layout, OCR and the Whisper speech encoder. The point is that the machine gets more done at once. Time and power come second.

Speech shows it best. Encoding 30 s of audio with Whisper-large costs about 13 CPU-seconds on the CPU and 0.17 on the NPU. While the NPU encodes 25 such windows a minute, a local LLM on the iGPU still runs at 90 % of its normal speed. Put the same encoder on the CPU and the LLM drops to 86 %, with only 6 windows a minute done.

Unofficial; not affiliated with AMD. v0.2.0, verified on one machine (Ryzen 5 7640U).

![Before and after load spreading across CPU, iGPU, and NPU](docs/img/load-spreading.png)

*Layout, OCR, and the Whisper encoder move from the CPU to the NPU. The CPU keeps the orchestration and the small rest, and the iGPU keeps the LLM. The NPU programs take turns on the whole array. The document numbers come from an earlier 229 ms backbone build.*

## Who runs what

![Workload placement: host CPU, iGPU LLM, and one XDNA1 NPU array that the loaded programs share in time](docs/img/who-runs-what.png)

The CPU keeps the orchestration and the parts of each model that stay on the host. The iGPU runs the local LLM. The NPU gets layout, OCR and the Whisper encoder, all served on my machine by one service that is not part of this repo (the repo has the engine, a layout and OCR server, and the encoder as an example).

The three programs do not split the NPU's cores between them. Each one gets the whole array and they take turns. A loaded, ready-to-run program occupies a "hardware context"; the chip holds at most 6, and my service uses 5 in steady state. Which program loads when: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#hardware-contexts-on-the-verified-service). All three in one queue: [docs/benchmarks.md](docs/benchmarks.md#npu-service-mixed-queue-c27a).

## Coexistence with an iGPU LLM

The fair question is whether the NPU just steals from the LLM, since both share memory bandwidth. It steals a little. The CPU encoder steals more.

![iGPU LLM decode speed, Whisper windows per minute, and free CPUs for four setups](docs/img/llm-coexist.png)

| Setup (300 s per arm, mean of 2 rounds) | LLM decode (t/s) | Whisper windows/min | Free CPUs (of 12) |
|---|---|---|---|
| LLM alone | 49.3 | none | 11.3 |
| LLM + Whisper on CPU | 42.5 (−14 %) | 6.0 | 7.4 |
| LLM + Whisper on NPU, full rate | 44.5 (−10 %) | 25.4 | 11.1 |
| LLM + Whisper on NPU, paced to the CPU rate | 48.2 (−2 %) | 6.0 | 11.2 |

At the same encoder rate (6 windows a minute) the LLM loses 2 % next to the NPU and 14 % next to the CPU encoder. At full rate the NPU does 4.2x the windows and the LLM is still faster than with the CPU encoder. Package power sits at about 43 W, the power limit, in all four setups.

Test: Ryzen 5 7640U, 2026-12-20. Qwen3.5-2B on the iGPU (`llama-bench` tg128); Whisper-large encoder, one 30 s window in flight.

Detail: [docs/benchmarks.md](docs/benchmarks.md#total-output-igpu-llm--whisper-encoder-c27a). Older tests: [docs/history.md](docs/history.md).

## Workloads

### Documents (layout)

docling's layout model finds the blocks on a page: text, tables, figures. Its convolution backbone (the ResNet-50vd of `docling-project/docling-layout-heron`) runs on the NPU as one static binary, 290 passes in a single host call, 116.0 ms per page.
The encoder, decoder, stem `im2col`, and bf16 packing stay on the CPU.

![Document pipeline wall time and host CPU-seconds per page](docs/img/pipeline-cpu-vs-npu.png)

*The NPU backbone cuts host CPU from 5.11 to 2.29 CPU-s/page and wall time from 1.284 to 0.852 s/page. Measured with the earlier 229 ms backbone build (100 pages).*

### OCR

PP-OCRv6 small runs text detection on the CPU (240 to 290 ms/page) and moves 13 flat 1x1 conv segments of text recognition to the NPU.
Small pages stay fully on the CPU, because every NPU run has a fixed cost.

![OCR recognition time ranges per page on CPU and NPU](docs/img/ocr-ranges.png)

*NPU recognition (868 to 1846 ms/page) takes about the CPU wall time (924 to 2009 ms/page, ratio 0.71 to 1.14, 4 pages, 4 runs) and takes the 13 conv segments off the CPU.*

### Whisper-large encoder

The 32-layer int8 Whisper-large encoder (Breeze-ASR-25, a Whisper-large-v2 fine-tune) and its convolution stem run on the NPU. The host makes the log-mel input, and the decoder stays on the CPU.
Per 30 s window, the encoder uses 0.17 host CPU-s and 2.26 s on the NPU, against ~13 CPU-s and 3.5 s on the CPU. It uses 31.4 J of package energy per window on the NPU. A bf16 encoder also runs; see [bf16 or int8](#bf16-or-int8).

![Whisper-large encoder CPU vs NPU: wall time and host CPU time per 30 s window](docs/img/whisper-cpu-vs-npu.png)

*About 98.7 % less host CPU and 36 % less wall time than the CPU encoder.*

One catch if you build it yourself: the library build in [examples/whisper-encoder/](examples/whisper-encoder/README.md) reproduces an earlier step (`c23b`: 2.40 s and 0.40 CPU-s per window). The 2.26 s and 0.17 come from three later steps (`c24a` to `c26a`), which are there as lab scripts. Step history and validation: [docs/whisper-encoder.md](docs/whisper-encoder.md).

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

The documented baseline is a Debian 13 (trixie) container: XRT 2.25, `pyxrt` and the build toolchain live in the images, the host only needs the kernel driver and Docker. Full steps, OCR and the other options: [docs/toolchain.md](docs/toolchain.md) and [docs/api.md](docs/api.md).

You need:

- An XDNA1 laptop (Ryzen 7040 or 8040) with the `amdxdna` kernel driver: `ls /dev/accel/accel0` lists the device (verified with Linux 7.0; the CPU steps need no NPU).
- Docker, with your user in the `docker` and `render` groups; `git` and `curl`.
- About 5 GB of disk: server image 4.4 GB (it includes the 2.3 GB toolchain image), `work/` 0.4 GB (model, weights, artifacts). Downloads are about 1.2 GB, once. Building the two images takes about 10 minutes.

```sh
git clone https://github.com/Hydr0neFN/xdnakit
cd xdnakit
docker build --network host -t npucnn:pub -f docker/Dockerfile docker/     # toolchain: Debian, XRT, mlir-aie, Peano
docker build --network host -t xdnakit:server -f docker/Dockerfile.server .   # + CPU torch (download.pytorch.org/whl/cpu)

# the layout model (docling-layout-heron, pinned revision), converted to the NPU weight file
docker run --rm --network host -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/w" xdnakit:server \
  python tools/prepare_model.py work/ --convert
```

Serve on the CPU first, no NPU needed:

```sh
docker run -d --name xdnakit -p 127.0.0.1:8080:8080 -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/w:ro" \
  xdnakit:server python -m server --model-dir work/model --backend cpu --host 0.0.0.0
# retries until the server is up: "Recv failure" lines before the answer are normal
curl -sS --retry 30 --retry-delay 2 --retry-all-errors http://127.0.0.1:8080/health
echo
examples/layout.sh examples/page.png
docker stop xdnakit && docker rm xdnakit
```

`examples/page.png` is a synthetic page. The last answer has this form (boxes in pixels of the page; `...` marks what is left out here):

```json
{"status":"ok","layout":{"ready":true,"backend":"cpu","model":"docling-layout-heron"},"ocr":{"ready":false}}
{"object":"layout","model":"docling-layout-heron","backend":"cpu","image":{"width":850,"height":1100},
 "boxes":[{"label":"Table","label_id":8,"score":0.9861,"box":[79.35,515.29,771.95,717.88]},
          {"label":"Text","label_id":9,"score":0.9492,"box":[79.65,209.01,722.73,298.14]},
          ...],
 "timings_ms":{...}}
```

Seven boxes in all: 1 table, 2 text, 3 section headers, 1 page footer.

Then the same server with the backbone on the NPU. Build its design (under a minute, no NPU used), pack it with the weights, start the server with the device:

```sh
tools/dk.sh --npu python3 tools/doctor.py    # read-only check: nine PASS lines; a FAIL line says how to fix it
BUILD=build150 tools/dk.sh python3 design/build.py bb640__dl_g0of1
tools/dk.sh python3 tools/make_artifacts.py --build build150 --weights work/engine/bb640_weights.bin --out work/artifacts
docker run -d --name xdnakit -p 127.0.0.1:8080:8080 -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/w:ro" \
  --device /dev/accel/accel0 --group-add "$(getent group render | cut -d: -f3)" --ulimit memlock=-1 \
  xdnakit:server python -m server --model-dir work/model --backend npu --artifacts work/artifacts --host 0.0.0.0
curl -sS --retry 30 --retry-delay 2 --retry-all-errors http://127.0.0.1:8080/health
echo
examples/layout.sh examples/page.png
docker stop xdnakit && docker rm xdnakit
```

Both answers now say `"backend":"npu"`, and `timings_ms` has an `npu` field. The NPU backbone rounds to bf16, so numbers differ slightly: in our run the boxes were within 0.2 px and the scores within 0.01 of the CPU ones. A hang (503 `npu_hang`) needs a reboot: [docs/safety.md](docs/safety.md).

**memlock.** The NPU pins its buffers. Many distributions limit a process to 8 MB of locked memory, and the run then fails with an `mmap` error (`err=-11`). Docker needs `--ulimit memlock=-1` (as above). Without a container, `ulimit -l` must print `unlimited` (set `memlock` in `/etc/security/limits.d/`, then log in again).

**Without Docker for the server.** `pyxrt` is not on PyPI: it comes with the XRT package of your distribution and works only with that distribution's Python. On Debian trixie it is in `trixie-backports`; make the venv see it (in the cloned repo):

```sh
echo 'deb http://deb.debian.org/debian trixie-backports main' | sudo tee /etc/apt/sources.list.d/backports.list
sudo apt-get update && sudo apt-get install -y python3-venv git curl ca-certificates
sudo apt-get install -y -t trixie-backports libxrt-npu2 python3-xrt
python3 -m venv --system-site-packages .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python tools/prepare_model.py work/ --convert
python -m server --model-dir work/model --backend cpu        # or: --backend npu --artifacts work/artifacts
# in a second terminal: examples/layout.sh examples/page.png
```

If `python -c "import pyxrt"` fails, use the containers above. Building the NPU design needs the toolchain image in every case.

Tests without an NPU (in the venv): `python -m pytest -q tests`.

## Limits

- XDNA1 only; verified on one Ryzen 5 7640U laptop. XDNA2 is untested.
- A hung NPU design needs a reboot. Never reset the PCI device or reload `amdxdna` ([docs/safety.md](docs/safety.md)).
- Only one NPU program runs at a time, and at most 6 can be loaded ([Who runs what](#who-runs-what)).
- Static batch-1 shapes only (layout 640x640; Whisper 1536 padded / 1500 valid); parts of each model stay on the CPU.
- The server binds `127.0.0.1` with no authentication; do not expose it. Full limits list: [docs/safety.md](docs/safety.md).

## Examples and docs

- [examples/whisper-encoder/](examples/whisper-encoder/README.md) — int8 Whisper-large encoder on XDNA1 (library, build, and lab scripts).
- [examples/qwen3-embedding/](examples/qwen3-embedding/README.md) — bf16 Qwen3-Embedding-0.6B on XDNA1.
- [docs/benchmarks.md](docs/benchmarks.md) — full tables, accuracy, GEMM ceilings, backbone and array figures.
- [docs/whisper-encoder.md](docs/whisper-encoder.md) — Whisper stages, DMA notes, negative results, validation, build detail.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — engine design (implicit GEMM, memory tile, static planner).
- [docs/custom-graph.md](docs/custom-graph.md) — run your own small CNN: layer list, weights, worked PyTorch example.
- [docs/api.md](docs/api.md) — HTTP server endpoints (`/health`, `/v1/models`, `/v1/layout`, `/v1/ocr`).
- [docs/toolchain.md](docs/toolchain.md) — container toolchain and running the server in Docker.
- [docs/safety.md](docs/safety.md) — hang recovery rules and full operational limits.
- [docs/xdna1/](docs/xdna1/README.md) — peak, roofline, levers, and hardware bounds.
- [docs/history.md](docs/history.md) — older tests and superseded numbers, with dates.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Redistributions must keep copyright notices, the NOTICE file (credit to Hydr0neFN), and mark changed files. See [CITATION.cff](CITATION.cff) for optional citation info.

Two kernel files derived from mlir-aie (`kernels/aie2/conv_i8.cc`, `kernels/aie2/conv_bf16.h`) keep Apache-2.0 WITH LLVM-exception ([LICENSES/LLVM-exception.txt](LICENSES/LLVM-exception.txt)).
Third-party parts (mlir-aie, the docling model, whisper-xdna, FastFlowLM, mlir-air under MIT in [LICENSES/MIT.txt](LICENSES/MIT.txt)) are listed in [NOTICE](NOTICE). Model weights are not included and keep their own license.

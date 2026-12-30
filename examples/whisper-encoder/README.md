# Whisper-large encoder (int8) on XDNA1

Runs the 32-layer int8 encoder of Whisper-large (Breeze-ASR-25, 1280 hidden, 20 heads, 1500 tokens per 30 s window) on an AMD XDNA1 NPU (`npu1`).
The library and build in this folder reproduce `c23b`. The folders `c24a/`, `c25a/` and `c26a/` hold the lab scripts of the later steps. Live: NPU service `c27a` with encoder artifact `c26a`.

![Whisper-large encoder CPU vs NPU c26a: wall time and host CPU time per 30 s window](../../docs/img/whisper-cpu-vs-npu.png)

*NPU Whisper (`c26a`) frees ~98.7 % of host CPU (~13 to 0.17 CPU-s per window) and runs in 2.26 vs 3.5 s per window. While it encodes, the package draws 13.7 to 14.1 W (31.4 J per window). No CPU arm was measured with that power method; an older power pair is in [docs/history.md](../../docs/history.md).*

## Pipeline split

![Whisper-large pipeline split from CPU frontend through NPU encoder to CPU decoder](../../docs/img/encoder-split.png)

In the library of this folder (`c23b`), only the 32 encoder layers run on the NPU. The host uses numpy and `pyxrt` only, and handles the convolution stem, `ln_post`, one weight copy per layer, and 4 pad-row clears per layer.
Since `c24a`, the live service also runs the convolution stem on the NPU (bf16 GEMM rounds in context X; code in `c24a/`). The chart shows the live split.

## Step history

![Whisper NPU step history for wall time and host CPU-seconds from c20f to c26a](../../docs/img/whisper-offload-steps.png)

*Wall time drops from 2.69 to 2.26 s per window and host CPU from 0.61 to 0.17 CPU-s per window (`c22a` has no host CPU-s value). The steps `c20f` to `c23b` are bit-identical (53/53). `c24a` changes the output: 0/53 windows are bit-identical to `c23b`, and the character error rate goes from 0.74 % to 0.97 % (+0.23 pp, limit +0.3). `c25a` and `c26a` are bit-identical to `c24a` (53/53).*

## Stage breakdown

![Time per stage for c20f, c23a and c26a](../../docs/img/whisper-stages.png)

*DMA layout removes 177 ms/window of host pack and unpack, and putting FC2 inside context X saves 80 ms/window (median of 51 requests, round 2). In `c26a`, FC2 runs on 20 cores and takes 585 instead of 705 ms/window.*

## Build and run

Shortest path. Full options, file inventory, DMA descriptor notes, and negative results are in [../../docs/whisper-encoder.md](../../docs/whisper-encoder.md).

```sh
# 1. Download and pack Breeze-ASR-25 weights (3.1 GB, SHA-256 checked)
python3 examples/whisper-encoder/prepare_weights.py work/whisper

# 2. Build xclbins and instruction streams in the toolchain container (docs/toolchain.md)
BUILD=build tools/dk.sh python3 examples/whisper-encoder/build.py

# 3. Collect the artifact directory
python3 examples/whisper-encoder/make_artifact.py --build build --weights work/whisper/weights --out work/whisper/artifact

# 4. Encode one 30 s window on the NPU
python3 examples/whisper-encoder/encode_window.py work/whisper/artifact --wav speech.wav --runs 3
```

If a run hangs, `Hang` is raised. Stop all NPU work, do not retry, and read [../../docs/safety.md](../../docs/safety.md).

## Checks and validation

Run checks without an NPU:

```sh
python3 examples/whisper-encoder/chk_layout.py             # expects LAYOUT PASS
python3 examples/whisper-encoder/chk_layout.py --negative  # expects LAYOUT FAIL for 4 mutations
python3 -m pytest tests/test_whisper_example.py            # 4 unit tests with fake pyxrt
```

On hardware (2026-12-19, against the `c23b` service, which was live then), the clean-clone build matches the `c23b` instruction streams byte for byte, weight packing is byte-identical on all 32 layers, and 5 test windows match the `c23b` service output with max abs diff 0 (wall time 2.40 to 2.51 s median of 3 runs). The live `c26a` artifact differs from `c23b` in every xclbin and instruction stream, and its output differs since `c24a`. Full table: [../../docs/whisper-encoder.md](../../docs/whisper-encoder.md).

## Limits

- XDNA1 only, verified on one Ryzen 5 7640U laptop (53 windows of Mandarin speech).
- Fixed shape per request (1536 padded rows, 1500 valid); int8 output. Relative RMS to the fp32 CPU encoder was about 0.146 for `c23b` (2026-12-19); no RMS was measured for `c24a` and later.
- The chain uses 3 of 6 hardware contexts (A, X, E3f) from `c23a` to `c26a`. `c23b` only cut the reservation from 4 to 3. FC2 leaves context X in FC2 config, so the next launch must switch contexts.
- A hung design needs a reboot ([../../docs/safety.md](../../docs/safety.md)). Full limits: [../../docs/whisper-encoder.md](../../docs/whisper-encoder.md).

## Later steps: lab scripts of `c24a` to `c26a` (experimental)

Experimental: kept for reference, not tested outside the machine that built the artifacts.

These folders hold the lab scripts that built the live artifacts, copied as used. Private paths were replaced with variables and internal project names were removed from comments and manifest notes; nothing else changed. They are not wired into `build.py`, and they need the earlier lab tree described below.

| folder | step | files |
|---|---|---|
| [c24a/](c24a/) | conv stem (conv1 + GELU, conv2 stride 2 + GELU) on the NPU as bf16 GEMM rounds in context X; output changes (CER +0.23 pp) | `npu_enc_i8f.py` (host side, `_frontend_npu`), `fe_patch.py`, `fe_build.py`, `bld.sh`, `mkart.sh` |
| [c25a/](c25a/) | every context 5 columns wide from column 0 (compute stays in columns 1 to 4); bit-identical | `w5shift.py`, `mkart_w5.py`, `dkb.sh`, `patch_cols5.py` (lets `aiecc` see 5 columns on `npu1`) |
| [c26a/](c26a/) | FC2 on 20 GEMM cores, column 0 included, inside context X; bit-identical; 585 instead of 705 ms/window | `f5_prog.py`, `f5_build.py`, `x5b.py`, `x5make.py`, `cdo.py`, `mkmerge5.py`, `bld.sh`, `mkart.sh` |

Container mounts in the scripts (the scrubbed scripts take them from variables):

- `/w` = the engine tree. The scripts mount this repository there (`ROOT`). The lab tree also had the program modules (`two_prog*`, `core*`, `t0f_two_prog`) under `tfm/`; this repository has them in [programs/](programs/).
- `/c` = the earlier Whisper lab tree (`C20W`): `c20w_prog` (its constants `ID_BASE`, `NULL_OFF`, `NU`, `QD` are also in `programs/c20f_prog.py`) and `build/c20f_fc2/work/g.o` (the GEMM kernel object of the `fc2` build). For `dkb.sh`, `/c` is `C20B`, the toolchain patched with `patch_cols5.py`.
- `/c3` = `C3`, the folder of the FC2 `F_rb` build `frb_build.py` and `mkmerge.py` (`programs/c2a_prog.py` and `fc2_in_x.py` do the same jobs in this repository; the lab files are not published).
- `MODELS` = the artifact folder (default `~/models`). Image `npucnn:v150` is the lab toolchain image; it was not checked against `npucnn:pub`.
- `x5b.py` imports `w5shift`: run it with `PYTHONPATH=../c25a`.
- `c24a/npu_enc_i8f.py` is a subclass of `NpuEncoderI8` in the service module `npu_enc_i8.py`, which is not published. The host library of this folder (`whisper_encoder.py`) does the same job for `c23b`, with the stem on the CPU.

## Credits

- [whisper-xdna](https://github.com/drakosha/whisper-xdna) (MIT): starting point and frontend `im2col`.
- [FastFlowLM](https://github.com/ROCm/FastFlowLM) (MIT): ideas only (DMA attention layout, K transpose in loads).
- [mlir-air](https://github.com/Xilinx/mlir-air) (MIT): matmul template and `exp_diff16` in `kernels/e3f_fa.cc`.
- [mlir-aie](https://github.com/Xilinx/mlir-aie) (Apache-2.0 WITH LLVM-exception): GEMM and row-op kernels.
- [Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) (Apache-2.0): weights, not included.

Full notices: [../../NOTICE](../../NOTICE) and [../../LICENSES/](../../LICENSES/).

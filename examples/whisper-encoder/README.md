# Whisper-large encoder (int8) on XDNA1

Runs the 32-layer int8 encoder of Whisper-large (Breeze-ASR-25, 1280 hidden, 20 heads, 1500 tokens per 30 s window) on an AMD XDNA1 NPU (`npu1`); live build `c23b`.

![Whisper-large encoder CPU vs NPU c23b: wall time, host CPU time, and package power](../../docs/img/whisper-cpu-vs-npu.png)

*NPU Whisper (`c23b`) frees ~97 % of host CPU (~13 to 0.40 CPU-s/window), cuts package power from 43.1 to 18.7 W, and runs in 2.40 vs 3.5 s/window.*

## Pipeline split

```mermaid
flowchart LR
    fe["CPU frontend<br/>(log-mel + conv stem)"]
    npu["NPU encoder<br/>(32 layers, int8, c23b)"]
    dec["CPU decoder<br/>(outside this example)"]
    fe --> npu --> dec
```

Only the 32 encoder layers run on the NPU. The host uses numpy and `pyxrt` only, and handles the convolution stem, `ln_post`, one weight copy per layer, and 4 pad-row clears per layer.

## Step history

![Whisper NPU step history for wall time and host CPU-seconds from c20f to c23b](../../docs/img/whisper-offload-steps.png)

*Wall time drops from 2.69 to 2.40 s/window and host CPU from 0.61 to 0.40 CPU-s/window (`c22a` has no host CPU-s value); every step produces bit-identical output on 53/53 windows.*

## Stage breakdown

![Time per stage for c20f and c23a](../../docs/img/whisper-stages.png)

*DMA layout removes 177 ms/window of host pack and unpack, and putting FC2 inside context X saves 80 ms/window (median of 51 requests, round 2).*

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

On hardware, the clean-clone build matches the live instruction streams byte for byte, weight packing is byte-identical on all 32 layers, and 5 test windows match the live service output with max abs diff 0 (wall time 2.40 to 2.51 s median of 3 runs). Full table: [../../docs/whisper-encoder.md](../../docs/whisper-encoder.md).

## Limits

- XDNA1 only, verified on one Ryzen 5 7640U laptop (53 windows of Mandarin speech).
- Fixed shape per request (1536 padded rows, 1500 valid); int8 output (relative RMS to fp32 CPU about 0.146).
- `c23a` uses 3 of 6 hardware contexts (`c23b` uses one fewer). FC2 leaves context X in FC2 config, so the next launch must switch contexts.
- A hung design needs a reboot ([../../docs/safety.md](../../docs/safety.md)). Full limits: [../../docs/whisper-encoder.md](../../docs/whisper-encoder.md).

## Credits

- [whisper-xdna](https://github.com/drakosha/whisper-xdna) (MIT): starting point and frontend `im2col`.
- [FastFlowLM](https://github.com/ROCm/FastFlowLM) (MIT): ideas only (DMA attention layout, K transpose in loads).
- [mlir-air](https://github.com/Xilinx/mlir-air) (MIT): matmul template and `exp_diff16` in `kernels/e3f_fa.cc`.
- [mlir-aie](https://github.com/Xilinx/mlir-aie) (Apache-2.0 WITH LLVM-exception): GEMM and row-op kernels.
- [Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) (Apache-2.0): weights, not included.

Full notices: [../../NOTICE](../../NOTICE) and [../../LICENSES/](../../LICENSES/).

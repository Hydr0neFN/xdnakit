# Whisper-large encoder (int8) on the XDNA1 NPU

This example runs the encoder of Whisper-large (32 layers, hidden size 1280, 20 heads, 1500 tokens per 30 s window) on an AMD XDNA1 NPU (`npu1`, Ryzen 7040 class).
The model is the public Breeze-ASR-25 (a Whisper-large-v2 fine-tune). Only the encoder runs here. The decoder is not part of this example.
The host code is numpy and `pyxrt` only.

Each layer runs as 6 NPU launches on 3 hardware contexts. The host does not touch the data between the launches.
The host only does the convolution stem, `ln_post`, one weight copy per layer (in a helper thread), and 4 pad-row clears per layer.

Status: the programs, the weight conversion and the host library are checked against the live service they come from (see "Checks"):
all instruction streams and all 32 layers of packed weights are byte-identical, and the host library of this folder gives bit-identical output
on the NPU for 5 windows.

## Measured numbers

Machine: Ryzen 5 7640U laptop, XDNA1, 2026-12-19. The test used 53 audio windows of 30 s, 2 rounds per artifact.
The artifacts were measured against each other in one session on an idle machine. Batch size 1.
The outputs of the 5 artifacts are bit-identical (53 of 53 windows, in both rounds, each artifact against the one before it).

| artifact | change | s per window (client median) | host CPU-s per window |
|---|---|---|---|
| c20f | baseline: host packs Q, K, V and unpacks O around the attention | 2.69 | 0.61 |
| c21f | pack and unpack moved into the DMA descriptors | 2.58 | 0.43 |
| c22a | K transpose moved into the matrix-multiply loads | 2.50 | 0.43 |
| c22c | leaner host frontend (same output bits) | 2.48 | 0.40 |
| c23a | FC2 runs inside the hardware context of the QKV and FC1 passes (one context fewer) | 2.40 | 0.40 |

From c20f to c23a: -10.8 % wall time and -34 % host CPU time. The last step (c22c to c23a) is -3.3 % wall time (2.481 to 2.398 s in round 1,
2.482 to 2.400 s in round 2) and faster in 53 of 53 windows in both rounds. Its host CPU time is the same (cgroup: 0.405 to 0.403 CPU-s per window).
All numbers are in [../../docs/img/figures.json](../../docs/img/figures.json).

![Whisper-large encoder on XDNA1: seconds per 30 s window for c20f 2.69, c21f 2.58, c22a 2.50, c22c 2.48, c23a 2.40](../../docs/img/whisper-steps.png)

![Whisper-large encoder on XDNA1: host CPU-seconds per window for c20f 0.61, c21f 0.43, c22a 0.43, c22c 0.40, c23a 0.40](../../docs/img/whisper-cpu.png)

Time per stage of one window (median of 51 requests, NPU journal of round 2):

| stage | c20f (ms) | c22c (ms) | c23a (ms) |
|---|---|---|---|
| frontend (host: convolution stem) | 97 | 82 | 82 |
| layer norm + QKV (NPU) | 430 | 424 | 424 |
| attention, with host pack and unpack | 657 (pack 149, NPU 480, unpack 28) | 479 (pack 1, NPU 477, unpack 1) | 477 (pack 1, NPU 475, unpack 1) |
| O-projection, FC1, FC2 (NPU) | 1471 | 1463 | 1384 |
| other (layer-weight waits, X copy, `ln_post`; the rest of the total) | 35 | 32 | 33 |
| total | 2690 | 2480 | 2400 |

The c20f and c22c columns come from their own A/B sessions, the c23a column from the c22c/c23a session (in that session c22c gave 478 ms for attention,
1463 ms for O-projection, FC1 and FC2). Differences of 1 to 3 ms between sessions are noise.

![Time per stage: frontend, layer norm and QKV, attention, O-projection, FC1 and FC2 for c20f and c23a](../../docs/img/whisper-stages.png)

Two steps give the gain. In c21f and later the host pack and unpack of the attention stage (177 ms of wall time and about 0.23 CPU-s per window in c20f) are gone.
In c23a the FC2 launch takes 705 ms per window instead of 785 ms (median of 51 requests; c22c in the same session: 785 ms),
because the chain has one context switch less per layer. The other passes of the O-projection, FC1 and FC2 stage (1.38 s together) did not change.

## How it works

### Data flow of one layer

```mermaid
flowchart LR
    subgraph before["c20f: host in the loop"]
        direction LR
        a1[LN1 + quantise<br/>NPU] --> a2[QKV int8<br/>NPU]
        a2 --> h1[/host: read back, pack<br/>Q, K^T, V tiles/]
        h1 --> a3[attention E3d<br/>NPU]
        a3 --> h2[/host: unpack O<br/>to row-major/]
        h2 --> a4[O-proj, LN2<br/>NPU]
        a4 --> a5[FC1 + GELU<br/>NPU] --> a6[FC2 + residual<br/>NPU]
    end
    subgraph after["c21f and later: layout in the DMA descriptors (c23a: FC2 in context X)"]
        direction LR
        b1[LN1 + quantise<br/>NPU] --> b2[QKV int8<br/>NPU]
        b2 -->|"DMA BDs gather Q, K, V<br/>(K transposed in the matmul load)"| b3[attention E3f<br/>NPU]
        b3 -->|"DMA BDs write O row-major"| b4[O-proj, LN2<br/>NPU]
        b4 --> b5[FC1 + GELU<br/>NPU] --> b6[FC2 + residual<br/>NPU, in context X]
    end
```

In c20f the host reads the QKV output, repacks it into the tile layout of the attention kernel, starts the kernel, and repacks the O result.
In c21f the attention program reads Q, K and V straight from the QKV output buffer and writes O straight into the buffer of the next pass.

### Layout in the DMA descriptors (c21f)

The shim and memory-tile buffer descriptors (BDs) carry the dimension lists that did the host pack and unpack before:

- Q, K, V gather: the memory-tile MM2S BDs and the shim MM2S BDs walk the row-major QKV output with strided dimension lists (per head, per 64-key tile).
- O scatter: the shim S2MM BD writes O into the row-major `[1536][1280]` bf16 buffer of the next pass.
- The number of valid keys in the last block (1500 - 23 x 64 = 28) comes from a block counter in the kernel and not from a 64-byte tile header.
- The shim task queue has depth 4. The K and V tasks are throttled to 2 outstanding per channel with MM2S tokens. Every token has exactly one wait.
- The 36 pad rows (1500 to 1535) of Q, K, V and O are cleared by the host once per layer. This matters: a masked key still gets a probability of about 2^-90, not 0, so the V pad rows must be 0 for bit-identical output.

[chk_layout.py](chk_layout.py) checks this layout without an NPU (see "Check the layout" below).

### K transpose in the matmul loads (c22a)

The first version of the DMA layout (c21f) was slower in the attention kernel: 565 ms instead of 464 ms per window.
Probes showed that the cause was the in-place K transpose pass in the core, not the strided DMAs
(E3f run: 16.31 ms; without the transpose 13.96 ms; E3d with host layout 13.86 ms).
The kernel option `-DE3F_TR=5` transposes each K vector in the register as the QK matmul loads it. One E3f run then takes 13.78 ms.
The kernel is in [kernels/e3f_fa.cc](kernels/e3f_fa.cc).

### Leaner frontend (c22c)

The convolution stem uses the same GEMM as before. The `im2col` matrix is now filled from a persistent padded buffer. The output bits are the same.
The frontend went from 98 ms to 84 ms of wall time and from 0.196 to 0.168 CPU-s in a micro-benchmark (0 differing values on 53 windows).

### FC2 inside the X context (c23a)

FC1 and FC2 were separate hardware contexts (X and F). Their xclbins have byte-identical core ELFs. They differ only in
where the A re-block happens (core DMA in F, memory-tile DMA in X), in the stream switches, in the shim mux and in the memory-tile DMA setup.

1. [programs/c2a_prog.py](programs/c2a_prog.py) builds the FC2 program with the A re-block in the memory tile ("F_rb", as in X). Its core tiles are then identical to those of X.
   Its instruction stream is the same bytes as the old FC2 stream.
2. [fc2_in_x.py](fc2_in_x.py) reads the init CDO of X and of F_rb. It writes a prelude of 443 register writes (3522 words):
   reset all 48 memory-tile DMA channels, write the stream-switch and shim-mux registers that differ, write the F_rb memory-tile BDs and lock values,
   start the memory-tile queues. The prelude and the FC2 stream (2340 ops) are one instruction stream, `fc2_insts.bin`.
3. The host runs that stream on context X (`self.X.run(self.ix["fc2"], ...)`). The F context is not opened. The chain uses 3 of the 6 hardware contexts.

There is no postlude that puts X back. The firmware reloads the configuration of X when the next launch switches to X. Measured on the device:
after a deliberate change of the memory-tile BDs of X, the QKV output differed in 11.7 MB; after one launch on context A it was equal to the clean output again.
So fc2 must always be followed by a launch on another context. The layer loop does this (next layer norm on A, or the first layer norm of the next window).
A program that starts an X pass right after fc2 gets wrong data.

## Negative results

- Convolution stem as 3 strided GEMMs ("C3", artifact c22b): -0.7 % wall time and -8 % host CPU, but the quality gate failed.
  The int8 chain amplifies a relative change of 1.5e-7 in the frontend to about 8 % relative change of the encoder output.
  The character error rate changed by +0.57 percentage points (95 % interval +0.11 to +1.07) against the CPU decode. The limit was +0.3. Not used.
  Both variants are equally far from the bf16 encoder (relative error 0.111, cosine 0.9937). c22c keeps the old numerics and is bit-identical.
- FastFlowLM (see Credits) has the attention-in-descriptors design, but it targets XDNA2 (`npu2`). Its kernels and xclbins do not run on XDNA1.
  This example is a new implementation for XDNA1. Only the ideas were taken.
- c23a needs no merged xclbin. An earlier plan for "FC2 in the QKV context" expected a merged xclbin with runtime BD and lock changes (estimate -0.07 s per window).
  The prelude does the runtime changes in the instruction stream. Measured: -0.082 s per window at the client.

## Files

| file | content |
|---|---|
| [prepare_weights.py](prepare_weights.py) | downloads Breeze-ASR-25 `model.safetensors` (pinned revision, SHA-256 check) and packs the encoder weights |
| [pack_weights.py](pack_weights.py) | weight packing: int8 QKV, O and FC1 tiles with per-channel scales, bf16 FC2 tiles, layer-norm parameters |
| [programs/](programs/) | IRON/MLIR program generators for the 6 passes (`e3f_prog.py`, `c2a_prog.py`, `c20f_prog.py`, `t3b_prog.py`, `t3e_prog.py`, `t0f_two_prog.py` and the files they build on) |
| [kernels/](kernels/) | AIE2 kernels: `gemm_t0f.cc`, `rowop_t0f.cc`, `conv_t0f.h`, `e3f_fa.cc` |
| [build.py](build.py) | builds the xclbins and instruction streams in the toolchain container |
| [fc2_in_x.py](fc2_in_x.py) | builds the FC2 instruction stream for context X (prelude + FC2 stream) from the init CDOs of the `qkv` and `fc2` builds |
| [make_artifact.py](make_artifact.py) | collects the build outputs and the weights into one artifact directory with `manifest.json` (sizes, offsets, sha256) |
| [whisper_encoder.py](whisper_encoder.py) | the host encoder (library): `pyxrt`, one class, 6 launches per layer on 3 contexts |
| [encode_window.py](encode_window.py) | command line: encode one 30 s log-mel window and print the timing |
| [chk_layout.py](chk_layout.py) | CPU check of the DMA layout against the host pack and unpack |

The shared kernels `ln_vendor.h` and `bf16_limbs.h` come from [../../kernels/aie2/transformer/](../../kernels/aie2/transformer/).
This repository does not include `.xclbin` files or weights.

## Build and run

1. Prepare the weights on the host (needs `numpy`; the download is 3.1 GB, the file is checked against its SHA-256):

   ```sh
   python3 examples/whisper-encoder/prepare_weights.py work/whisper
   ```

   Add `--limit-rate 7500k` to cap the download speed (bytes per second, `k` or `m` suffix). Default: no limit.
   To use a local copy of the file: `--safetensors /path/to/model.safetensors`.
   This writes `work/whisper/weights/{x1.bin,x2.bin,frontend.npz}`.

2. Build the xclbins in the toolchain container (see [../../docs/toolchain.md](../../docs/toolchain.md)). No NPU is needed:

   ```sh
   BUILD=build tools/dk.sh python3 examples/whisper-encoder/build.py
   ```

   This writes `build/whisper_encoder/<name>/{final.xclbin,insts.bin,design.mlir}` for `lnq`, `ln`, `rqo`, `qkv`, `fc1`, `fc2` and `e3f`,
   then `build/whisper_encoder/fc2x/insts.bin` (FC2 inside context X, from the `qkv` and `fc2` builds, no compiler needed).
   The xclbin of `fc2` is only a source for its configuration; it is not part of the artifact.
   Add names to build only some of them (`fc2x` needs `qkv` and `fc2` built first), `--dry` to only generate the MLIR.

3. Collect the artifact:

   ```sh
   python3 examples/whisper-encoder/make_artifact.py --build build --weights work/whisper/weights --out work/whisper/artifact
   ```

4. Encode one window on the NPU (needs `pyxrt`; the chain uses 3 of the 6 hardware contexts, so stop other NPU users first):

   ```sh
   python3 examples/whisper-encoder/encode_window.py work/whisper/artifact --wav speech.wav --runs 3
   ```

   It prints the wall time, the host CPU time, the sections and the sha256 of the output for each run.
   Two runs of one window must give the same hash. The first run is a warm-up.
   Use `--mel mel.npy` for a float32 `[80, 3000]` log-mel file, or `--synthetic` for timing only. `--wav` needs `transformers`.

If a run does not complete, `Hang` is raised. Stop all NPU work, do not retry, and read [../../docs/safety.md](../../docs/safety.md).

## Check the layout without an NPU

```sh
python3 examples/whisper-encoder/chk_layout.py             # expects LAYOUT PASS
python3 examples/whisper-encoder/chk_layout.py --negative  # mutates 4 dimension lists, expects LAYOUT FAIL for each
python3 -m pytest tests/test_whisper_example.py            # layout, buffer sizes, weight packing, launch order with a fake pyxrt
```

## Checks

What was run, and where:

| Check | Result |
|---|---|
| `build.py` in the public toolchain image (`npucnn:pub`, mlir-aie 1.5.0), all 7 designs and `fc2x` | The MLIR text equals the MLIR of the live build, except the names of the SSA temporaries (`%lvN`). The instruction streams `lnq`, `ln`, `rqo`, `qkv`, `fc1`, `e3f` and `fc2x` (the FC2-in-X stream of c23a, 97 984 bytes) are byte-identical to the live ones, and so is the `fc2` stream (it is the body of `fc2x`). The init CDO of `fc2` (F_rb) is byte-identical to the live build. The 3 xclbins of the artifact (`lnq`, `qkv`, `e3f`) have the same size as the live ones and differ in 76 to 81 bytes (identifiers and time stamps). The core ELFs of `qkv` and `fc2` are identical (16 files, checked by `build.py fc2x`) |
| `chk_layout.py` | `LAYOUT PASS`: 20 heads x 24 K/V tiles, Q of 4 columns, O row-major. The 4 mutated dimension lists all give `LAYOUT FAIL` |
| `prepare_weights.py --safetensors` on the real Breeze-ASR-25 file (all 32 layers; the sha256 of the file is the pinned one) | `x1.bin` and `x2.bin` are byte-identical to the live ones (sha256 compared); the frontend weights equal the live ones. The download path of the script was not run in this check |
| `python -m pytest -q tests/test_whisper_example.py` | 4 tests: buffer sizes equal the live manifest; layout checker; packing is deterministic and keeps a fixed hash; host library with a fake `pyxrt` (launch order A X E A X X per layer, no context F, pad rows flushed, no Q/K/V read-back) |
| Host library on the NPU: `encode_window.py` from this folder, on an artifact made by `build.py`, `prepare_weights.py` and `make_artifact.py` | 5 windows of the 53-window test set (4 different recordings), 3 runs each. The output (float32 [1500, 1280]) has the same sha256 as the output of the live service code on the live artifact (maximum absolute difference 0), and the same sha256 as the earlier v3 chain. The 3 runs of a window have one hash. Wall time per window (median of 3 runs, first run is the warm-up and included): 2.40 to 2.51 s |

## Limits

- XDNA1 only. One verified machine. The numbers are for 53 windows of Mandarin speech; spontaneous or noisy speech, other languages and long files were not tested.
- The chain takes 3 of the 6 hardware contexts and leaves 3 for other programs.
- FC2 leaves context X in the FC2 configuration (see "FC2 inside the X context"). The next launch must be on another context. The host library does this; a program that adds its own X launch after fc2 must add a launch on A in between.
- One window per request, fixed shapes (1536 padded rows, 1500 valid).
- The output is the int8 chain, not the bf16 encoder (relative RMS to the fp32 CPU encoder about 0.146). The text-error gate and its method are in
  [../../docs/xdna1/end-to-end.md](../../docs/xdna1/end-to-end.md) section 4. c23a is bit-identical to c22c and so to the v3 chain (53 of 53 windows), and v3 is bit-identical to the E3c output that passed the gate there.
- The host frontend is fp32 on the CPU (about 0.17 CPU-s per window). A change of its numbers needs a new text-error gate (see "Negative results").
- A hung design needs a reboot ([../../docs/safety.md](../../docs/safety.md)).
- An xclbin built by another toolchain build is a different file with the same behaviour; the instruction streams are the same bytes.

## Credits

- [whisper-xdna](https://github.com/drakosha/whisper-xdna) (MIT, Copyright (c) 2026 Mikhail Kostryukov): the encoder of this example started from that project. The frontend `im2col` follows it.
- [FastFlowLM](https://github.com/ROCm/FastFlowLM) (MIT, Copyright (c) 2026 Advanced Micro Devices, Inc.): ideas only. The attention layout in the DMA descriptors and the K transpose inside the matmul loads come from reading its XDNA2 designs.
- [mlir-air](https://github.com/Xilinx/mlir-air) (MIT, Copyright (C) 2025 Advanced Micro Devices, Inc.): the matmul template and `exp_diff16` in `kernels/e3f_fa.cc`.
- [mlir-aie](https://github.com/Xilinx/mlir-aie) (Apache-2.0 WITH LLVM-exception): the GEMM and row-operation kernels derive from it.
- [Breeze-ASR-25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) (Apache-2.0): the model weights, not included.

The full list and license texts: [../../NOTICE](../../NOTICE) and [../../LICENSES/](../../LICENSES/).

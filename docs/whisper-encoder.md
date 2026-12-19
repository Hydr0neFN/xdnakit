# Whisper-large encoder (int8) details

Full reference for [../examples/whisper-encoder/README.md](../examples/whisper-encoder/README.md).
Machine: Ryzen 5 7640U laptop, XDNA1 (`npu1`), 2026-12-19.

## Step history and measurements

53 audio windows of 30 s, 2 rounds per artifact, batch size 1, idle machine.
The outputs of every step are bit-identical (53 of 53 windows, in both rounds).

### CPU vs NPU (live build `c23b`)

| Metric | CPU encoder | NPU encoder (`c23b`) |
|---|---|---|
| Wall time per 30 s window | 3.5 s | 2.40 s |
| Host CPU-s per 30 s window | ~13 | 0.40 |
| Package power while encoding | 43.1 W | 18.7 W |

### Artifact history (`c20f` to `c23b`)

| artifact | change | s per window (client median) | host CPU-s per window |
|---|---|---|---|
| c20f | baseline: host packs Q, K, V and unpacks O around attention | 2.69 | 0.61 |
| c21f | pack and unpack moved into DMA descriptors | 2.58 | 0.43 |
| c22a | K transpose moved into matrix-multiply loads | 2.50 | 0.43 (earlier table); omitted in `c23b` plot series |
| c22c | leaner host frontend (same output bits) | 2.48 | 0.40 |
| c23a | FC2 runs inside the hardware context of QKV and FC1 (one context fewer) | 2.40 | 0.40 |
| c23b | live build: same speed as `c23a`, one fewer NPU context | 2.40 | 0.40 |

From `c20f` to `c23a`: -10.8 % wall time and -34 % host CPU time.
The step from `c22c` to `c23a` is -3.3 % wall time (2.481 to 2.398 s in round 1, 2.482 to 2.400 s
in round 2) and faster in 53 of 53 windows in both rounds. Its host CPU time is unchanged
(cgroup: 0.405 to 0.403 CPU-s per window).

All plot numbers are in [img/figures.json](img/figures.json).

### Time per stage of one window

Median of 51 requests, NPU journal of round 2:

| stage | c20f (ms) | c22c (ms) | c23a (ms) |
|---|---|---|---|
| frontend (host: convolution stem) | 97 | 82 | 82 |
| layer norm + QKV (NPU) | 430 | 424 | 424 |
| attention, with host pack and unpack | 657 (pack 149, NPU 480, unpack 28) | 479 (pack 1, NPU 477, unpack 1) | 477 (pack 1, NPU 475, unpack 1) |
| O-projection, FC1, FC2 (NPU) | 1471 | 1463 | 1384 |
| other (layer-weight waits, X copy, `ln_post`; rest of total) | 35 | 32 | 33 |
| total | 2690 | 2480 | 2400 |

The `c20f` and `c22c` columns come from their own A/B sessions, and `c23a` from the `c22c`/`c23a`
session (in that session `c22c` gave 478 ms for attention and 1463 ms for O-projection, FC1 and
FC2). Differences of 1 to 3 ms between sessions are noise.

Two steps drive the gain:

- In `c21f` and later, host pack and unpack of the attention stage (177 ms wall time and about
  0.23 CPU-s per window in `c20f`) are gone.
- In `c23a`, the FC2 launch takes 705 ms per window instead of 785 ms (median of 51 requests;
  `c22c` in the same session: 785 ms), because the chain has one context switch less per layer.
  The other passes of the O-projection, FC1 and FC2 stage (1.38 s together) did not change.

## How it works

### Data flow of one layer (`c20f` vs `c21f`+)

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
    subgraph after["c21f and later: layout in DMA descriptors (c23a: FC2 in context X)"]
        direction LR
        b1[LN1 + quantise<br/>NPU] --> b2[QKV int8<br/>NPU]
        b2 -->|"DMA BDs gather Q, K, V<br/>(K transposed in matmul load)"| b3[attention E3f<br/>NPU]
        b3 -->|"DMA BDs write O row-major"| b4[O-proj, LN2<br/>NPU]
        b4 --> b5[FC1 + GELU<br/>NPU] --> b6[FC2 + residual<br/>NPU, in context X]
    end
```

In `c20f` the host reads the QKV output, repacks it into attention tiles, starts the kernel, and
repacks O. In `c21f` the attention program reads Q, K and V straight from the QKV output buffer
and writes O straight into the buffer of the next pass.

### Layout in the DMA descriptors (`c21f`)

The shim and memory-tile buffer descriptors (BDs) carry the dimension lists that replaced host
pack and unpack:

- Q, K, V gather: memory-tile MM2S BDs and shim MM2S BDs walk the row-major QKV output with
  strided dimension lists (per head, per 64-key tile).
- O scatter: the shim S2MM BD writes O into the row-major `[1536][1280]` bf16 buffer of the next
  pass.
- Valid keys in the last block (`1500 - 23 x 64 = 28`) come from a block counter in the kernel
  instead of a 64-byte tile header.
- The shim task queue has depth 4. K and V tasks are throttled to 2 outstanding per channel with
  MM2S tokens. Every token has exactly one wait.
- The 36 pad rows (1500 to 1535) of Q, K, V and O are cleared by the host once per layer. A masked
  key still gets a probability of about `2^-90`, not 0, so V pad rows must be 0 for bit-identical
  output.

[../examples/whisper-encoder/chk_layout.py](../examples/whisper-encoder/chk_layout.py) checks this
layout without an NPU.

### K transpose in the matmul loads (`c22a`)

The first DMA layout version (`c21f`) slowed the attention kernel: 565 ms instead of 464 ms per
window. Probes showed the cause was the in-place K transpose pass in the core, not the strided
DMAs (E3f run: 16.31 ms; without transpose 13.96 ms; E3d with host layout 13.86 ms).
Kernel option `-DE3F_TR=5` transposes each K vector in the register as the QK matmul loads it.
One E3f run then takes 13.78 ms. Kernel: [../examples/whisper-encoder/kernels/e3f_fa.cc](../examples/whisper-encoder/kernels/e3f_fa.cc).

### Leaner frontend (`c22c`)

The convolution stem uses the same GEMM as before. The `im2col` matrix is filled from a persistent
padded buffer with identical output bits. In a micro-benchmark the frontend went from 98 ms to
84 ms wall time and from 0.196 to 0.168 CPU-s (0 differing values on 53 windows).

### FC2 inside the X context (`c23a`)

FC1 and FC2 were separate hardware contexts (X and F). Their xclbins have byte-identical core ELFs
and differ only in where the A re-block happens (core DMA in F, memory-tile DMA in X), stream
switches, shim mux, and memory-tile DMA setup.

1. [../examples/whisper-encoder/programs/c2a_prog.py](../examples/whisper-encoder/programs/c2a_prog.py)
   builds FC2 with the A re-block in the memory tile (`F_rb`, as in X). Its core tiles match X and
   its instruction stream matches the old FC2 stream.
2. [../examples/whisper-encoder/fc2_in_x.py](../examples/whisper-encoder/fc2_in_x.py) reads the
   init CDOs of X and `F_rb`. It writes a prelude of 443 register writes (3522 words): reset all
   48 memory-tile DMA channels, update stream-switch and shim-mux registers, write `F_rb`
   memory-tile BDs and lock values, and start memory-tile queues. The prelude plus FC2 stream
   (2340 ops) form `fc2_insts.bin`.
3. The host runs that stream on context X (`self.X.run(self.ix["fc2"], ...)`). Context F is not
   opened, so the `c23a` chain uses 3 of the 6 hardware contexts.

There is no postlude to restore X. Firmware reloads X when the next launch switches contexts.
Measured on device: after deliberately altering X's memory-tile BDs, QKV output differed in
11.7 MB; after one launch on context A, it matched the clean output again. Therefore `fc2` must
always be followed by a launch on another context.

## Negative results

- Convolution stem as 3 strided GEMMs ("C3", artifact `c22b`): -0.7 % wall time and -8 % host
  CPU, but failed the quality gate. The int8 chain amplifies a relative change of `1.5e-7` in the
  frontend to about 8 % relative change at the encoder output. CER changed by +0.57 percentage
  points (95 % interval +0.11 to +1.07) against the CPU decode (limit: +0.3). Not used. Both
  variants are equally far from the bf16 encoder (relative error 0.111, cosine 0.9937). `c22c`
  keeps the old numerics and is bit-identical.
- FastFlowLM targets XDNA2 (`npu2`). Its kernels and xclbins do not run on XDNA1. Only the ideas
  were taken.
- `c23a` needs no merged xclbin. An earlier plan expected a merged xclbin with runtime BD and lock
  changes (estimate -0.07 s per window). The instruction-stream prelude measured -0.082 s per
  window at the client.

## File inventory

| file | content |
|---|---|
| [../examples/whisper-encoder/prepare_weights.py](../examples/whisper-encoder/prepare_weights.py) | downloads Breeze-ASR-25 `model.safetensors` (pinned revision, SHA-256 check) and packs encoder weights |
| [../examples/whisper-encoder/pack_weights.py](../examples/whisper-encoder/pack_weights.py) | packs int8 QKV, O and FC1 tiles with per-channel scales, bf16 FC2 tiles, layer-norm parameters |
| [../examples/whisper-encoder/programs/](../examples/whisper-encoder/programs/) | IRON/MLIR program generators for the 6 passes (`e3f_prog.py`, `c2a_prog.py`, `c20f_prog.py`, `t3b_prog.py`, `t3e_prog.py`, `t0f_two_prog.py` and helpers) |
| [../examples/whisper-encoder/kernels/](../examples/whisper-encoder/kernels/) | AIE2 kernels: `gemm_t0f.cc`, `rowop_t0f.cc`, `conv_t0f.h`, `e3f_fa.cc` |
| [../examples/whisper-encoder/build.py](../examples/whisper-encoder/build.py) | builds xclbins and instruction streams in the toolchain container |
| [../examples/whisper-encoder/fc2_in_x.py](../examples/whisper-encoder/fc2_in_x.py) | builds the FC2 instruction stream for context X (prelude + FC2 stream) from `qkv` and `fc2` init CDOs |
| [../examples/whisper-encoder/make_artifact.py](../examples/whisper-encoder/make_artifact.py) | collects build outputs and weights into one artifact directory with `manifest.json` (sizes, offsets, sha256) |
| [../examples/whisper-encoder/whisper_encoder.py](../examples/whisper-encoder/whisper_encoder.py) | host encoder library: `pyxrt`, one class, 6 launches per layer on 3 contexts |
| [../examples/whisper-encoder/encode_window.py](../examples/whisper-encoder/encode_window.py) | CLI: encode one 30 s log-mel window and print timing |
| [../examples/whisper-encoder/chk_layout.py](../examples/whisper-encoder/chk_layout.py) | CPU check of DMA layout against host pack and unpack |

Shared kernels `ln_vendor.h` and `bf16_limbs.h` come from
[../kernels/aie2/transformer/](../kernels/aie2/transformer/). This repository does not include
`.xclbin` files or weights.

## Full build and run

1. Prepare weights on the host (needs `numpy`; 3.1 GB download, SHA-256 checked):

   ```sh
   python3 examples/whisper-encoder/prepare_weights.py work/whisper
   ```

   Options: `--limit-rate 7500k` to cap download speed (`k` or `m` suffix; default: no limit),
   `--safetensors /path/to/model.safetensors` to use a local copy.
   Writes `work/whisper/weights/{x1.bin,x2.bin,frontend.npz}`.

2. Build xclbins in the toolchain container (see [toolchain.md](toolchain.md); no NPU needed):

   ```sh
   BUILD=build tools/dk.sh python3 examples/whisper-encoder/build.py
   ```

   Writes `build/whisper_encoder/<name>/{final.xclbin,insts.bin,design.mlir}` for `lnq`, `ln`,
   `rqo`, `qkv`, `fc1`, `fc2` and `e3f`, then `build/whisper_encoder/fc2x/insts.bin`. The `fc2`
   xclbin is only a configuration source and is not part of the artifact. Pass names to build a
   subset (`fc2x` needs `qkv` and `fc2` first), or `--dry` to only generate MLIR.

3. Collect the artifact:

   ```sh
   python3 examples/whisper-encoder/make_artifact.py --build build --weights work/whisper/weights --out work/whisper/artifact
   ```

4. Encode one window on the NPU (needs `pyxrt`; stop other NPU users first if contexts are full):

   ```sh
   python3 examples/whisper-encoder/encode_window.py work/whisper/artifact --wav speech.wav --runs 3
   ```

   Prints wall time, host CPU time, sections, and output sha256 for each run. Two runs of one
   window must produce the same hash. First run is warm-up. Use `--mel mel.npy` for a float32
   `[80, 3000]` log-mel file, or `--synthetic` for timing only. `--wav` needs `transformers`.

If a run hangs, `Hang` is raised. Stop all NPU work, do not retry, and read [safety.md](safety.md).

## Checks without an NPU

```sh
python3 examples/whisper-encoder/chk_layout.py             # expects LAYOUT PASS
python3 examples/whisper-encoder/chk_layout.py --negative  # mutates 4 dimension lists, expects LAYOUT FAIL for each
python3 -m pytest tests/test_whisper_example.py            # layout, buffer sizes, weight packing, fake pyxrt launch order
```

## Full validation table

| Check | Result |
|---|---|
| `build.py` in public toolchain image (`npucnn:pub`, mlir-aie 1.5.0), all 7 designs and `fc2x` | MLIR text equals live build except SSA temporary names (`%lvN`). Instruction streams `lnq`, `ln`, `rqo`, `qkv`, `fc1`, `e3f` and `fc2x` (97 984 bytes) are byte-identical to live ones, as are `fc2` stream and `fc2` (`F_rb`) init CDO. The 3 artifact xclbins (`lnq`, `qkv`, `e3f`) match live size and differ in 76 to 81 bytes (identifiers and timestamps). Core ELFs of `qkv` and `fc2` are identical (16 files, checked by `build.py fc2x`). |
| `chk_layout.py` | `LAYOUT PASS`: 20 heads x 24 K/V tiles, Q of 4 columns, O row-major. All 4 mutated dimension lists give `LAYOUT FAIL`. |
| `prepare_weights.py --safetensors` on real Breeze-ASR-25 file (32 layers, pinned sha256) | `x1.bin` and `x2.bin` byte-identical to live ones (sha256); frontend weights equal live ones. Download path was not run in this check. |
| `python -m pytest -q tests/test_whisper_example.py` | 4 tests: buffer sizes match live manifest; layout checker; deterministic packing hash; host library with fake `pyxrt` (A X E A X X per layer, no context F, pad rows flushed, no Q/K/V read-back). |
| Host library on NPU (`encode_window.py`) | 5 windows of the 53-window set (4 recordings), 3 runs each. Output (float32 `[1500, 1280]`) has the same sha256 as the live service code on the live artifact (max abs diff 0) and as the earlier v3 chain. Wall time (median of 3 runs, warm-up included): 2.40 to 2.51 s. |

## Detailed limits

- XDNA1 only, one verified machine. Numbers are for 53 windows of Mandarin speech; spontaneous or
  noisy speech, other languages, and long files were not tested.
- The `c23a` chain takes 3 of 6 hardware contexts; live build `c23b` uses one fewer.
- FC2 leaves context X in FC2 configuration. The next launch must use another context.
- One window per request, fixed shapes (1536 padded rows, 1500 valid).
- Output is the int8 chain, not the bf16 encoder (relative RMS to fp32 CPU encoder about 0.146).
  Text-error gate and method: [xdna1/end-to-end.md](xdna1/end-to-end.md) section 4. `c23a` is
  bit-identical to `c22c` and v3 (53 of 53 windows), and v3 is bit-identical to E3c.
- Host frontend is fp32 on CPU (about 0.17 CPU-s per window). Numeric changes need a new
  text-error gate.
- A hung design needs a reboot ([safety.md](safety.md)).
- Another toolchain build produces a different xclbin file with the same behavior; instruction
  streams remain byte-identical.

## Historical single-metric charts

Replaced in the READMEs by [img/whisper-offload-steps.png](img/whisper-offload-steps.png) and
[img/whisper-cpu-vs-npu.png](img/whisper-cpu-vs-npu.png), kept here for reference.

![Whisper-large encoder wall time per 30 s window by artifact](img/whisper-steps.png)

*Wall time per 30 s window across NPU artifacts; output bit-identical (53/53 windows).*

![Whisper-large encoder host CPU-seconds per 30 s window by artifact](img/whisper-cpu.png)

*Host CPU-seconds per 30 s window across NPU artifacts; `c22a` has no value in this series.*

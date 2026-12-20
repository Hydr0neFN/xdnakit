# Whisper-large encoder (int8) details

Full reference for [../examples/whisper-encoder/README.md](../examples/whisper-encoder/README.md).
Machine: Ryzen 5 7640U laptop, XDNA1 (`npu1`), 2026-12-19. Live since 2026-12-20: NPU service `c27a` with encoder artifact `c26a`.
The example library and build reproduce `c23b`; the lab scripts of `c24a` to `c26a` are in
[../examples/whisper-encoder/c24a/](../examples/whisper-encoder/c24a/), [c25a/](../examples/whisper-encoder/c25a/) and [c26a/](../examples/whisper-encoder/c26a/).

## Step history and measurements

53 audio windows of 30 s, 2 rounds per artifact, batch size 1, idle machine.
From `c20f` to `c23b`, every step is bit-identical to the previous one (53 of 53 windows, in both rounds).
`c24a` changes the output: it runs the convolution stem on the NPU in bf16. 0 of 53 windows are bit-identical to `c23b`.
The character error rate (53 windows, against the CPU decode) goes from 0.74 % to 0.97 % (+0.23 percentage points; limit +0.3).
The `c24a` output is deterministic, and `c25a` and `c26a` are bit-identical to `c24a` (53 of 53).

### CPU vs NPU (live artifact `c26a`)

| Metric | CPU encoder | NPU encoder (`c26a`) |
|---|---|---|
| Host CPU-s per 30 s window (cgroup) | ~13 | 0.1655 (journal per encode: 0.1603) |
| Wall time per 30 s window (client median, 106 windows) | 3.5 s | 2.256 s |
| Package power during the 53-window encode loop (2 runs) | not measured | 13.67 and 14.08 W |
| Package energy per window (mean of 2 runs) | not measured | 31.42 J |
| Package power, older test (2026-12-16, bf16 NPU encoder, not the int8 chain) | 43.1 W | 18.7 W |

The CPU encoder has no power value under the `c26a` method, so the table compares no current CPU and NPU watts.

### Artifact history (`c20f` to `c27a`)

| artifact | change | s per window (client median) | host CPU-s per window |
|---|---|---|---|
| c20f | baseline: host packs Q, K, V and unpacks O around attention | 2.69 | 0.61 |
| c21f | pack and unpack moved into DMA descriptors | 2.58 | 0.43 |
| c22a | K transpose moved into matrix-multiply loads | 2.50 | 0.43 (earlier table); omitted in `c23b` plot series |
| c22c | leaner host frontend (same output bits) | 2.48 | 0.40 |
| c23a | FC2 runs inside the hardware context of QKV and FC1 (one context fewer) | 2.40 | 0.40 |
| c23b | reserves 3 NPU contexts instead of 4 (the chain still uses the same 3); same speed as `c23a` | 2.40 | 0.40 |
| c24a | convolution stem on the NPU (bf16, in context X). Not bit-identical to `c23b` (0/53); CER +0.23 pp | 2.34 | 0.172 |
| c25a | every context 5 columns wide from column 0; compute stays in columns 1 to 4. Bit-identical to `c24a` | 2.347 | 0.168 |
| c26a | FC2 on 20 GEMM cores, column 0 included (FC2 705 to 585 ms per window). Bit-identical to `c25a` | 2.256 | 0.1655 |
| c27a | service only, encoder artifact `c26a`: the OCR context stays loaded. Mixed queue (53 Whisper + 39 layout + 20 OCR): 138.3 to 132.5 s, 18.75 to 12.82 CPU-s, 2079 to 1880 J; outputs identical | - | - |

Each row compares with the row above in its own A/B session (53 windows x 2 runs). The `c24a`, `c25a` and `c26a` A/B sessions
gave 2.400 / 2.393 to 2.342 / 2.338 s, 2.345 / 2.341 to 2.347 / 2.347 s, and 2.345 to 2.256 s.
Package energy per window: `c23b` 37.5 / 38.5 J, `c24a` 33.2 / 35.0 J, `c25a` 32.29 J, `c26a` 31.42 J.

From `c20f` to `c23a`: -10.8 % wall time and -34 % host CPU time.
The step from `c22c` to `c23a` is -3.3 % wall time (2.481 to 2.398 s in round 1, 2.482 to 2.400 s
in round 2) and faster in 53 of 53 windows in both rounds. Its host CPU time is unchanged
(cgroup: 0.405 to 0.403 CPU-s per window).

All plot numbers are in [img/figures.json](img/figures.json).

### Time per stage of one window

Median of 51 requests, NPU journal of round 2:

| stage | c20f (ms) | c22c (ms) | c23a (ms) | c26a (ms) |
|---|---|---|---|---|
| frontend (convolution stem; host up to `c23b`, NPU from `c24a`) | 97 | 82 | 82 | 27 |
| layer norm + QKV (NPU) | 430 | 424 | 424 | 439 |
| attention, with host pack and unpack | 657 (pack 149, NPU 480, unpack 28) | 479 (pack 1, NPU 477, unpack 1) | 477 (pack 1, NPU 475, unpack 1) | 479 (pack 1, NPU 477, unpack 1) |
| O-projection, FC1, FC2 (NPU) | 1471 | 1463 | 1384 | 1279 |
| other (layer-weight waits, X copy, `ln_post`; rest of total) | 35 | 32 | 33 | 32 |
| total | 2690 | 2480 | 2400 | 2256 |

The `c20f` and `c22c` columns come from their own A/B sessions, and `c23a` from the `c22c`/`c23a`
session (in that session `c22c` gave 478 ms for attention and 1463 ms for O-projection, FC1 and
FC2). Differences of 1 to 3 ms between sessions are noise. The `c26a` column is the median of 106 requests of
the `c26a` A/B session; in that session `c25a` gave 424 ms for layer norm + QKV and 1383 ms for the last stage.

Two steps drive the gain:

- In `c21f` and later, host pack and unpack of the attention stage (177 ms wall time and about
  0.23 CPU-s per window in `c20f`) are gone.
- In `c23a`, the FC2 launch takes 705 ms per window instead of 785 ms (median of 51 requests;
  `c22c` in the same session: 785 ms), because the chain has one context switch less per layer.
  The other passes of the O-projection, FC1 and FC2 stage (1.38 s together) did not change.

## How it works

### Data flow of one layer (`c20f` vs `c21f`+)

![Data flow of one Whisper encoder layer for c20f vs c21f and later](img/layer-dataflow.png)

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

### Convolution stem on the NPU (`c24a`)

conv1 (kernel 3) + GELU and conv2 (kernel 3, stride 2) + GELU run as bf16 GEMM rounds of the `F_rb` design inside
context X (16 cores, no new context). The host converts the log-mel to bf16, packs the convolution weights into W tiles once at
start, and adds the positional embedding to the bf16 output. In a probe, the stem took 26 to 29 ms wall time and 2.5 to 5.3 ms
CPU time on the NPU, against 142 to 166 ms wall time and 284 to 330 ms CPU time on the CPU. Host CPU per window went from
0.403 / 0.406 to 0.171 / 0.172 CPU-s. The output changed (bf16 numerics), see the step history.
Lab scripts: [../examples/whisper-encoder/c24a/](../examples/whisper-encoder/c24a/).

### Contexts 5 columns wide (`c25a`)

`w5shift.py` moves every tile address of the instruction streams and configuration data one column to the right and sets the
partition to 5 columns from column 0. Compute stays in columns 1 to 4, so the output is bit-identical. All contexts of the
service then share one partition layout with 20-core programs. `patch_cols5.py` lets the toolchain build for 5 columns on `npu1`.
Lab scripts: [../examples/whisper-encoder/c25a/](../examples/whisper-encoder/c25a/).

### FC2 on 20 cores (`c26a`)

FC2 runs on 20 GEMM cores, column 0 included. The shim DMA of column 0 is not used; the column-0 streams go through the shims
of columns 1 and 2. The schedule is 4 j-rounds x 6 token waves per column (was 5 x 6). Context X gets the column-0 core tiles (same core ELF,
BDs and locks), and the FC2 prelude switches X to the 5-column FC2 form. FC2 takes 585 instead of 705 ms per window; QKV and FC1
take about 15 ms more each (a larger X configuration loads at every switch-in). Output is bit-identical to `c25a`.
Lab scripts: [../examples/whisper-encoder/c26a/](../examples/whisper-encoder/c26a/).

## Negative results

- Convolution stem as 3 strided GEMMs ("C3", artifact `c22b`): -0.7 % wall time and -8 % host
  CPU, but failed the quality gate. The int8 chain amplifies a relative change of `1.5e-7` in the
  frontend to about 8 % relative change at the encoder output. CER changed by +0.57 percentage
  points (95 % interval +0.11 to +1.07) against the CPU decode (limit: +0.3). Not used. Both
  variants are equally far from the bf16 encoder (relative error 0.111, cosine 0.9937). `c22c`
  keeps the old numerics and is bit-identical.
- FastFlowLM targets XDNA2 (`npu2`). Its kernels and xclbins do not run on XDNA1. Only the ideas
  were taken.
- bf16 encoder re-test (2026-12-20, service `c27a`): 4.261 s, 0.709 CPU-s and 75.2 J per window vs
  2.258 s, 0.168 CPU-s and 31.7 J for int8 `c26a`. CER 0.91 vs 0.97 % (difference CI95 -0.32 to +0.47
  pp, includes 0). bf16 stays the fallback only. Details: [benchmarks.md](benchmarks.md#whisper-bf16-vs-int8-re-test-2026-12-20).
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
| [../examples/whisper-encoder/c24a/](../examples/whisper-encoder/c24a/) | lab scripts of `c24a` (conv stem on the NPU): host class `npu_enc_i8f.py`, stem build `fe_build.py`, artifact `mkart.sh` |
| [../examples/whisper-encoder/c25a/](../examples/whisper-encoder/c25a/) | lab scripts of `c25a` (5-column contexts): `w5shift.py`, `mkart_w5.py`, toolchain patch `patch_cols5.py` |
| [../examples/whisper-encoder/c26a/](../examples/whisper-encoder/c26a/) | lab scripts of `c26a` (FC2 on 20 cores): `f5_prog.py`, `f5_build.py`, `x5b.py`, `x5make.py`, `mkmerge5.py`, `mkart.sh` |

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

All checks in this table ran on 2026-12-19 against `c23b`. The live `c26a` artifact differs from `c23b` in every xclbin and
instruction stream (plus the new `fe_insts.bin`), and its output differs since `c24a`.

| Check | Result |
|---|---|
| `build.py` in public toolchain image (`npucnn:pub`, mlir-aie 1.5.0), all 7 designs and `fc2x` | MLIR text equals the `c23b` build except SSA temporary names (`%lvN`). Instruction streams `lnq`, `ln`, `rqo`, `qkv`, `fc1`, `e3f` and `fc2x` (97 984 bytes) are byte-identical to the `c23b` artifact (live on 2026-12-19), as are `fc2` stream and `fc2` (`F_rb`) init CDO. The 3 artifact xclbins (`lnq`, `qkv`, `e3f`) match the `c23b` size and differ in 76 to 81 bytes (identifiers and timestamps). Core ELFs of `qkv` and `fc2` are identical (16 files, checked by `build.py fc2x`). |
| `chk_layout.py` | `LAYOUT PASS`: 20 heads x 24 K/V tiles, Q of 4 columns, O row-major. All 4 mutated dimension lists give `LAYOUT FAIL`. |
| `prepare_weights.py --safetensors` on real Breeze-ASR-25 file (32 layers, pinned sha256) | `x1.bin` and `x2.bin` byte-identical to the `c23b` artifact (sha256); frontend weights equal the `c23b` ones. Download path was not run in this check. |
| `python -m pytest -q tests/test_whisper_example.py` | 4 tests: buffer sizes match live manifest; layout checker; deterministic packing hash; host library with fake `pyxrt` (A X E A X X per layer, no context F, pad rows flushed, no Q/K/V read-back). |
| Host library on NPU (`encode_window.py`) | 5 windows of the 53-window set (4 recordings), 3 runs each. Output (float32 `[1500, 1280]`) has the same sha256 as the `c23b` service code on the `c23b` artifact (live on 2026-12-19; max abs diff 0) and as the earlier v3 chain. Wall time (median of 3 runs, warm-up included): 2.40 to 2.51 s. |

## Detailed limits

- XDNA1 only, one verified machine. Numbers are for 53 windows of Mandarin speech; spontaneous or
  noisy speech, other languages, and long files were not tested.
- The chain takes 3 of 6 hardware contexts (A, X, E3f) from `c23a` to `c26a`. `c23b` only cut the reservation from 4 to 3.
  The live service (`c27a`) uses at most 6: layout 1, this chain 3, OCR 1 (stays loaded), bf16 fallback 0 to 2 on demand.
- FC2 leaves context X in FC2 configuration. The next launch must use another context.
- One window per request, fixed shapes (1536 padded rows, 1500 valid).
- Output is the int8 chain, not the bf16 encoder. Relative RMS to the fp32 CPU encoder was about 0.146 for `c23b`
  (2026-12-19); no RMS was measured for `c24a` and later.
  Text-error gate and method: [xdna1/end-to-end.md](xdna1/end-to-end.md) section 4. `c23a` is
  bit-identical to `c22c` and v3 (53 of 53 windows), and v3 is bit-identical to E3c.
- In the example library, the frontend is fp32 on CPU (about 0.17 CPU-s per window). In the live service since `c24a`, it runs
  on the NPU in bf16 and passed the text-error gate at +0.23 percentage points (limit +0.3). Numeric changes need a new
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

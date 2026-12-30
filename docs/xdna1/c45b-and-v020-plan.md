# Whisper Encoder `c39a`–`c45b` & `xdnakit` v0.2.0 Roadmap

Measured on Ryzen 5 7640U (`npu1`, XDNA1, 5 columns, width-5 contexts). Public `c20f`–`c27a` numbers live in [`../whisper-encoder.md`](../whisper-encoder.md).

![Whisper-large encoder XDNA1 evolution: c20f through c45b](../img/whisper-c20f-to-c45b.svg)

## Verified Live Progression (`c39a` → `c45b`, 53 × 30 s eval windows)

| Artifact | Key Change | Pass / Window Time | Energy / Window | CER vs CPU |
|---|---|---:|---:|---:|
| `c20f` | Baseline int8 chain + host Q/K/V pack | `2.690 s/win` | — | `0.74 %` |
| `c26a` | 20-core `fc2` + NPU bf16 conv stem | `2.256 s/win` | `31.42 J` | `0.97 %` |
| `c39a` | 20-core LN/proj, pipelined GELU & exp, multicast control-packet load | `60.7 s / 53 win` (`1.145 s/win`) | `~16.0 J` (`848 J / 53`) | `0.81 %` (37 edits) |
| `c41a` | int8 `fc2` (K=128, 45 steps/block; `fc2 9.32 → 5.09 ms/layer`) | `53.65 s / 53 win` (`1.012 s/win`) | `~14.2 J` (`755 J / 53`) | `0.90 %` |
| `c43a` | CP-SAT `k1a` int8 GEMM (`207 → 138 cy/block`), bit-equal to `c41a` | — | — | `0.90 %` |
| `c44g` | Attention `9.19 → 6.36 ms/layer`, scheduled bf16 GEMMs, int16 exp | `22.3 ms/layer` sum | — | `0.81 %` (37 edits) |
| **`c45b`** | **Hand-scheduled int16 `fc1` epilogue `k2x` (`12 cy/32 vals`, `fc1 5.06 → 3.97 ms/layer`)** | **`21.2 ms/layer` sum** (`1.29 win/s` next to LLM) | **`33.4 J` next to LLM** (was `35.2 J`) | `0.85 %` (39 edits, 95% CI `-0.40..+0.63 pp`) |

*Layout backbone update*: live layout model moved from `docling-heron-npu-v3` (`339` passes, `~145 ms/page`) to `v5w5` (`290` passes, delta-programmed BDs/locks, `~116 ms/page`, width-5 context).

## Branch Policy: General `main` vs Specialized `self-use`

`xdnakit` exists so other people can run **their own** models on XDNA1 — not just one tuned checkpoint.

- **`main` (General-purpose, Apache-2.0)** — accepts optimizations that keep arbitrary user models and stock workflows usable:
  - General `int8 → int32` exact accumulation & `bf16` kernels (`split-slab`, CP-SAT scheduling, pipelined `k2dq` epilogue preserving `conv_even` and optional residual).
  - Register-resident `16×16` K-outer-loop or 4-row vertical `cascade` GEMM primitives parameterized by shape.
  - Fused 4-bit weight dequant+projection (e.g., `Q4NX`/`FusedDQP`-style) for memory-bound user models.
  - Standard 4-column (`npu1`) compatibility so other NPU contexts can coexist.
- **`self-use` branch (Specialized / Constrained)** — verified-faster optimizations that **restrict generality or compatibility** for other users belong on a separate branch (e.g. `self-use/*`), never defaulted on `main`:
  - Patched 5-column (`col 0`) toolchain requiring exclusive width-5 contexts (blocks width-4 coexistence).
  - Hardcoded single-model shapes/calibration (e.g., Whisper-only `c45b` static scales, `head_dim=64` fixed-scale attention).
  - Symmetric-only zero-point removal, static block sparsity requiring retraining/fine-tuning, or non-exact carried-8-bit accumulation.

## Next v0.2.0 Optimization Targets (Planned, Not Yet Measured)

1. **`k2dq` pipelined asm epilogue (`qkv` + `o`) — OFFLINE VERIFIED; FIRST LIVE NPU RUN FAILED (2026-12-30, see the k2dq README)**: general-purpose kernels added under [`kernels/xdna1/k2dq/`](../../kernels/xdna1/k2dq/README.md) (`U=8` `k2dq_x0.s` `1,429 cy/half` `2.28×` / `k2dq_x1.s` `1,606 cy/half` `3.31×`; compact merged `U=2` `k2dq_u2.s` `1,956 B` combined, `2,352` / `2,915 cy/half`, `1.38×` / `1.83×`). All 4 passed `5`-seed bit-exact cycle simulation (`0 / 40,960` wrong `bf16`), `llvm-aie` assembly (`CLANG_RC=0`), and full 7-pass `ld.lld` link (`16,368 / 16,384 B` core PM). Live NPU A/B + CER validation pending.
2. **Offline CP-SAT scheduling workflow**: run `ortools` CP-SAT scheduling + cycle simulation (`k2sim.py`) and Docker CPU-only builds before touching live NPU hardware.
3. **Frontend guard**: `u_fe.bin` depends on bf16 kernels `k1_bf16` and `k2b` — keep them intact (per-pass tests do not cover the frontend).
4. **`fc1` / `qkv` memory-tile double-buffering & control-packet drain tuning**: evaluate safely behind bit-exact / CER `<= +0.5 pp` gates with automatic rollback scripts.
5. **Layout (`v5w5`)**: investigate further pass-count / BD-reload reduction beyond `290` passes (`116 ms/page`).

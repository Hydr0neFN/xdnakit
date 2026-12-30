# XDNA1 `k2dq` — Pipelined Exact `int32 → bf16` Dequantization Epilogue Kernels

**Experimental: not working on hardware, do not use.** The cycle counts and speed-up factors below come from a simulator; they are not measured speed.

General-purpose, Apache-2.0 AIE2 assembly kernels for dequantizing exact `int32` matmul accumulators to `bfloat16` with per-channel scale (`dq`), per-token scale (`ds`), `fp32` bias, optional `bfloat16` residual add (`RES=1`), and `conv_even` rounding.

- Works for **any** `DIM_M` (passed via `m_odd = DIM_M * 64 - 2176`) and **any** output half `h`.
- Standard **4-column `npu1`** compatible (no column-0 dependency, no static calibration assumptions).
- No lookup tables or scratch RAM required for the `U=8` variants; `U=2` shares a 256 B stack scratch buffer.

## Simulator Results (Bit-Exact Cycle Sim + AMD `llvm-aie` Assembler)

Baseline compiler-generated C++ (`g9.s`, `RES=0` ~3,256 cy/half, `RES=1` ~5,320 cy/half):

| Kernel | Mode | `II` (cy / 32 vals) | Sim cycles / half | Speedup vs C++ | Bit-exact (`5` seeds) | `llvm-aie` `.text` |
|---|---|---:|---:|---:|---:|---:|
| `k2dq_x0.s` | `U=8`, `RES=0` | `20` | `1,429` | **`2.28×` (`-56.1%`)** | `0 / 10,240` | `4,374 B` |
| `k2dq_x1.s` | `U=8`, `RES=1` | `23` | `1,606` | **`3.31×` (`-69.8%`)** | `0 / 10,240` | `4,948 B` |
| `k2dq_u2.s` (`x0`) | `U=2`, `RES=0` | `19` | `2,352` | **`1.38×` (`-27.8%`)** | `0 / 10,240` | `1,956 B` (combined) |
| `k2dq_u2.s` (`x1`) | `U=2`, `RES=1` | `23` | `2,915` | **`1.83×` (`-45.2%`)** | `0 / 10,240` | *(shared w/ `x0`)* |

> **Status (2026-12-30)**: Verified in cycle-accurate bit-exact simulation and linked with `llvm-aie` `clang` + `ld.lld` (`16,368 / 16,384 B` core PM in a 7-pass design). **Not working on hardware**: in the first integration on a live NPU, the `u2` kernel hung in `iu_lnqkv`, and variants that did finish gave wrong output. The cause (kernel or integration) is not known. `k2dq_u2.s` here is older than the version in that debug session. No hardware run is recorded for `x0` / `x1`.

## Files

- `k2dq_emit.py` / `k2dq_asmgen.py` / `k2dq_sim.py` — OR-Tools CP-SAT scheduler, `U=8` emitter, and simulator (`RES=0/1`).
- `k2dq_u2_gen.py` / `k2dq_u2_merge.py` / `k2dq_u2_sim.py` — Compact `U=2` generator, shared-setup merger, and simulator (`RES=0/1`).
- `k2dq_x0.s`, `k2dq_x1.s`, `k2dq_u2.s` — Generated AIE2 assembly.

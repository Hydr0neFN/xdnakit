# Qwen3-Embedding-0.6B (bf16) on the XDNA1 NPU

This example runs Qwen3-Embedding-0.6B text embeddings on an AMD XDNA1 NPU (`npu1`, Ryzen 7040 class).
All linear layers run on the NPU as bf16 GEMMs.
RMSNorm, QK-norm, RoPE, causal GQA attention, SwiGLU, and last-token pooling run on the host.
The host uses C helpers ([host_pack.c](host_pack.c), AVX2 + FMA) when `host_pack.so` is present.
Without `host_pack.so`, the engine falls back to numpy with the same math.

Numerics: bf16 GEMM inputs, bf16 outputs, fp32 K-chunk sums, and fp32 residual stream.
The int8 path failed the quality check on this model (cos min 0.982-0.985), so this example uses bf16.

## Files

| File | Purpose |
|---|---|
| `qwen3_npu.py` | Engine: weight layout, NPU launch loop, host ops, `Engine.embed_batch(token_id_lists)` |
| `host_pack.c` | AVX2/FMA C helpers (no libc): A packing, x fill, y accumulate, output reorder, RMSNorm, QK-norm + RoPE, attention, SwiGLU. Set `HOST_PACK=0` to force numpy, or `HOST_PACK_SO` to point to another `.so` path. |
| `prep_weights.py` | Converts GGUF (`Q8_0`, `F16`, or `F32`) weights to the packed NPU weight file |
| `embed_texts.py` | Embeds lines of a text file and optionally checks cosine similarity against a `llama-server` |
| `sample_texts.txt` | Five public sample sentences |
| `../../transformer/` | 16-core reuse-GEMM MLIR design (`program.py`, `streaming.py`, `core.py`), configs (`config.py`), and build script (`build.py`, config `b_s10_r6_j4`) |
| `../../kernels/aie2/transformer/` | AIE2 kernel sources (`gemm_tfm.cc`, `rowop_tfm.cc`, `conv_tfm.h`, `ln_vendor.h`, `vendor/common/bf16_limbs.h`) |

## How it maps to the NPU

One xclbin (`b_s10_r6_j4`) runs on 4 columns x 4 cores:

- Step size `K=64`, `S=10` steps (`K=640` per unit)
- `R=6` row blocks (`384` tokens per pass)
- `J=4` output groups (`1024` output channels per unit)

One launch runs 4 units (one per column).
Each unit computes one K chunk of 640 and one N block of 1024.
The host sums the K chunks in fp32.
Each transformer layer uses 8 launches (`qkv` 2, `o` 1, `gate+up` 3, `down` 2), for 224 launches per 384-token pass across 28 layers.
Each launch holds its own weight buffer (about 1.2 GB for the model), so a launch only writes activations (`x`) and reads outputs (`y`).
The engine holds one NPU hardware context.

## Build and run

1. Build the xclbin in the toolchain container (see [../../docs/toolchain.md](../../docs/toolchain.md)):

   ```sh
   BUILD=build tools/dk.sh python3 transformer/build.py b_s10_r6_j4
   ```

   This writes `build/transformer_b_s10_r6_j4/{final.xclbin,insts.bin,design.mlir}`.

2. Build the optional C host helper (no libc, needs AVX2 and FMA):

   ```sh
   cd examples/qwen3-embedding
   gcc -O3 -mavx2 -mfma -ffp-contract=off -fno-fast-math -fno-builtin \
     -fno-tree-loop-distribute-patterns -fPIC -shared -nostdlib \
     -o host_pack.so host_pack.c
   ```

   This repository does not include `.so`, `.xclbin`, or weight binaries.

3. Prepare the model weights (you must supply the Qwen3-Embedding-0.6B GGUF file and its `tokenizer.json`):

   ```sh
   python3 prep_weights.py Qwen3-Embedding-0.6B-Q8_0.gguf OUT_DIR ../../build/transformer_b_s10_r6_j4
   cp /path/to/tokenizer.json OUT_DIR/
   ```

4. Embed the sample sentences on the NPU (requires `pyxrt`, `numpy`, and `tokenizers`):

   ```sh
   python3 embed_texts.py OUT_DIR sample_texts.txt
   ```

   To test the packing and layout on the CPU without an NPU (slow), add `--backend mock`.

5. Check against `llama.cpp` on `sample_texts.txt`:

   ```sh
   llama-server -m Qwen3-Embedding-0.6B-Q8_0.gguf --embedding --pooling last --port 8080
   python3 embed_texts.py OUT_DIR sample_texts.txt --ref-url http://127.0.0.1:8080
   ```

   The script prints the cosine similarity for each sentence, plus the minimum and mean.

## Measured numbers

Status: measured 2026-12-18 on one Ryzen 7040 laptop; batch numbers re-measured 2026-12-20 with no other NPU job running.

Quality vs `llama.cpp` `Q8_0` on 330 texts (weights rounded to bf16):

| Metric | Value |
|---|---|
| Cosine similarity (min / mean) | 0.99747 / 0.9994 |
| Top-10 retrieval overlap | 9.71 / 10 |
| Top-1 agreement | 96.25 % |

int8 failed the quality check (cos min 0.982-0.985), so the path is bf16.

Latency (p50, with `host_pack.so`):

| Input | Latency p50 |
|---|---|
| 64-token query | 0.382 s |
| 130-token doc | 0.44 s |
| 8 docs | 1.69 s |
| 32 docs | 7.5 s |

Launch floor: 1.29-1.44 ms per launch (DDR-bound), 224 launches per pass.

NPU vs iGPU (Vulkan, `llama.cpp`), re-test 2026-12-20:

| Batch | NPU wall | iGPU wall | NPU host CPU | iGPU host CPU | NPU energy | iGPU energy |
|---|---|---|---|---|---|---|
| 8 texts | 1.70 s | 0.50 s | 1.91 CPU-s | 0.12 CPU-s | 52.9 J | 20.0 J |
| 32 texts | 7.52 s | 2.07 s | 8.89 CPU-s | 0.51 CPU-s | 231.7 J | 85.4 J |

On this machine the NPU path is slower and uses more host CPU than the iGPU path, so the iGPU keeps the embedding work.
The host CPU cost comes from per-launch host packing (224 launches per pass).

## Limits

- The example needs one free NPU hardware context. XDNA1 provides 6 contexts per device; a 7th context create fails with `CREATE_HWCTX err=-22`.
- Short inputs pay for a full 384-token pass (`R=6`). A 64-token query uses only 1 of the 6 row blocks.
- Prefill only, with no KV cache. Attention runs on the host.
- The xclbin is fixed to `K=640` per launch and `R=6`. Other shapes need a new build.
- bf16 weights only. int8 failed quality (cos min 0.982-0.985).

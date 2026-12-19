# Whisper-large encoder on XDNA1, end to end

The int8 GEMM ([gemm.md](gemm.md)) and the fused attention ([attention.md](attention.md)) run the encoder of a Whisper-large model
(32 layers, hidden size 1280, feed-forward 5120, 1500 tokens per 30 s window) on the NPU. This page gives the time per window, the host
CPU per request, the data-movement accounting of the GEMM passes in the model (section 5), and the quality check against the bf16 path. The service code, weights and test audio are not in this repository.

Machine: one Ryzen 5 7640U laptop (Phoenix, `npu1`), NPU clock 1028 MHz, batch 1, one window per request. Times are measured
through the local service that wraps the encoder; they include the host work around the NPU calls.

## 1. Result

| Path | Encoder time per 30 s window | Host CPU per request |
|---|---|---|
| bf16 on the NPU, first measurement | 4.534 s (mean, 53 windows) | 1.02 s (53 requests) |
| bf16, after host-side fixes (section 3) | 4.268 s (mean, 53 windows) | 0.73 s |
| int8 GEMM + E3b attention, first measurement | 3.39 s (median) | 1.33 s (100 requests) |
| int8 GEMM + E3b attention, after host-side fixes | 3.38 s (median, min 3.29, max 3.44) | 0.68 s |
| int8 GEMM + E3c attention | 3.26 s (median, min 3.24, max 3.28; 53 windows) | 0.62 s (53 requests) |
| int8 GEMM + E3d attention ("v3") | 3.198 s (median, min 3.167, max 3.214; client wall, 53 windows) | 0.60 s (53 requests) |
| **v3 + E2c-structure QKV, FC1 and O-projection passes ("v4a", section 5)** | **2.90 s (median, min 2.878, max 2.926; client wall 2.908; 53 windows)** | **0.62 s (53 requests)** |

Later work, not part of the tables and sections of this page: the artifacts of [examples/whisper-encoder](../../examples/whisper-encoder/README.md) (attention layout in the DMA descriptors,
leaner host frontend, FC2 inside the QKV and FC1 hardware context) reach 2.40 s per window (client median, 53 windows, 2 rounds, same outputs bit for bit as the chain before each step) with 0.40 CPU-s per window.
The numbers of this page (2.90 s, 0.62 s) are the state of v4a.

- Headline (state of v4a; later artifacts: 2.40 s, see above): encoder 4.534 s (mean) to 2.90 s (median) per window (-36 %, calc), host CPU 1.02 s to 0.62 s per request (-40 %,
  calc). The bf16 end is the first measurement of that path; against the bf16 path after the host-side fixes the gain is 4.268 s
  (mean) to 2.90 s (median) and 0.73 s to 0.62 s (-32 %, calc). A mean is compared with a median here.
- The last two rows are separate test runs in their own container with the service settings, 53 windows each, against v3 in the same
  session for v4a (section 5). Sections 2 to 4 describe the earlier E3b / E3c paths; their tables were not re-measured.
- Host CPU is the CPU time of the service container (cgroup counter) divided by the number of requests, so it includes every
  thread of the service, not only the encoder.
- The 0.62 s figure used 2 BLAS threads for the CPU front end. With 1 thread the E3b path used 0.51 s CPU and 3.43 s wall
  (see section 3).
- The time of the decoder (CPU) is not in these numbers.

## 2. Where the time goes

Per request, E3b attention, median of 53 requests, wall and CPU ms (the 1-thread front end variant, so the total is 3.43 s, not
the 3.38 s of section 1). Not listed: copy of input and output (22 ms wall) and 5 ms of small steps. The weight copy runs in a
helper thread (111 ms wall, 91 ms CPU) and is not a row of its own; the CPU of the pack row includes the helper-thread CPU.

| Section | Wall ms | CPU ms |
|---|---|---|
| front end (two conv GEMMs and GELU, fp32 on the CPU) | 155 | 158 |
| first NPU design of each layer, run + sync (32 layers) | 499 | 17 |
| pack of Q, K, V for attention | 167 | 248 |
| fused attention (E3b) | 644 | 9 |
| unpack of the attention output | 31 | 31 |
| second NPU design of each layer, run + sync | 1906 | 14 |
| encoder total | 3430 | 510 |

- The NPU devices dominate the wall time: the three NPU parts sum to 3.05 s of 3.43 s.
- With the E3c kernel the attention segment is 0.52 to 0.54 s per request (0.65 s with E3b), and the median total is 3.256 s.
- The pack of Q, K and V has the largest CPU in the table (248 ms, 7.8 ms per layer), but this includes the helper-thread CPU, so
  the pack alone is smaller. It sits on the critical path: it needs the output of the first design and feeds attention.
- The encoder chain uses 2 hardware contexts (first and second design in one xclbin, attention in another).

## 3. Host-side changes

The first int8 measurement used 1.33 s of host CPU per request, more than the bf16 path. These changes brought it down. Output
stayed bit-identical in each step (checked on 53 windows).

- Front end: GELU in place in 64-row chunks. OpenBLAS limited to one thread around the front end: with 4 threads the wall time was
  98 ms but the CPU time 394 ms (spin-wait); with 1 thread 154 ms and 154 ms. The deployed variant used 2 threads (97 ms wall,
  about 200 ms CPU). If CPU matters more than 0.04 s of wall, 1 thread is the better setting.
- Q, K, V pack and O unpack write straight into the NPU buffers (no copies). The 8-thread pool that used 5x more CPU than wall is gone.
- The per-layer weight copy runs in one helper thread with two slots; the layer loop waits 1 ms per request for it.
- bf16 path: f32 to bf16 conversion in AVX2 C (checked against all 2^32 float patterns), layer norm without recomputation: host
  CPU 1.021 s to 0.727 s per request (-28.8 %), encoder wall (mean) 4.534 s to 4.268 s, output bit-identical on 53 windows.

## 4. Quality gate

The int8 encoder changes the encoder output (relative RMS to the fp32 CPU encoder: 0.1434 for int8 + E3b, 0.1407 for bf16 on 100
windows). A gate on the final text decides if it is good enough.

Method:

1. Windows: at least 45 windows of 30 s, each one 30 s chunk of a clip. Run A uses 153 windows (50 Mandarin read-speech clips
   `cmn_hans_cn`, 50 English clips `en_us`, and 53 earlier Mandarin windows, some of them consecutive chunks of one long
   recording). Run B uses the 53 earlier windows.
2. Reference: the transcript of the CPU encoder with the same decoder settings. It is not ground truth.
3. Decoder: faster-whisper 1.2.1 in the settings of the service: beam 5, timestamps on, `condition_on_previous_text=False`, default
   temperature fallback and thresholds.
4. Arms: bf16 NPU path and int8 NPU path, same windows, same decoder. CER of each arm against the reference.
5. Statistic: difference of CER (int8 minus bf16) in percentage points, with a paired bootstrap over windows (20000 resamples,
   95 % interval). Limit for the E3c run: difference <= +0.3 pp.
6. Windows after the first segment (seek > 0) are re-encoded on the CPU in all arms, because only the first 30 s went through the NPU.
   Window-0-only numbers are given as well.
7. Also reported: how often a simple guard would fire (average log-probability below -0.4, or a temperature fallback).

Results (CER against the CPU transcript):

| Run | Set | n | bf16 CER | int8 CER | Difference | 95 % interval |
|---|---|---|---|---|---|---|
| A, E3b attention | all | 153 | 0.45 % | 0.62 % | +0.16 pp | [-0.00, +0.35] |
| A | Mandarin | 103 | 0.68 % | 1.00 % | +0.32 pp | [-0.06, +0.76] |
| A | English | 50 | 0.32 % | 0.39 % | +0.07 pp | [-0.06, +0.21] |
| A | 100 new windows | 100 | 0.35 % | 0.53 % | +0.18 pp | [+0.01, +0.40] |
| A | window 0 only | 153 | | | +0.11 pp | [-0.14, +0.37] |
| B, E3c attention | 53 earlier windows | 53 | 0.91 % | 0.74 % | -0.17 pp | [-0.47, +0.12] |
| B | window 0 only | 53 | 0.86 % | 0.91 % | +0.04 pp | [-1.00, +1.30] |

- The same 53 windows with E3b gave +0.06 pp (run A subset, interval [-0.35, +0.51]).
- Guard: no window had an average log-probability below -0.4 (lowest of 153 int8 windows: -0.22) and none needed a temperature
  fallback. A guard would have fired 0 times in 153 windows.
- Encoder output of E3c against E3b: relative RMS 0.0845 mean (max 0.116), no window bit-equal. Against bf16: 0.1110 (E3c) and 0.1105
  (E3b); against the fp32 CPU encoder: 0.1456 (E3c), 0.1455 (E3b), 0.1420 (bf16). So E3c is as far from CPU and bf16 as E3b is: a
  different realisation of the same noise, no systematic shift.
- The decode mode matters. A first test with timestamps off gave +1.29 pp [-0.60, +4.67] on the 53 earlier windows, caused by one
  window with a 9-character output (average log-probability -0.57, compression ratio 0.77: both inside the default thresholds, so no
  fallback). With the service settings the same window gives text identical to bf16 and CPU. Test the decoder settings you ship.

## 5. In-model GEMMs: data movement

In the encoder, the GEMM passes run far below the standalone GEMM rate of [gemm.md](gemm.md): about 0.7 to 1.2 TOPS per pass against 4.4
TOPS. A layer has two NPU designs (one launch each): design 1 (layer norm, quantise, QKV int8) and design 2 (quantise, O-projection
int8 with residual, layer norm, FC1 int8 with GELU, FC2 bf16 with residual). Per layer, the v3 time was 15.6 ms (design 1) and 59.5 ms
(design 2) against about 15 ms of attention. This section says why, what a change of data movement gave, and where it stopped.

### Accounting

Device time per pass, layer-0 weights, random data, 3 warm-up and 15 timed launches (median). "MAC ms" is the in-core compute of the
whole pass, taken from the slope of a repetition ladder (the MAC loop repeated 8 against 16 times).

| Pass | Wall ms | TOPS | MAC ms | MAC / wall | A traffic MB | Effective A rate GB/s |
|---|---|---|---|---|---|---|
| QKV int8 | 12.51 | 1.21 | 3.77 | 30 % | 130 | 10.4 |
| O-projection int8 + residual | 5.17 | 0.97 | 1.19 | 23 % | 43 | 8.4 |
| FC1 int8 + GELU | 20.75 | 0.97 | 5.05 | 24 % | 173 | 8.3 (9.1 with the H write) |
| FC2 bf16, K = 5120, + residual | 28.09 | 0.72 | 10.7 | 38 % | 315 | 11.2 |
| row passes: layer norm 1, quantise O, layer norm 2 | 3.36 / 1.85 / 3.46 | | | | | |

- The passes are bound by moving the A operand, not by compute. Doubling the MAC work cost +0.4 / +0.3 / +0.25 / 0 ms (QKV / O / FC1 /
  FC2); removing the MACs changed the time by -0.1 to +0.4 ms. Compute was not binding at 2x and starts to bind at 4x (QKV 18.3, FC1 29.6, FC2 46.2 ms).
- The A rate is about 10 GB/s and the same for int8 (128 B segments) and bf16 (8 KB contiguous blocks), so it is not burst length.
  Measured DDR on this board is 23 GB/s read and 32 GB/s mixed ([peak-and-roofline.md](peak-and-roofline.md)); each shim channel carries
  4.1 GB/s. The v3 passes re-read A once per output tile and core: 12 unique A streams through 3 columns of shim and memory-tile
  channels, plus the W broadcast and the output. This is the most likely limit (inferred from the hiding test and the comparison with
  the standalone design, not isolated by an experiment). The standalone design of gemm.md avoids this (A multicast to 4 cores, W slab replayed
  from the memory tile, 3.8x fewer DDR bytes per core-step).
- The row passes take 2 to 3.5 ms each where their data volume would give under 1 ms. Part of it is the fixed cost of a launch; not
  probed separately.
- A design run alone is 0.3 (design 1) to 2.7 ms (design 2) faster than the same design in the service (host sync, buffer slot swap, wake-up per launch). Summing
  the separate launches of design 2 gives 59.3 ms against 56.9 ms for one launch, about 0.5 ms per launch in this standalone test.
- The standalone GEMM of gemm.md is compute-bound; these in-model passes were not.
- If the traffic were fully hidden (compute-bound at the v3 12-core MAC rate): design 2 56.9 to about 22 ms, design 1 15.3 to about
  7 ms, about -1.4 s per request (calc).

### E2c-structure passes

The standalone structure (4 columns x 4 cores, A multicast per column through the memory tile, one W slab per core loaded once into
the memory tile and replayed over 24 token blocks) was rebuilt for the three int8 passes. The core kernel and its epilogue (scales,
bias, GELU, residual) are the ones the model already used, so only the data movement changed; the int8 sums are exact, so the output
can be, and was, bit-identical.

| Pass | v3 ms | New ms | Speedup | Bit-identical |
|---|---|---|---|---|
| QKV (60 channel tiles, 4 columns with 4 / 4 / 4 / 3 groups) | 12.3 to 12.8 | 4.53 to 5.32 | 2.4x, 2.7x, 2.7x, 2.8x in 4 timings | yes, Q, K and V, layers 0 / 16 / 31 |
| FC1 + GELU (5 groups per column) | 18.8 to 20.7 | 9.4 to 10.0 | 2.0x | yes, whole blocked output, layers 0 / 16 / 31 |
| O-projection + residual (tokens split over columns) | 4.8 to 5.4 | 2.5 to 3.6 | about 1.7x pooled | yes, layers 0 / 16 / 31 |

- Medians of 15 runs (51 for one O-projection run), real activations as input, 2 to 3 sessions on the device. QKV and FC1 are the same on all three layers.
- O-projection is borderline and noisy: minima 2.54 to 2.74 ms on every case, medians drift up to 3.5 ms (the v3 time drifts too), and
  2 of 7 medians are under 1.6x. Its cost is the residual: the residual tile differs per core while A is multicast, so 4 residual
  steps per 15 leave 3 of 4 cores idle, and A takes a second transfer per token block.
- In v3 each A row was streamed 80 times for FC1; here 5 times (about 1.25 times with one column multicasting to all four).

### In the model

The three passes went into the model as a new artifact "v4a" (the QKV and FC1 passes in one extra xclbin, the rest as before; W
repacked into slab order). Per request, 53 windows each, median, one container, same session:

| Arm | Encoder s | Host CPU s | Chain contexts | Pool slots left / OCR |
|---|---|---|---|---|
| v3 | 3.19 | 0.600 | 2 | 3 / on |
| v4a | 2.90 | 0.620 | 3 | 2 / on |
| v4 (O-projection in its own context) | 3.03 | 0.640 | 4 | 1 / off |

- v4a output is bit-identical to v3 on 53 of 53 windows (v4 as well). The per-layer check (160 of 160 tags on 5 windows) and the
  pass-by-pass comparison on the same buffers (layers 0, 1, 15, 31) were run on v4, which shares the QKV and FC1 passes. No numerics change, so no text-error gate was needed.
- Sections per request (ms), v3 to v4a: first design 499 to 349, second design 1905 to 1765, attention 477 unchanged. The QKV and FC1
  gains are real (-150 and -140 ms) but smaller than the pass timings suggest, because every extra launch costs about 3 ms of fixed
  cost in the chain (layer norm alone 3.3 ms, layer norm 2 alone 5.6 ms). Splitting O-projection out added 3 launches and lost 126 ms
  against v4a.
- Context budget. The device holds 6 hardware contexts. The layout context takes 1; the encoder chain takes 2 (v3), 3 (v4a) or 4
  (v4); the remaining slots are a pool shared by the bf16 fallback path and the OCR recognition model. At 4 chain contexts the pool is
  down to 1 slot and the service turns OCR off (it logs "ocr off: ctx budget"). v4a keeps OCR on (tested with OCR loaded; an OCR
  request was not run), so v4 was not usable and v4a is the variant that fits.
- Host CPU rose by 0.02 s per request (more launches). A first v4a run fell back to the bf16 path
  because the artifact manifest lacked a key (3 failed requests); the fixed manifest was re-run and is the one reported.
- To reach 2.8 s, 0.10 s were missing. Not done: fuse the layer norm into the QKV stream and layer norm 2 into the FC1 stream, which
  removes 2 launches per layer (about 0.2 s, estimate from the 3 ms per launch).

### FC2

FC2 (bf16, K = 5120, 28 ms in v3 and v4a, half of design 2) was run on the same structure by reusing the O-projection design: tokens
split over the 4 columns, 8 K-slabs of 10 bf16 steps, a residual chain with a barrier between slabs. This was MISS on speed, and it
failed the text-error gate, so it was not adopted ("v5", test only).

| | v4a | v5 |
|---|---|---|
| FC2 per layer, same buffers, 20 runs, layers 0 / 15 / 31 | 27.9 ms | 17.6 ms (target 15) |
| encoder per request, 53 windows (client wall median) | 2.908 s | 2.664 s (target 2.4) |
| chain contexts / OCR | 3 / on | 4 / off |
| output elements bit-equal to v4a | | 44.8 % |
| per-layer cosine against v3, each layer fed the v3 input | | min 0.9999853, mean 0.9999878 |
| text error, 53 windows, 4750 characters | 35 edits, 0.74 % | 54 edits, 1.14 % |
| delta, paired bootstrap, 95 % interval | | +0.40 pp [-0.04, +0.90] (gate: upper end <= +0.3) |

- Why the numbers differ. v4a runs FC2 as one pass of 80 K steps with an fp32 running sum that is rounded to bf16 once at the end. The
  8-slab design writes a bf16 partial sum after every slab and continues from it, so the sum is rounded 8 times. The cosine is high,
  but the text-error gate fails: 19 more edits over 53 windows, spread both ways (one window 0 to 4 edits, others 4 to 0 and 3 to 0).
  That is within bf16 rounding noise but does not meet the gate.
- Why 17.6 ms and not 15. The time follows the pass count (about 73 us per pass, 240 passes per column), not compute: the same per-pass
  cost as FC1 int8 (78 us). Fewer, longer passes need a W slab of more than 14 tiles; 13 tiles already use 464 KB of the 512 KB memory
  tile.
- The fourth chain context switched OCR off, which is the constraint violation noted above. The extra 18.6 MB per-layer weight copy
  moved the helper thread from 91 to 296 ms wall per request; host CPU 0.620 to 0.630 s.
- fp32 carry (not built). Carrying the fp32 sum across slabs would restore bit-identity, but needs two new core step kinds (load the
  carry into the accumulator, dump it after a slab; an A tile is 8 KB and the fp32 sum 16 KB, so two steps each), a new W-chain
  sequence and a new xclbin. A traffic estimate gives about 22 to 25 ms per layer, not 18 or less: two measured points (27.9 ms at 394
  MB, 17.6 ms at 218 MB) fit 4.9 ms + 0.058 ms per MB (17 GB/s), and the carry design moves about 295 MB. That saves about 0.1 s of the
  encoder after the extra copy cost, under the 0.15 s that would justify it. The FC2 passes also cannot join the existing QKV/FC1
  xclbin (its lock initialisation fixes 24 replays and 11 W tiles; FC2 has 20 channel tiles, 5 groups, which do not split over the 4
  columns with 24 replays), so a 3-context version has no cheap route. These are estimates from the code and two measured points; no
  hardware run was made.

Takeaways: the v3 in-model passes were limited by A traffic, not MACs; rebuilding the data movement gave 1.7x to 2.8x on the int8
passes with unchanged output; the gain per request (0.29 s of 3.19 s) is smaller than the pass sums because each extra launch costs
about 3 ms; and the fourth hardware context is a real cost (OCR off), which is why FC2 stayed on the old path.

## 6. Limits

- The point estimates are small, but the intervals are not tight. The upper end of run A is +0.35 pp, of the Mandarin subset +0.76 pp,
  of run B window 0 only +1.30 pp. The gate rests on the all-window set.
- All windows are first 30 s chunks, from read speech in two languages. Not tested: spontaneous or noisy speech, other
  languages, a long file where each 30 s window goes through the NPU one after the other, other machines.
- The reference is the CPU encoder transcript, so a shared error of both paths is invisible. Windows with seek > 0 dilute the CER:
  they use the CPU encoder in all arms.
- E3c was measured in run B on 53 windows; it has no 153-window run. The attention kernel numbers on real activations are in
  [attention.md](attention.md) section 5.
- The v4a time is one run of 53 requests per arm. v4a (and v3) are bit-identical to the E3c output, so the E3c quality gate result
  carries over; v5 (FC2 on the same structure, section 5) is not and failed its gate.
- Time varied by up to 0.1 s between runs of the same variant (3.32 to 3.44 s for E3b), because other jobs used the host. The E3c
  median comes from one run of 53 requests.

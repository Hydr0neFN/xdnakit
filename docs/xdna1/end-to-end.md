# Whisper-large encoder on XDNA1, end to end

The int8 GEMM ([gemm.md](gemm.md)) and the fused attention ([attention.md](attention.md)) run the encoder of a Whisper-large model
(32 layers, hidden size 1280, feed-forward 5120, 1500 tokens per 30 s window) on the NPU. This page gives the time per window, the host
CPU per request, and the quality check against the bf16 path. The service code, weights and test audio are not in this repository.

Machine: one Ryzen 5 7640U laptop (Phoenix, `npu1`), NPU clock 1028 MHz, batch 1, one window per request. Times are measured
through the local service that wraps the encoder; they include the host work around the NPU calls.

## 1. Result

| Path | Encoder time per 30 s window | Host CPU per request |
|---|---|---|
| bf16 on the NPU, first measurement | 4.534 s (mean, 53 windows) | 1.02 s (53 requests) |
| bf16, after host-side fixes (section 3) | 4.268 s (mean, 53 windows) | 0.73 s |
| int8 GEMM + E3b attention, first measurement | 3.39 s (median) | 1.33 s (100 requests) |
| int8 GEMM + E3b attention, after host-side fixes | 3.38 s (median, min 3.29, max 3.44) | 0.68 s |
| **int8 GEMM + E3c attention** | **3.26 s (median, min 3.24, max 3.28; 53 windows)** | **0.62 s (53 requests)** |

- Headline: encoder 4.534 s (mean) to 3.26 s (median) per window (-28 %, calc), host CPU 1.02 s to 0.62 s per request (-40 %,
  calc). The bf16 end is the first measurement of that path; against the bf16 path after the host-side fixes the gain is 4.268 s
  (mean) to 3.26 s (median) and 0.73 s to 0.62 s. A mean is compared with a median here.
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

## 5. Limits

- The point estimates are small, but the intervals are not tight. The upper end of run A is +0.35 pp, of the Mandarin subset +0.76 pp,
  of run B window 0 only +1.30 pp. The gate rests on the all-window set.
- All windows are first 30 s chunks, from read speech in two languages. Not tested: spontaneous or noisy speech, other
  languages, a long file where each 30 s window goes through the NPU one after the other, other machines.
- The reference is the CPU encoder transcript, so a shared error of both paths is invisible. Windows with seek > 0 dilute the CER:
  they use the CPU encoder in all arms.
- E3c was measured in run B on 53 windows; it has no 153-window run. The attention kernel numbers on real activations are in
  [attention.md](attention.md) section 5.
- Time varied by up to 0.1 s between runs of the same variant (3.32 to 3.44 s for E3b), because other jobs used the host. The E3c
  median comes from one run of 53 requests.

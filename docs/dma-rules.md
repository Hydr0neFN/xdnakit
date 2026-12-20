# DMA rules for XDNA1 (npu1, AIE2): what stalls a run and what is safe

Found on a Ryzen 5 7640U (Phoenix, npu1, 4 usable columns) with mlir-aie 1.3.4, llvm-aie 21.0, XRT 2.25, amdxdna
driver. Each rule says how it was found. "Hardware" means the form ran on the NPU and its whole output matched an
integer reference bit for bit. A "hang" here means: the run does not complete within its timeout, XRT reports
`xrt::run destructed while command is still in progress`, and the kernel log has no amdxdna error, no `smu cmd` and no
`mailbox` line. In all hangs below the device kept working: the next known-good design ran and was exact.

## 1. One `dma_wait` per shim S2MM transfer (a missing wait hangs the run)

**Rule.** On npu1 the lowering gives every shim S2MM (device to DDR) transfer a task-completion token, whatever
`issue_token` says. A runtime sequence must wait once for each of them. Two S2MM transfers on one channel with one
`dma_wait` hang.

**Evidence.**
- The instruction stream (`insts.bin`) of a design with two S2MM transfers on `@O0`, one of them without
  `issue_token`, has two writes to the S2MM0 task-queue register (shim address `0x1D204`) with bit 31 (Enable_Token_Issue)
  set, and one sync op (`0x80`). `tools/insts_tokens.py` counts both: tokens 2, syncs 1.
- That form hung on hardware twice: the 1-column 3x3 layer `res3_3x3_small`, and later the probe `bis_ring_chain`
  (different memory-tile forms, same shim sequence). The same design with `issue_token = true` on both transfers and a second
  `dma_wait {symbol = @O0}` runs bit-exact. The two MLIR files differ only in those two lines; the xclbin configuration
  (tiles, locks, BDs, routes, core ELFs) is the same.
- One run at a time (`tests/diag_runs.py bis_split_onewait_even`, an even 4-tile layer whose output is split into two
  S2MM transfers with one wait): run 1 completed in 1.9 ms with the whole output right; run 2 "completed" in 35 ms
  but wrote no byte of the output (all 32,768 bytes kept the fill value); run 3 never completed (hang). So the first run
  looks fine, and the stale token breaks the next runs. A test that runs a design once does not find this.
- MM2S (DDR to device) transfers get no token unless asked: two queued MM2S tasks on one channel with no wait are fine.

**When you meet it.** Any sequence that splits one output into several shim transfers on one channel: an odd tile count
where the last tile is written by a second transfer, a tail that does not fit the 4-D pattern, a transfer per row block.

**Check.** `tools/insts_tokens.py build/*/insts.bin` (exit 1 when tokens and syncs differ). `design/mlir.py`
`Design.sequence` refuses a sequence whose waits per S2MM symbol differ from its transfers, and sets the token on every
S2MM transfer so the MLIR says what the hardware does.

## 1b. After a hang, wait 90 s before the next run

**Rule.** The driver acts on a hung run about 60 s after it, and then hits whatever hardware context is open. Leave
the NPU idle for 90 s after a timeout before the next run, then run a known-good design once.

**Evidence.** A deliberate hang (the probe of rule 1) ended its process at 20:32:43 (kernel log: the python GPF that
follows `xrt::run destructed`). Exactly 60 s later, during an unrelated design that completed with its whole output
right, the kernel logged `aie_send_mgmt_msg_wait: command opcode 0x106 failed, status 0x4000003` and
`aie2_hwctx_restart: Map host buf failed, ret -22`. Two earlier hangs had no open context 60 s later and logged
nothing. After 3 idle minutes the known-good design ran clean and every later run was right. A test runner that
checks the kernel log around each run (`tools/npu_run.sh`) blames the wrong design in that window.

## 2. Forms that are safe on hardware (int8 data, bit-exact)

Each line is a design in `design/build.py` that `run_tests.sh` runs.

| Form | Design | Note |
|---|---|---|
| Shim -> memory tile -> core -> memory tile -> shim, linear ping-pong | `mt_pass` | 36 steps, 12 output tiles |
| The same core program in the top core row (row 5) | `core_r3` | rows 2 to 5 behave alike |
| Memory-tile 4-D BD whose length is larger than its buffer (9 tap views of 8 KB from one 13.5 KB patch) | `bis_ring_even` | the views stay inside the buffer; only the total length is larger |
| One BD per tap view (9-BD chain per patch buffer) | `bis_ring_chain_even` | the Ph0 variant B form, now in int8 |
| Four cores write strided rows into one memory-tile buffer (4 S2MM channels, one buffer) | `bis_even`, all layers | each core: `[(64, 128), (64, 1)]` into `[tile][64][128]` |
| One counting lock for 4 producers: each releases 4, the send BD acquires >= 13, three 16-byte tail BDs acquire 1 each | `bis_chain_even`, all layers | lock acquire values up to 13, BDs of 16 bytes |
| Token ring: core r waits for core r-1, the send BD waits for core 3 | `bis_ring_*` | slower to fill, same result |
| One memory-tile MM2S channel broadcast to two cores, with A and W pairs crossed (cores 0,1 share A; cores 0,2 share W) | all layers | no deadlock: each core consumes A and W in the same step order |
| Weights loaded once per run into the memory tile and sent again each round (lock init = rounds) | all layers | |
| Two MM2S tasks queued on one shim channel (the duplicated last patch) | `res3_3x3_small` | no token, no wait needed |
| Shim linear transfer of 160,704 bytes (one BD, no dims) | all layers | |
| 16 cores, 4 columns (physical columns 1 to 4), 25 tiles per column with a duplicated last tile | `res3_3x3`, `res3_1x1_*`, `res3_3x3_s2` | |

## 3. Limits that the toolchain checks only in part

- **4-byte granularity (int8).** Shim and memory-tile BDs count 32-bit words: offsets, lengths and every stride must be
  multiples of 4 bytes, and the innermost dimension must be a whole number of words with stride 1. `design/mlir.py`
  asserts offset and innermost size on shim transfers.
- **Dimension sizes.** An explicit dimension size above 1023 is rejected (the innermost size counts words, so up to
  4092 bytes of int8). A plain linear BD has no such limit. (Ph0 probe 3.)
- **Zero padding on the outermost of 4 memory-tile dims** compiles but gives wrong bytes (4608 of 5120 wrong, no
  compiler error). Pad only the inner dims. (Ph0 probe 3.)
- **Memory-tile BDs.** 48 per memory tile; even channels use BD 0-23, odd channels BD 24-47, for both directions
  together. `design/mlir.py` asserts at most 24 per parity. A 9-BD chain per tap view on two patch buffers needs 18
  BDs on one channel, so that form leaves room for one patch buffer per half only.
- **Lock values.** `design/mlir.py` keeps BD acquire and release values in 1..63 (`devices/npu1.py` `LOCK_MAX`).
  Acquire values up to 13 and release values of 4 are verified on hardware (rule 2).
- **Per-tap shim reads** (a 3x3 conv that reads each tap from DDR, 9 shim BDs per tile, queue depth 1 to 3) ended in a
  command timeout (Ph0 probe 5, variant A). Root cause not known; read a halo patch once and make the tap views in the
  memory tile instead.
- **Core timer.** A core that reads a tile register (for example the cycle timer) while `Core_Processor_Bus` is off
  stalls for ever: the run hangs. Time on the host instead (Ph1a).

## 4. How to bisect a stall

1. Run the functional simulator first (`tests/sim.py`): it finds wrong strides, races and lock deadlocks of the BD
   graph, but it does not model tokens, timing or BD limits, so a design that passes it can still hang.
2. Check the instruction stream: `tools/insts_tokens.py`.
3. On hardware, keep the failing design and switch one feature at a time (`design/conv.py` `Layer.var` and `PROBES`).
   One run per step with a short timeout (4 s); after a timeout wait 90 s (rule 1b), then run a known-good design once.
   Here five data-path features passed one by one (`bis_*`), which left the shim sequence, and the insts dump showed
   the token count.

## 5. Memory-tile DMA written from the runtime sequence (Ph1d, design/rt.py)

Goal: several conv passes in one run. Cores stay static; per pass the sequence writes memory-tile BDs (npu.writebd +
base maskwrite32), lock values (aiex.set_lock) and start-queue entries. Proven on hardware: `core_rtm_*` probes,
`rt_3x3_small`, `rt_3x3_small_x2` (the same pass configured twice in one run).

- **Rule 5a (hangs 2026-12-16 21:06-21:12): do not use `aiex.npu.push_queue` for a memory tile in mlir-aie 1.3.4.**
  Its lowering keeps 4 bits of the BD id (shim tiles have 16 BDs). Odd memory-tile channels use BDs 24-47, so
  S2MM1 "started at BD 24" really started at BD 8, an unwritten BD: no completion, no driver line. Found by decoding
  `insts.bin` (start-queue write 0x1A060C = 0x110008) next to the CDO of the static `mt_pass` (0x1A060C = 0x18).
  Fix: write the queue register yourself: `npu.write32` at 0xA0604 + 8 * ch (S2MM) or 0xA0634 + 8 * ch (MM2S),
  value = repeat << 16 | bd. `tools/insts_tokens.py` now fails on a memory-tile queue write with the wrong BD parity.
- **Rule 5b: a memory tile sees its own memory at DMA address 0x80000 + offset** (west neighbour 0, east 0x100000).
  The static lowering (AIERT.cpp, getMemLocalBaseAddress) adds it; the runtime-task lowering (`dma_configure_task`)
  does not for npu1. The passing hardware runs used 0x80000; the CDO of `mt_pass` shows the same.
- **Rule 5c: the npu.writebd lowering never writes the memory-tile D2 wrap ("TODO: D2Size") or D3 stride**, and
  `dma_configure_task` takes d2_size from the wrong list entry. 3-dim views with D2 unwritten ran bit-exact in
  rt_3x3_small. `tools/check_writebd.py` compares the hand-written BDs with the toolchain encoding.
- Also proven alone: set_lock on memory-tile locks, BD iteration (2 slots), two queued tasks on one memory-tile
  channel (core_rtm_split2), three shim transfers on one shim channel (core_rtm_shim3).
- **Hangs 5-7 (21:15:41 rt_reduce_small, 21:17:47 rt_3x3_s2_small, 21:19:56 rt_chain2_small): stale builds, rule 5a
  again.** Ph1e decoded their `insts.bin`: the memory-tile queue writes started odd channels at BD 8, 10, 12, 14, 15,
  0, 1 (BD id - 16), and their `design.mlir` still had `aiex.npu.push_queue`. The three designs were built at 21:05,
  before the fix (21:14); only the probes and rt_3x3_small had been rebuilt. After a rebuild every runtime-memtile
  design ran bit-exact on the first try (Ph1e, 18 graph designs, 1 and 4 columns, 0 hangs). The forms that had been
  suspects are all fine on hardware: 1x1 views with d0 = 128 B, two planes on both shim channels with two queued
  tasks on memory-tile S2MM1, 9 stride-2 view BDs per chain (lock values 9 and 18), a padded intermediate tensor
  written and read in one run, residual views, 1-slot passes, 6 passes per run.
- **Rule 5d: never run a build older than its sources.** `run_tests.sh` refuses a design whose `insts.bin` is older
  than any file in design/, devices/, kernels/ or graphs/, and runs `tools/insts_tokens.py` (token/wait count and
  memory-tile BD parity) on it before the NPU sees it. Either check alone would have stopped hangs 5-7.
- Upstream status (docs/upstream-issues.md): push_queue BD-id width fixed in mlir-aie v1.4.0; npu1 memory-tile base
  in the runtime-task lowering fixed in v1.5.0.
- Safety rule kept: wait 90 s after a hang, then run `core` once. Ph1d: 7 hangs, `core` clean after each (two
  checks started after 85 s and 60 s instead of 90 s). Ph1e: 0 hangs. `tools/hw_seq.sh` runs a test list with this rule.

## 6. Ph1f (mlir-aie 1.5.0): shim BD ids, hang exit codes

- **Rule 6a (hang 2026-12-16 22:25, rt_expand__o2): a shim BD id may carry only one transfer per pass.** The o2 variant
  (output drained on both shim S2MM channels) gave the second output stream `P` shim BDs 6/7, but the residual's
  duplicated last tile already used BD 6 on MM2S1. `dma_memcpy_nd` writes the BD and pushes the task; the later write
  of BD 6 (MM2S residual) replaced the queued S2MM task's BD. The 1-column forms ran bit-exact (rt_expand_small__o2,
  res3_block_small__j2_o2, 9 runs each), the 16-core rt_expand__o2 hung on its first run. Neither 1.3.4 nor 1.5.0
  checks `id` reuse in `dma_memcpy_nd`. Found by listing `id = .. metadata = @..` in `design.mlir`. Fix: `P` uses BDs
  8/9, and `design/rt.py block_design` asserts unique shim BD ids per column and pass. Not yet re-run on hardware.
- **Rule 6b: a hang can exit 139, not 3.** The hung run ended as a python GPF after `xrt::run destructed` (rc 139); the
  driver lines came about 60 s later (rule 1b). `tools/hw_seq.sh` counted only rc 3 as a hang, so it ran 5 more designs
  (all rc 139, including the known-good res3_block) before rc 3; then `core` failed (`DRM_IOCTL_AMDXDNA_CREATE_HWCTX
  ... err=-22`), kernel log `aie2_smu_exec: smu cmd 4 failed`, `amdxdna_pm_resume_get: Resume failed: -22`: the device
  needs a reboot. Fix: hw_seq.sh treats every rc other than 0, 1, 2 as a hang (90 s wait, `core` once, stop), deletes
  `out/<test>.json` before a test (it had copied stale results of failed tests), and tools/ph1f_hw.sh stops its timing
  rounds after a STOP.
- **Rule 6c: a new DMA form alone on 1 column is not enough when the hazard is a race.** The BD-6 overwrite is timing
  dependent: the small form passed. A static check (6a) is the real guard.
- 1.5.0 compile-time checks that would have stopped Ph1d hangs: token without a wait, memory-tile BD parity, BD reuse of
  a live task, acquire/release pairs per BD (docs/upstream-issues.md 4).

# Upstream (mlir-aie) notes and issue drafts

Nothing here is posted. Checked against the public mlir-aie sources on 2026-12-16 (tags v1.3.4, v1.4.0, v1.4.2,
v1.4.5, v1.5.0 and main). This project used v1.3.4 until Ph1f; Ph1f re-checked every item on mlir-aie 1.5.0
(image npucnn:v150, docker/Dockerfile.v150) by compiling and decoding the instruction stream (tools/insts_decode.py).

## 1. `aiex.npu.push_queue` keeps 4 bits of the BD id: fixed upstream, no issue needed

- v1.3.4 `lib/Dialect/AIEX/Transforms/AIEDmaToNpu.cpp:179`: `cmd |= bd_id & 0xF;`. A memory tile has 48 BDs and its
  odd channels use BDs 24-47, so a push to an odd memory-tile channel starts BD id - 16 (our hangs 1-4, Ph1d).
- v1.4.0 and v1.4.2 (same file, PushQueuetoWrite32Pattern): `bdIdMask = tm.isMemTile(col, row) ? 0x3Fu : 0xFu`.
- v1.5.0 and main: `bdIdMask = (1 << Log2_32_Ceil(tm.getNumBDs(col, row))) - 1` (main, lines 239-241).
- Action: none upstream. Here: keep writing the queue register directly while on v1.3.4 (design/rt.py `emit_push`);
  `tools/insts_tokens.py` fails on a memory-tile queue write with the wrong BD parity. Drop the workaround after an
  upgrade to >= v1.4.0.
- **Ph1f re-check on 1.5.0: FIXED.** design/toolchain.py `PUSH_QUEUE_DIRECT` is off on >= 1.4.0. The 1.5.0 build of
  rt_3x3_small (push_queue, odd channels at BD 24+) has the same instruction stream as the 1.3.4 build with the direct
  register write: `tools/insts_decode.py --diff build/rt_3x3_small/insts.bin build150/rt_3x3_small/insts.bin` -> 0 of 77
  ops differ (also core: 0 of 11, core_rtm_plain: 0 of 41).

## 2. Runtime-task lowering on npu1 leaves out the memory tile's own-memory base (0x80000): fixed in v1.5.0

- v1.3.4 `lib/Dialect/AIEX/Transforms/AIEDMATasksToNPU.cpp:257-271`: the comment says "On AIE2 (NPU1), memtile DMAs
  address local memory directly starting at 0. Only add the offset for AIE2p." Our hardware runs say otherwise: the
  static lowering (and the CDO of a working static design) uses 0x80000 + offset on npu1, and so do all our passing
  runtime-written BDs (docs/dma-rules.md rule 5b).
- v1.5.0 same file, lines 409-414: the offset from `getMemLocalBaseAddress()` is added for every memory tile.
- Action: none upstream.
- **Ph1f re-check on 1.5.0: FIXED.** Probe `core_rtm_task` writes the memory-tile tasks with `aiex.dma_configure_task`
  + `dma_start_task`. Its ops equal those of `core_rtm_plain` (hand-written BDs + base) as a multiset on 1.5.0
  (`insts_decode.py --set`: 41 = 41, 0 differ). On 1.3.4 the same probe differs in 14 ops: every base word is written
  without 0x80000 (e.g. `mask 0xa0004 0x0` instead of `0x20000`), the bug. design/toolchain.py `MEM_TASKS`: on >= 1.5.0
  the engine (design/rt.py `emit_tasks`) uses the toolchain lowering; the multiset is the same for rt_3x3_small,
  rt_3x3_s2_small, rt_expand_small; the multi-pass graphs add only the 1.5.0 queue guards (mask polls, see below).

## 3. Memory-tile D2 wrap is never written by `npu.writebd` (checked 2026-12-17: not filed, no bug as drafted)

Title: npu1 memory-tile BD from the runtime sequence: D2 wrap (d2_size) is never written

Body:
> On npu1 (AIE2), `aiex.npu.writebd` for a memory tile writes D2 stride but not the D2 wrap field (word 4, bits
> 26:17); `AIEDmaToNpu.cpp` has `// TODO: D2Size` there (v1.3.4 line 639). `AIEDMATasksToNPU.cpp` (v1.5.0 line 1081)
> notes that d2_size is a dead field and that "the real D2 repeat count is carried entirely by buffer_length".
> That holds only while D2 is the outermost dimension that is used. A 4-dim memory-tile pattern (D3 stride used)
> needs a D2 wrap; with the field left at 0 we expect D3 never to step (not yet tested on hardware). v1.5.0 sets d2Size when d3 is present (AIEDmaToNpu.cpp:910-912); please
> confirm that this path is taken for `aiex.npu.writebd` and `dma_configure_task` on memory tiles, and add a lit test
> with a 4-dim memory-tile BD whose D2 wrap is smaller than buffer_length / (d0 * d1).
> Seen with mlir-aie v1.3.4 on a Ryzen 5 7640U (npu1). Our runs only use 3 dims (D2 unwritten, outermost), which
> are bit-exact; we have not run a 4-dim memory-tile BD from the runtime sequence.

Before posting: rebuild the same 4-dim BD with the newest release, decode the instruction stream (word 4 of the BD)
and post only if D2 wrap is still 0.

- **Ph1f re-check on 1.5.0: no longer a silent bug; do not post.** `tools/check_d2wrap.py` (compile only):
  - 1.3.4: a memory-tile `npu.writebd` with d2_size = 5 encodes d2w = 0 (word 4), as above.
  - 1.5.0: `npu.writebd` with `d3_size`/`d3_stride` on an npu1 memory tile is refused: "d3_size/d3_stride need a fourth
    addressing dimension, which this tile's buffer descriptors do not have". A 4-dim `aie.dma_bd` in a
    `dma_configure_task` whose length is larger than its lowest three dims is refused: "Buffer descriptor length does
    not match length of transfer expressed by lowest three dimensions ... 480 bytes ... 240 bytes".
  So on 1.5.0 a runtime-sequence memory-tile BD has 3 dims (plus BD iteration), checked at compile time; the static
  lowering keeps 4 (bis_ring_even). Our designs use 3 dims, so nothing changes. A feature request (D3 for runtime
  memory-tile BDs on npu1) is possible, not a bug report.

- **Upstream check 2026-12-17 (mlir-aie 1.5.1.dev61+g31a6e0c, main 8b8a1fd):** no duplicate (gh search of issues and PRs: writebd,
  d2_size, D2 wrap, memtile d3; PR 4087 is about MemTile padding, not this). Still true on dev61: `npu.writebd` on an npu1 memory
  tile with d2_size = 5 encodes word 4 wrap = 0; d3_size/d3_stride refused; a 4-dim `dma_bd` needs length = lowest three dims and
  the fourth (outermost) dim becomes BD iteration (decoded: iter wrap 2, iter step 4096 B, D2 wrap 0, D3 step 0). So the
  hypothesis "D3 never steps" does not hold: the runtime path never emits D3. Residual: `writebd` accepts d2_size and drops it
  (low severity, verifier gap). Do not file as a bug. Text and repro: see the upstream issue (link added when it is filed).
## 4. New in 1.5.0 (Ph1f): checks that catch our earlier hangs at compile time

- **Token without a wait:** `bis_split_onewait_even` (the probe that keeps the hanging form of docs/dma-rules.md rule 1)
  no longer builds: "ends with 1 task-completion token no await consumes on tile (0,0) S2MM channel 0". On 1.3.4 it
  built and hung on its third run.
- **BD parity:** a memory-tile BD id on a channel of the wrong parity is refused ("partitions its buffer descriptors by
  channel parity"), the rule that push_queue broke in 1.3.4.
- **BD reuse:** a `dma_configure_task` that names the BD id of a live task is refused until `dma_await_task` or
  `dma_free_task` (design/rt.py frees each pass's tasks after its waits; free emits no instruction).
- **Queue guard:** before a push that may find the task queue full the lowering adds a mask poll (op 4: wait until
  bit 22 of the channel status, the top bit of the queue size, is 0). Seen on shim MM2S status 0x1D228/0x1D22C and
  memory-tile status 0xA0660+. tools/insts_tokens.py and insts_decode.py know op 4.
- **Syntax changes** that every hand-written MLIR emitter meets (design/toolchain.py): `aie.use_lock` and
  `aiex.set_lock` take the value as an i32 SSA operand; `aiex.npu.write32`/`maskwrite32` take address, value, mask as
  i32 operands; `aiex.npu.push_queue ... bd_id %b repeat %r`; `aie.dma_bd(%buf : T offset = O len = L sizes = [...]
  strides = [...])`; `#aie.bd_iteration<size = S, stride = B, current = 0>` on `aie.dma_bd` (true values, not raw).
- Warning (not an error) on every design: "may exit with 1 DMA transfer(s) neither awaited nor freed" for shim MM2S
  inputs without a token; harmless here (rule 1: MM2S needs no wait).

# DMA and memory-tile limits met in the GEMM and attention designs

The hang rules (one `dma_wait` per shim S2MM transfer, 90 s idle after a hang, safe forms, bisecting a stall) are in
[../dma-rules.md](../dma-rules.md). This page lists what the performance work ([gemm.md](gemm.md), [attention.md](attention.md))
added or confirmed: limits that shaped the designs. Every item was met while building a design on one Ryzen 5 7640U.

## 1. Buffer-descriptor (BD) limits

| Limit | Value | Consequence seen |
|---|---|---|
| BDs per memory tile | 48; even channels use BD 0 to 23, odd channels BD 24 to 47, both directions together | the split-slab GEMM (2 segments, tile-granular locks) uses 12 or 24 BDs per parity; a third segment needs a channel and parity remap (estimated 0.03 us/step, not built) |
| Dimension size in a BD | an explicit size above 1023 is rejected (innermost size counts 32-bit words); a plain linear BD has none | see [../dma-rules.md](../dma-rules.md) section 3 |
| Granularity | 32-bit words: offsets, lengths and strides multiples of 4 bytes | see [../dma-rules.md](../dma-rules.md) section 3 |
| Where the A re-block runs | the re-block of the A tile into L1 (8-byte strides) in the core S2MM BD costs 0.14 us/step | done in the memory-tile MM2S BD instead: gain 0.095 us/step at R=63, none at R=24 |
| Chain of BDs for replay | one 12-BD chain re-reads a 396 KB K/V head once per Q round | host K/V buffer 95 MB -> 7.9 MB per layer ([attention.md](attention.md)) |

## 2. Lock values

- BD acquire and release values stay in 1 to 63. The GEMM replay count R is a lock value, so R is at most 63 (M = 63 x 64 = 4032).
- A memory-tile BD takes either no lock or one acquire plus one release. The K/V replay chain needs a dummy lock to satisfy this.
- The split slab (2 segments, tile-granular locks) removed most of the slab reload stall (3.916 -> 3.842 us/step at R=63, against the memory-tile re-block alone; about
  0.08 us/step of stall is left).
- Acquire values up to 13 and release values of 4 are verified on hardware ([../dma-rules.md](../dma-rules.md) section 2).

## 3. Memory-tile limits

- 512 KB per memory tile. The GEMM W slab is 357 KB per column (S=10): a second copy for double
  buffering does not fit. One K/V head of the attention design is 396 KB: only one head fits, so each head load stalls the
  column (0.4 ms per layer in total).
- 6 S2MM channels per memory tile. The GEMM column uses all 6, so a second shim channel for W is not possible; column 0 would still
  gate the array.
- One shim channel moves 4 B/cycle (4.1 GB/s at 1028 MHz): the 357 KB slab takes 89 us on the wire (measured 90 to 135 us per
  group). That is the reload stall of the first GEMM design.
- A tiles can be sent once from one shim channel to four memory-tile destinations (multicast): the DDR traffic falls by
  half (12.5 -> 6.5 GB/s for the whole GEMM) with exact results. It changed no time because DDR is not the limit.
- K/V tiles of the attention design are broadcast from one memory-tile MM2S channel to the 4 cores of a column.

## 4. Simulation before hardware

A tile-granular simulation of locks, DMAs and streams (stream order and deadlock) was run for the attention designs before each hardware run.
Like the functional simulator in [../dma-rules.md](../dma-rules.md) section 4, it does not model tokens, timing or BD limits;
the replay locks were not mutation-tested.

## 5. Not used

- A second shim MM2S channel for W per column: no free memory-tile S2MM channel.
- Double-buffered W slab: does not fit the memory tile.
- Per-core timer reads: stall for ever when `Core_Processor_Bus` is off ([../dma-rules.md](../dma-rules.md) section 3); time on the host.

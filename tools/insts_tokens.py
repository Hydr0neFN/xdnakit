#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Count completion tokens and waits in an npu1 instruction stream. Usage: insts_tokens.py insts.bin [...]

A shim DMA task that issues a token (bit 31 of the task-queue write) needs a sync op (0x80) that takes it. More tokens
than syncs: the run ends early and the stale tokens hang a later run (docs/dma-rules.md). Exit 1 on a mismatch.
Op layout (mlir-aie 1.3.4 transaction format): 0 write32 (24 B), 1 block write (size in word 3), 3 mask write (28 B),
0x80 sync and 0x81 address patch (size in word 1).
"""
import struct, sys

QUEUE = {0x1D204: "S2MM0", 0x1D20C: "S2MM1", 0x1D214: "MM2S0", 0x1D21C: "MM2S1"}   # shim DMA task-queue registers
QUEUE.update({(1 << 20) | (0xA0604 + 8 * c): f"mem S2MM{c}" for c in range(6)})     # memory tile (row 1), design/rt.py
QUEUE.update({(1 << 20) | (0xA0634 + 8 * c): f"mem MM2S{c}" for c in range(6)})
COL_SHIFT = 25                                                                     # column bits of a tile address


def scan(path):
    a = open(path, "rb").read(); w = struct.unpack(f"<{len(a) // 4}I", a); i, n_ops = 4, w[2]; tokens, tasks, syncs = [], [], 0
    for _ in range(n_ops):
        op = w[i]
        if op == 0:
            addr, val = w[i + 2], w[i + 4]; q = QUEUE.get(addr & ((1 << COL_SHIFT) - 1))
            if q:
                tasks.append((addr >> COL_SHIFT, q, val & 0x3F))
                if q.startswith("mem") and (val & 0x3F >= 24) != (int(q[-1]) % 2 == 1):   # BD 0-23 even, 24-47 odd channels
                    raise ValueError(f"{path}: {q} started at BD {val & 0x3F} (wrong parity: the BD id was cut)")
                if val >> 31: tokens.append((addr >> COL_SHIFT, q, val & 0x3F))
            size = 24
        elif op == 1: size = w[i + 3]
        elif op in (3, 4): size = 28                                            # mask write, mask poll (1.5.0)
        elif op in (0x80, 0x81): size = w[i + 1]; syncs += op == 0x80
        else: raise ValueError(f"{path}: unknown op {op:#x} at word {i}")
        i += size // 4
    return tasks, tokens, syncs


if __name__ == "__main__":
    bad = 0
    for p in sys.argv[1:]:
        tasks, tokens, syncs = scan(p); ok = len(tokens) == syncs; bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {p}: {len(tasks)} tasks, {len(tokens)} tokens {sorted(set(t[1] for t in tokens))}, {syncs} syncs")
    sys.exit(1 if bad else 0)

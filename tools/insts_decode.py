#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Decode an npu1 instruction stream (insts.bin) into one line per op; memory-tile BDs as fields.
Usage: insts_decode.py insts.bin            print the ops
       insts_decode.py --diff A.bin B.bin   print ops that differ (same op order assumed; a length change is reported)
       insts_decode.py --set A.bin B.bin    the same ops in any order?
Ops: 0 write32, 1 block write (BDs), 3 mask write, 4 mask poll (wait until reg & mask == value), 0x80 sync, 0x81 address patch (docs/dma-rules.md, Ph1e).
Used to compare the mlir-aie 1.3.4 and 1.5.0 builds of one design (Ph1f) before any hardware run."""
import struct, sys


def ops(path):
    a = open(path, "rb").read(); w = struct.unpack(f"<{len(a) // 4}I", a); i, n, out = 4, w[2], []
    hdr = w[:4]
    for _ in range(n):
        op = w[i]
        if op == 0: out.append(("w32", w[i + 2], [w[i + 4]])); sz = 24
        elif op == 1: sz = w[i + 3]; out.append(("blk", w[i + 2], list(w[i + 4:i + sz // 4])))
        elif op == 3: out.append(("mask", w[i + 2], [w[i + 4], w[i + 5]])); sz = 28
        elif op == 4: out.append(("poll", w[i + 2], [w[i + 4], w[i + 5]])); sz = 28    # mask poll (mlir-aie 1.5.0)
        elif op in (0x80, 0x81): sz = w[i + 1]; out.append(("sync" if op == 0x80 else "patch", 0, list(w[i + 2:i + sz // 4])))
        else: raise SystemExit(f"{path}: unknown op {op:#x} at word {i}")
        i += sz // 4
    return hdr, out


def membd(v):
    return dict(len=v[0] & 0x1FFFF, base=v[1] & 0x7FFFF, next=(v[1] >> 20) & 0x3F, use_next=(v[1] >> 19) & 1,
                d0w=(v[2] >> 17) & 0x3FF, d0s=v[2] & 0x1FFFF, d1w=(v[3] >> 17) & 0x3FF, d1s=v[3] & 0x1FFFF,
                d2w=(v[4] >> 17) & 0x3FF, d2s=v[4] & 0x1FFFF, d3s=v[5] & 0x1FFFF, itcur=(v[6] >> 23) & 0x3F,
                itw=(v[6] >> 17) & 0x3F, its=v[6] & 0x1FFFF, valid=v[7] >> 31, relv=(v[7] >> 24) & 0x7F,
                relid=(v[7] >> 16) & 0xFF, acqen=(v[7] >> 15) & 1, acqv=(v[7] >> 8) & 0x7F, acqid=v[7] & 0xFF)


def text(kind, adr, v):
    col, row, reg = adr >> 25, (adr >> 20) & 0x1F, adr & 0xFFFFF
    s = f"{kind:5} c{col}r{row} {reg:#07x} "
    if kind == "blk" and row == 1 and 0xA0000 <= reg < 0xA0600 and len(v) == 8:
        return s + f"memBD{(reg - 0xA0000) // 0x20} " + " ".join(f"{k}={x}" for k, x in membd(v).items())
    if kind == "blk" and row == 0: return s + f"shimBD{(reg - 0x1D000) // 0x20} " + " ".join(hex(x) for x in v)
    if kind == "w32" and row == 1 and reg >= 0xA0600: return s + f"queue bd={v[0] & 0x3F} repeat={(v[0] >> 16) & 0xFF} token={v[0] >> 31}"
    return s + " ".join(hex(x) for x in v)


if __name__ == "__main__":
    if sys.argv[1] == "--set":                                  # same ops in any order (task vs writebd lowering)
        (_, a), (_, b) = ops(sys.argv[2]), ops(sys.argv[3]); ka = sorted(map(repr, a)); kb = sorted(map(repr, b))
        only_a = [x for x in a if repr(x) not in kb]; only_b = [x for x in b if repr(x) not in ka]
        for x in only_a: print("only A", text(*x))
        for x in only_b: print("only B", text(*x))
        print(f"same multiset of ops: {ka == kb} (A {len(a)}, B {len(b)}, only A {len(only_a)}, only B {len(only_b)})")
        sys.exit(0 if ka == kb else 1)
    if sys.argv[1] == "--diff":
        (ha, a), (hb, b) = ops(sys.argv[2]), ops(sys.argv[3]); nd = 0
        print(f"header A {[hex(x) for x in ha]} ops {len(a)}; B {[hex(x) for x in hb]} ops {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y: nd += 1; print(f"#{i}\n  A {text(*x)}\n  B {text(*y)}")
        print(f"differing ops: {nd} of {min(len(a), len(b))}" + (f"; length differs {len(a)} vs {len(b)}" if len(a) != len(b) else ""))
        sys.exit(1 if nd or len(a) != len(b) else 0)
    for p in sys.argv[1:]:
        h, o = ops(p); print(f"===== {p} header {[hex(x) for x in h]} ops {len(o)}")
        for x in o: print(text(*x))

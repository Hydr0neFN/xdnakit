#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""C2a, part 2: an instruction stream that runs FC2 inside hardware context X (no context F).

    python3 examples/whisper-encoder/fc2_in_x.py X_CDO F_CDO F_INSTS OUT_INSTS [--list FILE]

X_CDO   work/cdo_main/main_aie_cdo_init.bin of the qkv build (context X)
F_CDO   the same file of the fc2 build (F_rb, programs/c2a_prog.py)
F_INSTS insts.bin of the fc2 build
build.py runs this as the step "fc2x" and writes $BUILD/whisper_encoder/fc2x/insts.bin.

Why this works: the core tiles of F_rb and X are identical (same ELFs, core BDs, locks). Only the stream switches, the shim mux and the memory-tile
DMAs differ. The new stream is a prelude of register writes, then the normal FC2 stream:
  1. reset and release all 6 + 6 DMA channels of every memory tile (control bit 1),
  2. stream switch and shim mux: registers that only X sets go to 0, every register where F_rb differs gets the F_rb value,
  3. the memory-tile BDs that F_rb writes (8 words each), 4. the memory-tile lock values of F_rb, 5. the memory-tile queue starts in the order of F_rb.
There is no postlude. The firmware reloads the configuration of X on the next context switch to X, so FC2 must be followed by a run on another
context (the layer loop: next layer norm on context A, or the next window). Do not start an X pass right after this stream.
Checked on the device: the X output after one tainted run differed in 11.7 MB; after one run on context A it was identical again.
"""
import argparse
import struct

MT = 1                                        # row of the memory tile


# ---- CDO v2 parser (register writes of an AIE init CDO)
def parse(path):
    b = open(path, "rb").read()
    w = struct.unpack("<%dI" % (len(b) // 4), b)
    i, out = w[0] + 1, []                     # word 0 = number of remaining header words
    while i < len(w):
        h = w[i]
        cmd, mod, ln = h & 0xFF, (h >> 8) & 0xFF, (h >> 16) & 0xFF
        i += 1
        if ln == 0xFF:
            ln = w[i]
            i += 1
        p = w[i:i + ln]
        i += ln
        if mod != 1:
            out.append(("?", h, p))
        elif cmd == 0x07:                                     # mask_write64: hi lo mask val
            out.append(("mw", (p[0] << 32) | p[1], p[3], p[2]))
        elif cmd == 0x08:                                     # write64
            out.append(("w", (p[0] << 32) | p[1], p[2], 0xFFFFFFFF))
        elif cmd in (0x05, 0x09):                             # dma_write64: hi lo data...
            a = (p[0] << 32) | p[1]
            for k, v in enumerate(p[2:]):
                out.append(("w", a + 4 * k, v, 0xFFFFFFFF))
        elif cmd == 0x06:
            out.append(("poll", (p[0] << 32) | p[1], p[3], p[2]))
        elif cmd == 0x04:
            out.append(("delay", 0, p[0] if p else 0, 0))
        elif cmd != 0x11:
            out.append(("?", h, p))
    return out


def loc(a):
    return (a >> 25) & 0x7F, (a >> 20) & 0x1F, a & 0xFFFFF


def region(a):
    c, r, o = loc(a)
    if r == 0:
        if 0x1D000 <= o < 0x1D200: return "shim_bd"
        if 0x1D200 <= o < 0x1D300: return "shim_dmactl"
        if 0x14000 <= o < 0x14400: return "shim_lock"
        if 0x3F000 <= o < 0x3F400: return "shim_ss"
        if 0x1F000 <= o < 0x1F020: return "shim_mux"
        return "shim_%x" % o
    if r == 1:
        if 0xA0000 <= o < 0xA0600: return "mt_bd"
        if 0xA0600 <= o < 0xA0700: return "mt_dmactl"
        if 0xC0000 <= o < 0xC0400: return "mt_lock"
        if 0xB0000 <= o < 0xB0400: return "mt_ss"
        return "mt_%x" % o
    if 0x1D000 <= o < 0x1D200: return "core_bd"
    if 0x1DE00 <= o < 0x1DF00: return "core_dmactl"
    if 0x1F000 <= o < 0x1F400: return "core_lock"
    if 0x3F000 <= o < 0x3F400: return "core_ss"
    if 0x32000 <= o < 0x32100: return "core_ctl"
    if o < 0x10000: return "core_dm"
    return "core_%x" % o


def state(ops):
    """final register image: address -> value"""
    s = {}
    for op in ops:
        if op[0] in ("w", "mw"):
            _, a, v, m = op
            s[a] = (s.get(a, 0) & ~m) | (v & m)
    return s


# ---- instruction stream (NPU instruction words): header of 4 words, then ops
def w32(a, v):
    return [0, 0, a, 0, v & 0xFFFFFFFF, 0x18]            # write32


def blk(a, vals):
    return [1, 0, a, 16 + 4 * len(vals)] + list(vals)    # blockwrite


def insts_read(p):
    b = open(p, "rb").read()
    w = list(struct.unpack("<%dI" % (len(b) // 4), b))
    return w[:4], w[4:]


def insts_write(p, hdr, ops, tail_words, tail_n):
    body = [x for op in ops for x in op] + tail_words
    h = [hdr[0], hdr[1], len(ops) + tail_n, 16 + 4 * len(body)]
    open(p, "wb").write(struct.pack("<%dI" % (4 + len(body)), *(h + body)))


def merge(xcdo, fcdo, finsts, out, listing=None):
    X, F = parse(xcdo), parse(fcdo)
    sx, sf = state(X), state(F)
    ops, lst = [], []

    def add(op, why):
        ops.append(op)
        lst.append("%-6s 0x%08x %s" % ("w32" if op[0] == 0 else "blk", op[2], why))

    cols = sorted({loc(a)[0] for a in sf if loc(a)[1] == MT})
    for c in cols:                                       # 1. reset, then release, all memtile DMA channels (S2MM 0-5 at 0xA0600, MM2S 0-5 at 0xA0630)
        base = (c << 25) | (MT << 20)
        for v, why in ((2, "reset"), (0, "unreset")):
            for ch in range(6):
                for r in (0xA0600, 0xA0630):
                    add(w32(base | (r + 8 * ch), v), why)
    ss = lambda a: region(a) in ("core_ss", "mt_ss", "shim_ss", "shim_mux")
    for a in sorted(a for a in sx if ss(a) and a not in sf):             # 2. stream switch and shim mux
        add(w32(a, 0), "ss off " + region(a))
    for a in sorted(a for a in sf if ss(a) and sx.get(a) != sf[a]):
        add(w32(a, sf[a]), "ss F " + region(a))
    other = sorted({region(a) for a in set(sx) | set(sf) if sx.get(a) != sf.get(a) and not ss(a)})
    if not set(other) <= {"mt_bd", "mt_lock", "mt_dmactl"}:
        raise SystemExit(f"X and F differ in regions the prelude does not handle: {other} (the core tiles are not identical)")
    bds = sorted({a & ~0x1F for a in sf if region(a) == "mt_bd"})        # 3. memory-tile BDs of F
    for b in bds:
        add(blk(b, [sf.get(b + 4 * k, 0) for k in range(8)]), "F memBD%d c%d" % (((b & 0xFFFFF) - 0xA0000) // 0x20, loc(b)[0]))
    for a in sorted(a for a in set(sx) | set(sf) if region(a) == "mt_lock"):          # 4. memory-tile locks: F init value (X leaves runtime values)
        add(w32(a, sf.get(a, 0)), "lock")
    qa = [0xA0604 + 8 * k for k in range(6)] + [0xA0634 + 8 * k for k in range(6)]
    q = [o for o in F if o[0] == "w" and region(o[1]) == "mt_dmactl" and (o[1] & 0xFFFFF) in qa]     # 5. queue starts, F order
    for o in q:
        add(w32(o[1], o[2]), "queue")
    hdr, body = insts_read(finsts)
    insts_write(out, hdr, ops, body, hdr[2])
    if listing:
        open(listing, "w").write("\n".join(lst) + "\n")
    return dict(prelude_ops=len(ops), prelude_words=sum(len(o) for o in ops), queue=len(q), bds=len(bds), f_ops=hdr[2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("x_cdo")
    ap.add_argument("f_cdo")
    ap.add_argument("f_insts")
    ap.add_argument("out")
    ap.add_argument("--list", help="write the list of prelude ops to this file")
    a = ap.parse_args()
    print(merge(a.x_cdo, a.f_cdo, a.f_insts, a.out, a.list))

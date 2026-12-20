#!/usr/bin/env python3
"""C2a: build instruction streams that run fc2 (F_rb design) inside the X context (t3b_x.xclbin, same core ELFs/BDs/locks).
mkmerge.py XCDO FCDO FINSTS OUTDIR
 OUTDIR/m_fc2.bin  = prelude (memtile channel reset, X->F stream switch + shim mux diff, F memtile BDs, F memtile lock inits, F memtile queue starts) + F_rb insts
 OUTDIR/taint.bin  = U1 probe: swap the base addresses of the two memtile MM2S0 BDs of X in every column (wrong output, no lock change)
 OUTDIR/m_list.txt = prelude op listing"""
import struct, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cdo

def w32(a, v): return [0, 0, a, 0, v & 0xFFFFFFFF, 0x18]
def blk(a, vals): return [1, 0, a, 16 + 4 * len(vals)] + list(vals)
def nops(words):           # count ops in a list of op word lists
    return len(words)

def insts_read(p):
    b = open(p, "rb").read(); w = list(struct.unpack("<%dI" % (len(b) // 4), b)); return w[:4], w[4:]

def insts_write(p, hdr, ops, tail_words, tail_n):
    body = [x for op in ops for x in op] + tail_words
    h = [hdr[0], hdr[1], len(ops) + tail_n, 16 + 4 * len(body)]
    open(p, "wb").write(struct.pack("<%dI" % (4 + len(body)), *(h + body)))

def main(xc, fc, fi, od):
    os.makedirs(od, exist_ok=True)
    X, F = cdo.parse(xc), cdo.parse(fc); sx, sf = cdo.state(X), cdo.state(F)
    ops, lst = [], []
    def add(op, why): ops.append(op); lst.append("%-6s 0x%08x %s %s" % ("w32" if op[0] == 0 else "blk", op[2], " ".join("%08x" % v for v in op[4:5] if op[0] == 0) if op[0] == 0 else "n=%d" % (len(op) - 4), why))
    MT = 1
    cols = sorted({cdo.loc(a)[0] for a in sf if cdo.loc(a)[1] == MT})
    # 1. reset all memtile DMA channels (S2MM 0-5 at 0xA0600 + 8ch, MM2S 0-5 at 0xA0630 + 8ch), then release reset
    for c in cols:
        base = (c << 25) | (MT << 20)
        for ch in range(6):
            for r in (0xA0600, 0xA0630): add(w32(base | (r + 8 * ch), 0x2), "reset")
        for ch in range(6):
            for r in (0xA0600, 0xA0630): add(w32(base | (r + 8 * ch), 0x0), "unreset")
    # 2. stream switch + shim mux: X-only addresses -> 0 first, then every differing F value
    ss = lambda a: cdo.region(a) in ("core_ss", "mt_ss", "shim_ss", "shim_mux")
    for a in sorted(a for a in sx if ss(a) and a not in sf): add(w32(a, 0), "ss off " + cdo.region(a))
    for a in sorted(a for a in sf if ss(a) and sx.get(a) != sf[a]): add(w32(a, sf[a]), "ss F " + cdo.region(a))
    # sanity: no other differing region except memtile BD / lock / dma ctl
    other = sorted({cdo.region(a) for a in set(sx) | set(sf) if sx.get(a) != sf.get(a) and not ss(a)})
    assert set(other) <= {"mt_bd", "mt_lock", "mt_dmactl"}, other
    # 3. F memtile BDs: every BD F's CDO writes (8 words each)
    bds = sorted({a & ~0x1F for a in sf if cdo.region(a) == "mt_bd"})
    for b in bds: add(blk(b, [sf.get(b + 4 * k, 0) for k in range(8)]), "F memBD%d c%d" % (((b & 0xFFFFF) - 0xA0000) // 0x20, cdo.loc(b)[0]))
    # 4. memtile lock values: F init for every lock either CDO touches (runtime values of X are stale)
    locks = sorted(a for a in set(sx) | set(sf) if cdo.region(a) == "mt_lock")
    for a in locks: add(w32(a, sf.get(a, 0)), "lock")
    # 5. memtile queue starts in F's CDO order
    q = [o for o in F if o[0] == "w" and cdo.region(o[1]) == "mt_dmactl" and (o[1] & 0xFFFFF) in [0xA0604 + 8 * k for k in range(6)] + [0xA0634 + 8 * k for k in range(6)]]
    for o in q: add(w32(o[1], o[2]), "queue")
    hdr, body = insts_read(fi)
    nf = hdr[2]
    # c7 epilogue: after the F insts, put every stream switch / shim mux address back to its X value (0 if X does not set it), so an
    # X program that follows without a context switch (the next window's NPU frontend) sees X routing and no F-only route (col-0 multicast branch)
    epi = [w32(a, sx.get(a, 0)) for a in sorted(set(sx) | set(sf)) if ss(a) and sx.get(a) != sf.get(a)]
    ew = [x for op in epi for x in op]
    insts_write(od + "/m_fc2.bin", hdr, ops, body + ew, nf + len(epi))
    print("epilogue ops", len(epi))
    open(od + "/m_list.txt", "w").write("\n".join(lst) + "\n")
    print("prelude ops", len(ops), "words", sum(len(o) for o in ops), "queue", len(q), "bds", len(bds), "locks", len(locks), "F ops", nf)
    return
    # taint: X MM2S0 BD pair per memtile column
    tops = []
    for c in cols:
        base = (c << 25) | (MT << 20)
        qv = [o for o in X if o[0] == "w" and o[1] == base | 0xA0634][0][2]
        b0 = qv & 0x3F; a0 = base | (0xA0000 + 0x20 * b0)
        b1 = (sx[a0 + 4] >> 20) & 0x3F; a1 = base | (0xA0000 + 0x20 * b1)
        v0 = [sx.get(a0 + 4 * k, 0) for k in range(8)]; v1 = [sx.get(a1 + 4 * k, 0) for k in range(8)]
        assert (v1[1] >> 20) & 0x3F == b0 and v0[0] == v1[0], (c, b0, b1)
        m = 0x7FFFF
        n0 = list(v0); n1 = list(v1); n0[1] = (v0[1] & ~m) | (v1[1] & m); n1[1] = (v1[1] & ~m) | (v0[1] & m)
        assert n0[1] != v0[1]
        tops += [blk(a0, n0), blk(a1, n1)]
        print("taint col", c, "MM2S0 BDs", b0, b1, "base", hex(v0[1] & m), hex(v1[1] & m))
    insts_write(od + "/taint.bin", hdr, tops, [], 0)

if __name__ == "__main__":
    main(*sys.argv[1:5])

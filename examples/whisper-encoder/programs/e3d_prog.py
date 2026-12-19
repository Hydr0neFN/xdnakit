# SPDX-License-Identifier: Apache-2.0
"""E3b (E3 with K/V replay in the memory tile): fused flash attention on NPU1 columns (Whisper-large encoder: 1500 tokens, 20 heads, dk 64, bf16).
Per column: shim ch0 -> memtile -> broadcast to the 4 cores: the K/V tile stream (per head, per round of 4 Q blocks: 24 x [K_j, V_j], WT bytes each);
shim ch1 -> memtile -> one 4 KB Q tile (32 query rows) per core and round; each core -> memtile -> shim: one 4 KB bf16 output tile per round.
Core: online softmax over the 24 key blocks of 64 keys (kernels/e3d_fa.cc), all state in L1 (fp32 scores, accumulator, row stats).
E3b: the 48 K/V tiles of a head (KVB bytes) are loaded into one memory-tile buffer once and replayed 12x (one MM2S BD per round, only the first waits
for the data, only the last frees the buffer). Host stream per column with H heads: x = H*KVB, w = H*12*4 Q tiles, y = H*12*4 out tiles."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [ROOT, HERE]   # ROOT = xdnakit root (design/, devices/)
from devices import npu1 as hw                       # noqa: E402
from design import toolchain                         # noqa: E402
from design.mlir import ACQ, BD, Design, mem         # noqa: E402

NC = hw.CORE_ROWS
QT, WT, ST_B, OA_B, P_B = 4096, 64 + 8192, 2048, 8192, 4096     # Q / out tile, K|V tile (64 B header + data), state, Oacc, P bytes
S_B = 8192                                           # fp32 scores of a 32 x 64 block
NKB, ROUNDS = 24, 12                                 # 64-key blocks (1536 padded keys), rounds per head (12 x 4 cores x 32 rows = 1536)
STACK = 2048
# L1 (bank = 16 KB): bank0 stack, Oacc, state, P | bank1-2 K/V ring | bank2 Q ring, out | bank3 S
ADDR = dict(oacc=2048, st=10240, p=12288, w0=16384, w1=16384 + WT, a0=16384 + 2 * WT, a1=16384 + 2 * WT + QT, o=16384 + 2 * WT + 2 * QT, s=49152)
assert ADDR["o"] + QT <= 49152 and all(v % 32 == 0 for v in ADDR.values())
KVB = 2 * 24 * (64 + 8192)                           # K/V tiles of one head (48 x WT)
TY = dict(a=mem(QT), w=mem(WT), s=mem(S_B), p=mem(P_B), st=mem(ST_B), oa=mem(OA_B), o=mem(QT))


class BDn(BD):
    """BD whose acquire / release may be None (no lock); ntok = stream tiles (WT bytes) it moves (sim only)."""
    def __init__(self, acq, buf, size, length, rel, ntok=1):
        self.acq, self.buf, self.size, self.off, self.len, self.rel, self.ty, self.dims, self.ntok = acq, buf, size, 0, length, rel, "i8", [], ntok


class D2(Design):
    def dma(self, kind, tile, chans):
        from design import toolchain as tc
        if not any(b.acq is None or b.rel is None for _, _, bs in chans for b in bs): return super().dma(kind, tile, chans)
        assert kind == "memtile_dma"
        use = [sum(len(b) for _, c, b in chans if c % 2 == p) for p in (0, 1)]; self.bds[tile] = use
        assert max(use) <= hw.MEM_BDS_PER_PARITY, f"{tile}: BDs per channel parity {use}"
        L = [f"%{tile}_dma = aie.{kind}(%{tile}) {{"]
        for i, (d, c, bds) in enumerate(chans):
            nxt = f"^s{i + 1}" if i + 1 < len(chans) else "^end"
            if i: L.append(f"^s{i}:")
            self.chans[tile, d, c] = bds
            L.append(f"  %{tile}_{i} = aie.dma_start({d}, {c}, ^c{i}_0, {nxt})")
            for j, b in enumerate(bds):
                L.append(f"^c{i}_{j}:")
                if b.acq:
                    pa, va = tc.lock_value(b.acq[1]); L += ["  " + x for x in pa] + [f"  aie.use_lock(%{b.acq[0]}, {ACQ}, {va})"]
                L.append("  " + tc.dma_bd(b.buf, mem(b.size, b.ty), b.off, b.len, b.dims))
                if b.rel:
                    pr, vr = tc.lock_value(b.rel[1]); L += ["  " + x for x in pr] + [f"  aie.use_lock(%{b.rel[0]}, Release, {vr})"]
                L.append(f"  aie.next_bd ^c{i}_{(j + 1) % len(bds)}")
        self.L += ["    " + x for x in L + ["^end:", "  aie.end", "}"]]


def add_fns(d, obj="e3d.o", split=False):
    t = TY
    d.fn("fa_init", (t["oa"], t["st"]), obj=obj)
    if split: d.fn("fa_qk", (t["a"], t["w"], t["s"]), obj=obj); d.fn("fa_sm", (t["s"], t["p"], t["st"]), obj=obj)
    else: d.fn("fa_k", (t["a"], t["w"], t["s"], t["p"], t["st"]), obj=obj)
    d.fn("fa_v", (t["w"], t["p"], t["oa"], t["st"]), obj=obj); d.fn("fa_fin", (t["o"], t["oa"], t["st"], t["s"], t["p"]), obj=obj)


def add_core(d, t, split=False, TW=WT):
    for n, size in (("a0", QT), ("a1", QT), ("w0", WT), ("w1", WT), ("o", QT), ("oacc", OA_B), ("st", ST_B), ("p", P_B), ("s", S_B)):
        d.buf(f"{n}_{t}", t, size, addr=ADDR[n])
    for n, v in (("ap", 2), ("ac", 0), ("wp", 2), ("wc", 0), ("op", 1), ("oc", 0)): d.lock(f"{n}_{t}", t, v)
    d.dma("mem", t, [("S2MM", 0, [BD((f"ap_{t}", 1), f"a{i}_{t}", QT, 0, QT, None, (f"ac_{t}", 1)) for i in (0, 1)]),
                     ("S2MM", 1, [BD((f"wp_{t}", 1), f"w{i}_{t}", WT, 0, TW, None, (f"wc_{t}", 1)) for i in (0, 1)]),
                     ("MM2S", 0, [BD((f"oc_{t}", 1), f"o_{t}", QT, 0, QT, None, (f"op_{t}", 1))])])
    one = "%lk1" if toolchain.LOCK_VALUE_SSA else "1"
    B = ["%lk1 = arith.constant 1 : i32"] * toolchain.LOCK_VALUE_SSA + ["%c0 = arith.constant 0 : index", "%c1 = arith.constant 1 : index",
         f"%ck = arith.constant {NKB} : index", "%cmax = arith.constant 9223372036854775806 : index", "scf.for %n = %c0 to %cmax step %c1 {"]
    ty = TY; sym = lambda n: f"%{n}_{t}"
    for i in (0, 1):
        B += ["  " + x for x in [
            f"aie.use_lock({sym('ac')}, {ACQ}, {one})", f"func.call @fa_init({sym('oacc')}, {sym('st')}) : ({ty['oa']}, {ty['st']}) -> ()",
            "scf.for %j = %c0 to %ck step %c1 {",
            f"  aie.use_lock({sym('wc')}, {ACQ}, {one})",
            *([f"  func.call @fa_qk({sym(f'a{i}')}, {sym('w0')}, {sym('s')}) : ({ty['a']}, {ty['w']}, {ty['s']}) -> ()",
               f"  aie.use_lock({sym('wp')}, Release, {one})",           # K tile free: the next K streams in while the softmax runs
               f"  func.call @fa_sm({sym('s')}, {sym('p')}, {sym('st')}) : ({ty['s']}, {ty['p']}, {ty['st']}) -> ()"] if split else
              [f"  func.call @fa_k({sym(f'a{i}')}, {sym('w0')}, {sym('s')}, {sym('p')}, {sym('st')}) : ({ty['a']}, {ty['w']}, {ty['s']}, {ty['p']}, {ty['st']}) -> ()",
               f"  aie.use_lock({sym('wp')}, Release, {one})"]),
            f"  aie.use_lock({sym('wc')}, {ACQ}, {one})",
            f"  func.call @fa_v({sym('w1')}, {sym('p')}, {sym('oacc')}, {sym('st')}) : ({ty['w']}, {ty['p']}, {ty['oa']}, {ty['st']}) -> ()",
            f"  aie.use_lock({sym('wp')}, Release, {one})", "}",
            f"aie.use_lock({sym('op')}, {ACQ}, {one})",
            f"func.call @fa_fin({sym('o')}, {sym('oacc')}, {sym('st')}, {sym('s')}, {sym('p')}) : ({ty['o']}, {ty['oa']}, {ty['st']}, {ty['s']}, {ty['p']}) -> ()",
            f"aie.use_lock({sym('oc')}, Release, {one})", f"aie.use_lock({sym('ap')}, Release, {one})"]]
    d.core(t, B + ["}"], STACK)


def column(d, c, split=False, TW=WT):
    """Memory tile and 4 cores of column c (structure of two_prog3.column_p with e3 sizes)."""
    sh, m = f"s{c}", f"m{c}"
    d.tile(sh, c, hw.ROW_SHIM); d.tile(m, c, hw.ROW_MEM)
    T = [f"t{c}{r}" for r in range(NC)]
    for r, t in enumerate(T): d.tile(t, c, hw.ROW_CORE0 + r)
    KV = 2 * NKB * TW; d.buf(f"kv_{c}", m, KV); d.lock(f"kvf_{c}", m, 1); d.lock(f"kvu_{c}", m, 0); d.lock(f"kvz_{c}", m, 0)
    for r in range(NC):
        for i in (0, 1): d.buf(f"mw{r}{i}_{c}", m, QT); d.buf(f"mo{r}{i}_{c}", m, QT)
        d.lock(f"mwp{r}_{c}", m, 2); d.lock(f"mwc{r}_{c}", m, 0); d.lock(f"mop{r}_{c}", m, 2); d.lock(f"moc{r}_{c}", m, 0)
    for t in T: add_core(d, t, split, TW)
    ch = [("S2MM", 0, [BDn((f"kvf_{c}", 1), f"kv_{c}", KV, KV, (f"kvu_{c}", 1), 2 * NKB)]),
          ("MM2S", 0, [BDn((f"kvu_{c}", 1) if j == 0 else (f"kvz_{c}", 1) if j == ROUNDS - 1 else None, f"kv_{c}", KV, KV, (f"kvz_{c}", 1) if j == 0 else (f"kvf_{c}", 1) if j == ROUNDS - 1 else None, 2 * NKB) for j in range(ROUNDS)]),
          ("S2MM", 1, [BD((f"mwp{r}_{c}", 1), f"mw{r}{i}_{c}", QT, 0, QT, None, (f"mwc{r}_{c}", 1)) for i in (0, 1) for r in range(NC)])]
    for r in range(NC):
        ch.append(("MM2S", 1 + r, [BD((f"mwc{r}_{c}", 1), f"mw{r}{i}_{c}", QT, 0, QT, None, (f"mwp{r}_{c}", 1)) for i in (0, 1)]))
        ch.append(("S2MM", 2 + r, [BD((f"mop{r}_{c}", 1), f"mo{r}{i}_{c}", QT, 0, QT, None, (f"moc{r}_{c}", 1)) for i in (0, 1)]))
    ch.append(("MM2S", 5, [BD((f"moc{r}_{c}", 1), f"mo{r}{i}_{c}", QT, 0, QT, None, (f"mop{r}_{c}", 1)) for i in (0, 1) for r in range(NC)]))
    d.dma("memtile_dma", m, ch)
    d.flow(sh, 0, m, 0); d.flow(sh, 1, m, 1); d.flow(m, 5, sh, 0)
    for r, t in enumerate(T): d.flow(m, 0, t, 1); d.flow(m, 1 + r, t, 0); d.flow(t, 0, m, 2 + r)
    for n, dr, k in ((f"A{c}", "MM2S", 0), (f"W{c}", "MM2S", 1), (f"O{c}", "S2MM", 0)): d.shim(n, sh, dr, k)


def design(heads, split=False, TW=WT):
    """heads: heads per column (list, columns 0..len-1). Returns (Design, sizes {x, w, y}, offsets {col: (x, w, y)})."""
    d = D2(hw.NAME); add_fns(d, split=split)
    off, tot, nb = {}, [0, 0, 0], {}
    for c, h in enumerate(heads):
        column(d, c, split, TW); nb[c] = (h * 2 * NKB * TW, h * ROUNDS * NC * QT, h * ROUNDS * NC * QT); off[c] = tuple(tot); tot = [tot[i] + nb[c][i] for i in range(3)]
    sz = dict(x=tot[0], w=tot[1], y=tot[2]); xf, waits = [], []
    lin = lambda a, s, i, o, n, tok: (a, s, i, o, (1, 1, 1, n), (0, 0, 0, 1), tok)
    for c in range(len(heads)):
        ox, ow, oy = off[c]; bx, bw, by = nb[c]
        xf += [lin("y", f"O{c}", 0, oy, by, True), lin("w", f"W{c}", 1, ow, bw, False), lin("x", f"A{c}", 2, ox, bx, False)]; waits.append(f"O{c}")
    d.sequence(sz, xf, waits)
    return d, sz, off

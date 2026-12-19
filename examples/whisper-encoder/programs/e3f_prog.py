# SPDX-License-Identifier: Apache-2.0
"""E3f: the E3d fused attention (c4h5k247u8m4e) with the Q/K/V pack and O unpack moved from the host into the DMAs.
Inputs are read straight from the LNQ/QKV output buffer bd1 (row-major bf16 Q, K, V [1536][1280], row stride 2560 B, K = Q + MAT, V = Q + 2 MAT);
the output O is written row-major into the Rest input buffer bd2 (O slot). Cores, locks, kernel math and call order are E3d's.
Layout per stage (bytes; dims outermost first, innermost run contiguous):
  shim KV (per head, 1 task): [KV 2: MAT][j 24: 64 rows][row 64: 2560][128 B]          -> memtile kv buffer [K tiles 24][V tiles 24] (no headers)
  memtile S2MM0 K-BD:  [j*4+nbg 96: 2048][rr 16: 16][kb 8: 256][16 B]   (K tile = [nbg 4][kb 8][nbl 4][key 4][d 8], final)
  memtile S2MM0 V-BD:  [j 24: 8192][vb 8: 32][key*4+nbg 32: 256][32 B] at +196608 (V tile = [key 8][nbg 4][vb 8][32 B])
  memtile MM2S0 replay: [j 24: 8192][KV 2: 196608][8: 1024][1024 B] (K_j, V_j interleaved; 12 rounds), broadcast to the 4 cores of the column
  core w0 (K): linear at +64; the kernel transposes each [key 4][d 8] block to [d 8][key 4] (E3C_K bit 256)
  core w1 (V): [key 8: 8][nbg*32+vb*4+nbl 128: 64][8 B] at +64 -> E3d grouped V [nbg][vb][nbl][key 8][4 dv]
  shim Q (per column, 1 task): [head 5: 128][qb 48: 81920][row 32: 2560][128 B]; memtile S2MM1 Q-BDs [row 32: 16][c 8: 512][16 B] -> [c 8][row 32][8 dims]
  memtile MM2S5 O-BDs: [row 32: 8][u 16: 256][8 B] (core tile [u 16][row 32][4 dv] -> row-major 32 x 128 B); shim O: [head 5: 128][qb 48: 81920][row 32: 2560][128 B]
The valid-key count (1500 - 23 * 64 in the last block) comes from a block counter in the kernel instead of the 64-byte tile header.
Shim task queue depth is 4: the 5 KV tasks of a column are throttled to 2 outstanding with MM2S completion tokens (one dma_wait each)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [ROOT, HERE]   # ROOT = xdnakit root (design/, devices/)
from devices import npu1 as hw                       # noqa: E402
from design import toolchain                         # noqa: E402
from design.mlir import ACQ, BD, mem                 # noqa: E402
import e3d_prog as P                                 # noqa: E402

NC, QT, WT, NKB, ROUNDS = P.NC, P.QT, P.WT, P.NKB, P.ROUNDS
TD = 8192                                            # K or V tile data (64 keys x 64 dims bf16)
KVB = 2 * NKB * TD                                   # memtile buffer: one head, no headers
ROWB, HB = 2560, 128                                 # row stride of Q/K/V/O, bytes per head in a row
L, NQB = 1536, 48
# per-stage dims (size, stride) in bytes, outermost first
SHIM_KV = lambda mat: ([2, NKB, 64, HB], [mat, 64 * ROWB, ROWB, 1])
SHIM_QO = ([5, NQB, 32, HB], [HB, 32 * ROWB, ROWB, 1])
MT_K = [(NKB * 4, 2048), (16, 16), (8, 256), (16, 1)]
MT_V = [(NKB, TD), (8, 32), (32, 256), (32, 1)]
MT_REP = [(NKB, TD), (2, NKB * TD), (8, 1024), (1024, 1)]
CORE_K = None
CORE_V = [(8, 8), (128, 64), (8, 1)]
MT_Q = [(32, 16), (8, 512), (16, 1)]
MT_O = [(32, 8), (16, 256), (8, 1)]

class BDd(BD):
    """BD with dims whose acquire / release may be None."""
    def __init__(self, acq, buf, size, off, length, dims, rel, ntok=1, ty="i8"):
        if ty == "i32":                                # memtile-only buffer typed i32: everything in words (the i8 verifier caps strides at 131072 elements)
            dims = [(n // 4 if i == len(dims) - 1 else n, 1 if i == len(dims) - 1 else st // 4) for i, (n, st) in enumerate(dims or [])]
            size, off, length = size // 4, off // 4, length // 4
        self.acq, self.buf, self.size, self.off, self.len, self.rel, self.ty, self.ntok = acq, buf, size, off, length, rel, ty, ntok
        self.dims = [d for d in dims or [] if d[0] > 1]
        n = 1
        for s, _ in self.dims: n *= s
        assert not self.dims or n == length, (buf, self.dims, length)
        for i, (n, st) in enumerate(self.dims):
            assert (n // 4 if i == len(self.dims) - 1 and ty == "i8" else n) <= hw.DMA_MAX_WRAP and st % 4 == 0 or (i == len(self.dims) - 1 and st == 1), (buf, self.dims)


class D3(P.D2):
    def dma(self, kind, tile, chans):
        """as D2.dma, for chains with dims and optional locks (memory tile and core tiles)"""
        from design import toolchain as tc
        lim = hw.MEM_DMA_DIMS if kind == "memtile_dma" else hw.CORE_DMA_DIMS
        if kind == "memtile_dma":
            use = [sum(len(b) for _, c, b in chans if c % 2 == p) for p in (0, 1)]; self.bds[tile] = use
            assert max(use) <= hw.MEM_BDS_PER_PARITY, f"{tile}: BDs per channel parity {use}"
        Lx = [f"%{tile}_dma = aie.{kind}(%{tile}) {{"]
        for i, (d, c, bds) in enumerate(chans):
            nxt = f"^s{i + 1}" if i + 1 < len(chans) else "^end"
            if i: Lx.append(f"^s{i}:")
            self.chans[tile, d, c] = bds
            Lx.append(f"  %{tile}_{i} = aie.dma_start({d}, {c}, ^c{i}_0, {nxt})")
            for j, b in enumerate(bds):
                assert len(b.dims) <= lim, (tile, b.buf, b.dims)
                Lx.append(f"^c{i}_{j}:")
                if b.acq:
                    pa, va = tc.lock_value(b.acq[1]); Lx += ["  " + x for x in pa] + [f"  aie.use_lock(%{b.acq[0]}, {ACQ}, {va})"]
                Lx.append("  " + tc.dma_bd(b.buf, mem(b.size, b.ty), b.off, b.len, b.dims))
                if b.rel:
                    pr, vr = tc.lock_value(b.rel[1]); Lx += ["  " + x for x in pr] + [f"  aie.use_lock(%{b.rel[0]}, Release, {vr})"]
                Lx.append(f"  aie.next_bd ^c{i}_{(j + 1) % len(bds)}")
        self.L += ["    " + x for x in Lx + ["^end:", "  aie.end", "}"]]

    def sequence_ops(self, args, ops):
        """ops: ("x", arg, sym, bd, off, sizes, strides, token) transfers and ("w", sym) waits, emitted in order. Every token gets exactly one wait."""
        tok = {}
        for o in ops:
            if o[0] == "x":
                t = o[7] or self.shims[o[2]][1] == "S2MM"
                tok[o[2]] = tok.get(o[2], 0) + t
            else:
                tok[o[1]] = tok.get(o[1], 0) - 1
        assert all(v == 0 for v in tok.values()), f"tokens without a wait: {tok}"
        ids = {}
        for o in ops:
            if o[0] == "x":
                col = self.shims[o[2]][0]
                assert (col, o[3]) not in ids, f"shim BD {o[3]} reused in {col}"
                ids[col, o[3]] = o[2]
        self.seq = (args, ops)
        self.a("aie.runtime_sequence(" + ", ".join(f"%{n} : {mem(b)}" for n, b in args.items()) + ") {")
        for o in ops:
            if o[0] == "w":
                self.a(f"  aiex.npu.dma_wait {{symbol = @{o[1]}}}"); continue
            _, arg, sym, i, off, sz, st, t = o
            t = t or self.shims[sym][1] == "S2MM"
            assert sz[-1] % 4 == 0 and off % 4 == 0 and all(s % 4 == 0 for s in st[:-1]) and st[-1] == 1
            assert all(s <= hw.DMA_MAX_WRAP for s in sz[1:-1]) and sz[-1] // 4 <= hw.DMA_MAX_WRAP and sz[0] <= 64
            assert all(s // 4 <= 1 << 20 for s in st)
            self.a(f"  aiex.npu.dma_memcpy_nd(%{arg}[0, 0, 0, {off}][{', '.join(map(str, sz))}][{', '.join(map(str, st))}]) "
                   f"{{id = {i} : i64, metadata = @{sym}{', issue_token = true' if t else ''}}} : {mem(args[arg])}")
        self.a("}")


def add_core(d, t, split=True):
    for n, size in (("a0", QT), ("a1", QT), ("w0", WT), ("w1", WT), ("o", QT), ("oacc", P.OA_B), ("st", P.ST_B), ("p", P.P_B), ("s", P.S_B)):
        d.buf(f"{n}_{t}", t, size, addr=P.ADDR[n])
    for n, v in (("ap", 2), ("ac", 0), ("wp", 2), ("wc", 0), ("op", 1), ("oc", 0)): d.lock(f"{n}_{t}", t, v)
    d.dma("mem", t, [("S2MM", 0, [BDd((f"ap_{t}", 1), f"a{i}_{t}", QT, 0, QT, None, (f"ac_{t}", 1)) for i in (0, 1)]),
                     ("S2MM", 1, [BDd((f"wp_{t}", 1), "w0_" + t, WT, 64, TD, CORE_K, (f"wc_{t}", 1)),      # K tiles land in w0, V tiles in w1 (48 tiles per head: even)
                                  BDd((f"wp_{t}", 1), "w1_" + t, WT, 64, TD, CORE_V, (f"wc_{t}", 1))]),
                     ("MM2S", 0, [BDd((f"oc_{t}", 1), f"o_{t}", QT, 0, QT, None, (f"op_{t}", 1))])])
    # core program: identical to E3d (split = 'e' variant); the w0 / w1 order of fa_qk / fa_v matches the BD order above
    _core_prog(d, t, split)


def _core_prog(d, t, split):
    """the core body of e3d_prog.add_core (copied: add_core also emits the tile DMA, which E3f replaces)"""
    one = "%lk1" if toolchain.LOCK_VALUE_SSA else "1"
    B = ["%lk1 = arith.constant 1 : i32"] * toolchain.LOCK_VALUE_SSA + ["%c0 = arith.constant 0 : index", "%c1 = arith.constant 1 : index",
         f"%ck = arith.constant {NKB} : index", "%cmax = arith.constant 9223372036854775806 : index", "scf.for %n = %c0 to %cmax step %c1 {"]
    ty = P.TY; sym = lambda n: f"%{n}_{t}"
    for i in (0, 1):
        B += ["  " + x for x in [
            f"aie.use_lock({sym('ac')}, {ACQ}, {one})", f"func.call @fa_init({sym('oacc')}, {sym('st')}) : ({ty['oa']}, {ty['st']}) -> ()",
            "scf.for %j = %c0 to %ck step %c1 {",
            f"  aie.use_lock({sym('wc')}, {ACQ}, {one})",
            *([f"  func.call @fa_qk({sym(f'a{i}')}, {sym('w0')}, {sym('s')}) : ({ty['a']}, {ty['w']}, {ty['s']}) -> ()",
               f"  aie.use_lock({sym('wp')}, Release, {one})",
               f"  func.call @fa_sm({sym('s')}, {sym('p')}, {sym('st')}) : ({ty['s']}, {ty['p']}, {ty['st']}) -> ()"] if split else
              [f"  func.call @fa_k({sym(f'a{i}')}, {sym('w0')}, {sym('s')}, {sym('p')}, {sym('st')}) : ({ty['a']}, {ty['w']}, {ty['s']}, {ty['p']}, {ty['st']}) -> ()",
               f"  aie.use_lock({sym('wp')}, Release, {one})"]),
            f"  aie.use_lock({sym('wc')}, {ACQ}, {one})",
            f"  func.call @fa_v({sym('w1')}, {sym('p')}, {sym('oacc')}, {sym('st')}) : ({ty['w']}, {ty['p']}, {ty['oa']}, {ty['st']}) -> ()",
            f"  aie.use_lock({sym('wp')}, Release, {one})", "}",
            f"aie.use_lock({sym('op')}, {ACQ}, {one})",
            f"func.call @fa_fin({sym('o')}, {sym('oacc')}, {sym('st')}, {sym('s')}, {sym('p')}) : ({ty['o']}, {ty['oa']}, {ty['st']}, {ty['s']}, {ty['p']}) -> ()",
            f"aie.use_lock({sym('oc')}, Release, {one})", f"aie.use_lock({sym('ap')}, Release, {one})"]]
    d.core(t, B + ["}"], P.STACK)


def column(d, c, split=True):
    sh, m = f"s{c}", f"m{c}"
    d.tile(sh, c, hw.ROW_SHIM); d.tile(m, c, hw.ROW_MEM)
    T = [f"t{c}{r}" for r in range(NC)]
    for r, t in enumerate(T): d.tile(t, c, hw.ROW_CORE0 + r)
    d.buf(f"kv_{c}", m, KVB // 4, ty="i32"); d.lock(f"kvf_{c}", m, 1); d.lock(f"kvu_{c}", m, 0); d.lock(f"kvz_{c}", m, 0); d.lock(f"kvh_{c}", m, 0)   # kvh: K-BD -> V-BD handoff (a BD has both locks or none)
    for r in range(NC):
        for i in (0, 1): d.buf(f"mw{r}{i}_{c}", m, QT); d.buf(f"mo{r}{i}_{c}", m, QT)
        d.lock(f"mwp{r}_{c}", m, 2); d.lock(f"mwc{r}_{c}", m, 0); d.lock(f"mop{r}_{c}", m, 2); d.lock(f"moc{r}_{c}", m, 0)
    for t in T: add_core(d, t, split)
    half = NKB * 2 * TD // 2                          # each of the K-BD / V-BD writes 24 tiles
    ch = [("S2MM", 0, [BDd((f"kvf_{c}", 1), f"kv_{c}", KVB, 0, half, MT_K, (f"kvh_{c}", 1), NKB, "i32"),
                       BDd((f"kvh_{c}", 1), f"kv_{c}", KVB, NKB * TD, half, MT_V, (f"kvu_{c}", 1), NKB, "i32")]),
          ("MM2S", 0, [BDd((f"kvu_{c}", 1) if j == 0 else (f"kvz_{c}", 1) if j == ROUNDS - 1 else None, f"kv_{c}", KVB, 0, KVB, MT_REP,
                           (f"kvz_{c}", 1) if j == 0 else (f"kvf_{c}", 1) if j == ROUNDS - 1 else None, 2 * NKB, "i32") for j in range(ROUNDS)]),
          ("S2MM", 1, [BDd((f"mwp{r}_{c}", 1), f"mw{r}{i}_{c}", QT, 0, QT, MT_Q, (f"mwc{r}_{c}", 1)) for i in (0, 1) for r in range(NC)])]
    for r in range(NC):
        ch.append(("MM2S", 1 + r, [BDd((f"mwc{r}_{c}", 1), f"mw{r}{i}_{c}", QT, 0, QT, None, (f"mwp{r}_{c}", 1)) for i in (0, 1)]))
        ch.append(("S2MM", 2 + r, [BDd((f"mop{r}_{c}", 1), f"mo{r}{i}_{c}", QT, 0, QT, None, (f"moc{r}_{c}", 1)) for i in (0, 1)]))
    ch.append(("MM2S", 5, [BDd((f"moc{r}_{c}", 1), f"mo{r}{i}_{c}", QT, 0, QT, MT_O, (f"mop{r}_{c}", 1)) for i in (0, 1) for r in range(NC)]))
    d.dma("memtile_dma", m, ch)
    d.flow(sh, 0, m, 0); d.flow(sh, 1, m, 1); d.flow(m, 5, sh, 0)
    for r, t in enumerate(T): d.flow(m, 0, t, 1); d.flow(m, 1 + r, t, 0); d.flow(t, 0, m, 2 + r)
    for n, dr, k in ((f"KV{c}", "MM2S", 0), (f"Q{c}", "MM2S", 1), (f"O{c}", "S2MM", 0)): d.shim(n, sh, dr, k)


def design(heads, m, split=True, outstanding=2):
    """heads: heads per column; m: artifact manifest (l1 / l2 offsets, MAT). Kernel args: qkv = bd1 (dsz bytes), o = bd2."""
    assert list(heads) == [5, 5, 5, 5]
    d = D3(hw.NAME); P.add_fns(d, obj="e3f.o", split=split)
    for c, h in enumerate(heads): column(d, c, split)
    mat, q0, o0 = m["MAT"], m["l1"]["Q"], m["l2"]["O"]
    args = {"qkv": m["l1"]["dsz"], "w": 64, "o": m["l2"]["dsz"]}   # w unused: keeps the 3-BO kernel ABI of E3d (host passes bd1, bd1, bd2)
    kvs, kvst = SHIM_KV(mat)
    ops, hc = [], [0, 5, 10, 15]
    for c in range(4):
        ops += [("x", "o", f"O{c}", 0, o0 + hc[c] * HB, SHIM_QO[0], SHIM_QO[1], True),
                ("x", "qkv", f"Q{c}", 1, q0 + hc[c] * HB, SHIM_QO[0], SHIM_QO[1], False)]
    kv = lambda c, h: ("x", "qkv", f"KV{c}", 2 + h, q0 + mat + (hc[c] + h) * HB, kvs, kvst, True)
    for c in range(4): ops += [kv(c, h) for h in range(outstanding)]
    for h in range(outstanding, 5):
        for c in range(4): ops += [("w", f"KV{c}"), kv(c, h)]
    for c in range(4): ops += [("w", f"KV{c}")] * outstanding
    for c in range(4): ops += [("w", f"O{c}")]
    d.sequence_ops(args, ops)
    return d, args


if __name__ == "__main__":
    # print the end of the MLIR text of the E3f program (build.py e3f --dry writes all of it)
    import build
    d, args = design([5, 5, 5, 5], build.e3f_manifest())
    print(d.text()[-3000:])

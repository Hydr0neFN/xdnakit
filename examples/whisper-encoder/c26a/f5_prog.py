# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Phase F (c7): F5 = Whisper int8 fc2 on 20 GEMM cores (width-5 partition, phys cols 0-4, patched 5-col npu1).
Extends c20f (4 cols, 16 cores) to 5 cols. Col 0 has no shim DMA: its streams go through shims 1/2.
Shim plan (6/8 MM2S, 5/8 S2MM, circuit-switched only). Cols 1-4 keep the c25a F_rb channels:
  s1: MM2S0=A1 (m1 ch0), MM2S1=WG (multicast m0..m4 ch1), S2MM0=O1 (m1 ch5), S2MM1=O0 (m0 ch5)
  s2: MM2S0=A2 (m2 ch0), MM2S1=A0 (m0 ch0),               S2MM0=O2 (m2 ch5)
  s3: MM2S0=A3, S2MM0=O3;  s4: MM2S0=A4, S2MM0=O4
5 cols run output tiles j = j0 + c, j0 = 5 kr (4 j-rounds) x 6 token waves = 24 rounds/col (c20f: 30).
WG broadcasts [80 Hm steps][5 residual tiles]; A{c} carries [80 W tiles][p=0..4: W tile 80 if p==c else null tile]
(null tiles: 3 zeroed W tiles at x offset 0, flags 0 = no-op; at most 3 per push, at most 4 pushes per round)."""
import os, re, sys
PH1A = os.environ.get("PH1A_ROOT", "/w")
C20W = os.environ.get("C20W_ROOT", "/c")
for p in (PH1A + "/tfm", C20W + "/tfm", PH1A):
    if p not in sys.path:
        sys.path.insert(0, p)
import core2                                             # noqa: E402
import two_prog4 as TP4                                  # noqa: E402
import two_prog6 as T6                                   # noqa: E402
import t0f_two_prog as TP0                               # noqa: E402
from design.mlir import Design                           # noqa: E402
from devices import npu1 as hw                           # noqa: E402
from t0f_two_prog import W_BYTES, QROW                   # noqa: E402
from c20w_prog import ID_BASE, NULL_OFF, NU, QD          # noqa: E402

GCOLS = (0, 1, 2, 3, 4)
NSLOT = len(GCOLS)
NNULL = 3                                                # zeroed tiles available at NULL_OFF
A_SHIM = {0: ("s2", "MM2S", 1), 1: ("s1", "MM2S", 0), 2: ("s2", "MM2S", 0), 3: ("s3", "MM2S", 0), 4: ("s4", "MM2S", 0)}
WG_SHIM = ("s1", "MM2S", 1)
O_SHIM = {0: ("s1", "S2MM", 1), 1: ("s1", "S2MM", 0), 2: ("s2", "S2MM", 0), 3: ("s3", "S2MM", 0), 4: ("s4", "S2MM", 0)}
SYM_MAP = {"WG": WG_SHIM, **{f"A{c}": A_SHIM[c] for c in GCOLS}, **{f"O{c}": O_SHIM[c] for c in GCOLS}}


class D5F(Design):
    """5-column fc2 design: declares s1..s4 only (no col-0 shim), remaps every shim flow / allocation per SYM_MAP."""

    def __init__(self):
        super().__init__(hw.NAME)
        self._shims = ("s1", "s2", "s3", "s4")
        for s in self._shims:
            super().tile(s, int(s[1:]), hw.ROW_SHIM)

    def tile(self, n, c, r):
        if n == "s0" or n in self._shims:
            return
        super().tile(n, c, r)

    def flow(self, a, i, b, j):
        if a.startswith("s") and a[1:].isdigit() and b.startswith("m") and b[1:].isdigit():
            c = int(b[1:])
            sh, _, ch = A_SHIM[c] if i == 0 else WG_SHIM
            super().flow(sh, ch, b, j)
            return
        if a.startswith("m") and a[1:].isdigit() and b.startswith("s") and b[1:].isdigit():
            c = int(a[1:])
            sh, _, ch = O_SHIM[c]
            super().flow(a, i, sh, ch)
            return
        super().flow(a, i, b, j)

    def shim(self, n, t, d, k):
        if n.startswith("W") and n[1:].isdigit():
            if n == "W0":
                sh, dr, ch = WG_SHIM
                super().shim("WG", sh, dr, ch)
            return
        if n in SYM_MAP:
            sh, dr, ch = SYM_MAP[n]
            super().shim(n, sh, dr, ch)
            return
        raise ValueError(f"unexpected shim symbol {n}")


def base5():
    d = D5F()
    core2.add_fns(d, "conv_", "g.o")
    for c in GCOLS:
        TP4.column_p4(d, c, "conv_", False, True)
    return d


class Seq5:
    def __init__(self, args):
        self.args, self.items, self.rot, self.pending = args, [], {}, {}

    def push(self, arg, sym, off, sz, st, tok):
        _, dr, ch = SYM_MAP[sym]
        k = self.rot.get(sym, 0)
        self.rot[sym] = k + 1
        self.items.append(("x", (arg, sym, ID_BASE[(dr, ch)] + (k % QD), off, sz, st, tok)))
        if tok:
            self.pending[sym] = self.pending.get(sym, 0) + 1

    def wait_all(self, syms):
        for sym in syms:
            while self.pending.get(sym, 0) > 0:
                self.items.append(("w", sym))
                self.pending[sym] -= 1
                if not self.pending[sym]:
                    del self.pending[sym]


def _nulls(n):
    """split n null tiles into pushes of <= NNULL"""
    out = []
    while n > 0:
        out.append(min(n, NNULL)); n -= out[-1]
    return out


def a_plan(c, ks):
    """(offset_kind, ntiles) list for col c: [ks data][slots p=0..4: res if p==c else null]; merges adjacent same-kind runs."""
    seq = [("d", ks)] + [("r", 1) if p == c else ("n", 1) for p in range(NSLOT)]
    runs = []
    for k, n in seq:
        kk = "d" if k == "r" and runs and runs[-1][0] == "d" else k      # res tile follows the data tiles in memory
        if runs and runs[-1][0] == kk and kk in ("d", "n"):
            runs[-1] = (kk, runs[-1][1] + n)
        else:
            runs.append((kk, n))
    out = []
    for k, n in runs:
        if k == "n":
            out += [("n", m) for m in _nulls(n)]
        else:
            out.append((k, n))
    assert len(out) <= QD, (c, out)
    assert sum(n for _, n in out) == ks + NSLOT
    return out


def push_a(s, c, w_off, ks):
    sym = f"A{c}"
    plan = a_plan(c, ks)
    for i, (k, n) in enumerate(plan):
        off = NULL_OFF if k == "n" else (w_off if k == "d" else w_off + ks * W_BYTES)
        s.push("x", sym, off, (1, 1, 1, n * W_BYTES), (0, 0, 0, 1), i == len(plan) - 1)


def push_fc2_round(s, lay, j0, qb0):
    ks = T6.KS["fc2"]  # 80
    for c in GCOLS:
        s.push("y", f"O{c}", lay.X2 + qb0 * 64 * QROW + (j0 + c) * 128, (1, 4, 64, 128), (0, 64 * QROW, QROW, 1), True)
    for c in GCOLS:
        push_a(s, c, lay.xf2(j0 + c), ks)
    s.push("w", "WG", lay.Hm + qb0 * ks * 8192, (40, 4, 4, 2048), (8192, ks * 8192, 2048, 1), False)
    s.push("w", "WG", lay.Hm + qb0 * ks * 8192 + 40 * 8192, (40, 4, 4, 2048), (8192, ks * 8192, 2048, 1), False)
    s.push("w", "WG", lay.X1 + qb0 * 64 * QROW + j0 * 128, (NSLOT, 4, 64, 128), (128, 64 * QROW, QROW, 1), True)


ALL_SYMS = tuple([f"O{c}" for c in GCOLS] + [f"A{c}" for c in GCOLS] + ["WG"])


def design_fc2():
    lay = TP0.Lay2(20)
    assert 20 % NSLOT == 0
    d = base5()
    args = dict(x=lay.xsz, w=lay.dsz, y=lay.dsz)
    s = Seq5(args)
    for kr in range(20 // NSLOT):
        for u in range(NU):
            push_fc2_round(s, lay, NSLOT * kr, 4 * u)
            s.wait_all(ALL_SYMS)
    assert not s.pending
    T6.emit(d, args, s.items)
    return d, args, lay


_DMA_RE = re.compile(r"aiex\.npu\.dma_memcpy_nd\(%[a-zA-Z0-9_]+\[0, 0, 0, (\d+)\]\[(\d+), (\d+), (\d+), (\d+)\].*?metadata = @([A-Za-z0-9_]+)")
_SHIM_RE = re.compile(r"aie\.shim_dma_allocation\s+@(\S+)\s*\(\s*%(\w+)\s*,\s*(\w+)\s*,\s*(\d+)\s*\)")
_TILE_RE = re.compile(r"aie\.tile\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def verify_mlir(txt):
    """static checks: tiles, shim allocations, WG multicast, per-round tile/step/byte balance"""
    tiles = {(int(c), int(r)) for c, r in _TILE_RE.findall(txt)}
    want = {(c, r) for c in GCOLS for r in range(1, 6)} | {(c, 0) for c in (1, 2, 3, 4)}
    assert tiles == want, (sorted(tiles ^ want))
    got = {s: (t, d, int(k)) for s, t, d, k in _SHIM_RE.findall(txt)}
    assert got == SYM_MAP, (got, SYM_MAP)
    for c in GCOLS:
        assert f"aie.flow(%s1, DMA : 1, %m{c}, DMA : 1)" in txt, f"WG multicast m{c}"
    st = {"rounds": 0, "wg_steps": 0}
    rnd = {s: 0 for s in ALL_SYMS}
    for line in txt.splitlines():
        if "aiex.npu.dma_memcpy_nd" in line:
            m = _DMA_RE.search(line); assert m, line
            s0, s1, s2, s3 = (int(m.group(i)) for i in range(2, 6)); sym = m.group(6)
            if sym == "WG":
                assert s1 * s2 * s3 == 32768, line; rnd[sym] += s0
            elif sym[0] == "A":
                n = s0 * s1 * s2 * s3; assert n % W_BYTES == 0, line; rnd[sym] += n // W_BYTES
            else:
                assert s0 * s1 * s2 * s3 == 4 * 64 * 128, line; rnd[sym] += 1
        elif "aiex.npu.dma_wait" in line and "@WG" in line:
            assert rnd["WG"] == T6.KS["fc2"] + NSLOT, rnd
            for c in GCOLS:
                assert rnd[f"A{c}"] == rnd["WG"] and rnd[f"O{c}"] == 1, (c, rnd)
            st["rounds"] += 1; st["wg_steps"] += rnd["WG"]; rnd = {s: 0 for s in ALL_SYMS}
    assert st["rounds"] == (20 // NSLOT) * NU, st
    assert not any(rnd.values()), rnd
    return st

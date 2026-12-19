# SPDX-License-Identifier: Apache-2.0
"""c20f: 4-column, start-col-1 F context (c20f_f.xclbin) for Whisper int8 encoder fc2 (16 GEMM cores).
Since c23a build.py builds this design through c2a_prog.design_fc2_rb() (A re-block in the memory tile); the chain no longer loads the xclbin.
Fallback of c20w that stays width-4 / start-col-1 (phys cols 1-4) to satisfy amdxdna's solver rule.
Shim plan (5/8 MM2S, 4/8 S2MM, circuit-switched only, no packet flows, standard npu1 model):
  s0: MM2S0=A0 (m0 ch0), MM2S1=WG (east multicast m0..m3 ch1), S2MM0=O0 (m0 ch5)
  s1: MM2S0=A1 (m1 ch0), S2MM0=O1 (m1 ch5)
  s2: MM2S0=A2 (m2 ch0), S2MM0=O2 (m2 ch5)
  s3: MM2S0=A3 (m3 ch0), S2MM0=O3 (m3 ch5)
4 cols run 4 output tiles j = j0 + c in parallel across 5 j-rounds x 6 token waves (qb0 = 4u) = 30 rounds/col.
WG broadcasts [80 Hm steps][4 residual tiles]; A{c} carries [80 W tiles][p=0..3: tile 80 if p==c else null tile]."""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [ROOT, HERE]   # ROOT = xdnakit root (design/, devices/)
import core2                                             # noqa: E402
import two_prog4 as TP4                                  # noqa: E402
import two_prog6 as T6                                   # noqa: E402
import t0f_two_prog as TP0                               # noqa: E402
from design.mlir import Design                           # noqa: E402
from devices import npu1 as hw                           # noqa: E402
from t0f_two_prog import W_BYTES, QROW                   # noqa: E402

QD = 4                                                   # shim task queue depth
NULL_OFF = 0                                             # 3 zeroed W_BYTES tiles at unused bx2[0 : 3*W_BYTES]
NU = 6                                                   # token waves
ID_BASE = {("MM2S", 0): 0, ("MM2S", 1): 4, ("S2MM", 0): 8, ("S2MM", 1): 12}   # first shim task id per (direction, channel)

GCOLS = (0, 1, 2, 3)
A_SHIM = {c: (f"s{c}", "MM2S", 0) for c in GCOLS}
WG_SHIM = ("s0", "MM2S", 1)
O_SHIM = {c: (f"s{c}", "S2MM", 0) for c in GCOLS}
SYM_MAP = {
    "WG": WG_SHIM,
    **{f"A{c}": A_SHIM[c] for c in GCOLS},
    **{f"O{c}": O_SHIM[c] for c in GCOLS},
}


class D4F(Design):
    """4-column fc2 design: standard npu1 tiles s0..s3, remaps s{c} ch1 -> s0 ch1 (WG multicast to m0..m3)."""

    def flow(self, a, i, b, j):
        if a.startswith("s") and a[1:].isdigit() and b.startswith("m") and b[1:].isdigit():
            c = int(b[1:])
            if c in GCOLS and i == 1:
                sh, _, ch = WG_SHIM
                super().flow(sh, ch, b, j)
                return
        super().flow(a, i, b, j)

    def shim(self, n, t, d, k):
        if n.startswith("W") and n[1:].isdigit() and int(n[1:]) in GCOLS:
            if n == "W0":
                sh, dr, ch = WG_SHIM
                super().shim("WG", sh, dr, ch)
            return
        if n in SYM_MAP:
            sh, dr, ch = SYM_MAP[n]
            super().shim(n, sh, dr, ch)
            return
        raise ValueError(f"unexpected shim symbol {n}")


def base4():
    d = D4F(hw.NAME)
    core2.add_fns(d, "conv_", "g.o")
    for c in GCOLS:
        TP4.column_p4(d, c, "conv_", False, True)
    return d


class Seq4:
    """Sequence builder with disjoint task IDs [0..15] per shim tile and explicit per-symbol wait."""

    def __init__(self, args):
        self.args = args
        self.items = []
        self.rot = {}
        self.pending = {}

    def push(self, arg, sym, off, sz, st, tok):
        _, dr, ch = SYM_MAP[sym]
        k = self.rot.get(sym, 0)
        self.rot[sym] = k + 1
        tid = ID_BASE[(dr, ch)] + (k % QD)
        self.items.append(("x", (arg, sym, tid, off, sz, st, tok)))
        if tok:
            self.pending[sym] = self.pending.get(sym, 0) + 1

    def wait(self, sym):
        n = self.pending.get(sym, 0)
        assert n > 0, f"wait on {sym} with no pending token"
        self.items.append(("w", sym))
        if n == 1:
            del self.pending[sym]
        else:
            self.pending[sym] = n - 1

    def wait_all(self, syms=None):
        keys = list(syms) if syms is not None else list(self.pending.keys())
        for sym in keys:
            while self.pending.get(sym, 0) > 0:
                self.wait(sym)


def push_ac_with_res(s, c, w_off, ks):
    """Push [ks data tiles][p=0..3: tile ks if p==c else null] for col c in 0..3; <= 4 pushes total."""
    p = c
    sym = f"A{c}"
    lin = lambda n: (1, 1, 1, n * W_BYTES)
    st = (0, 0, 0, 1)
    if p == 0:
        s.push("x", sym, w_off, lin(ks + 1), st, False)
        s.push("x", sym, NULL_OFF, lin(3), st, True)
    elif p == 3:
        s.push("x", sym, w_off, lin(ks), st, False)
        s.push("x", sym, NULL_OFF, lin(3), st, False)
        s.push("x", sym, w_off + ks * W_BYTES, lin(1), st, True)
    else:
        s.push("x", sym, w_off, lin(ks), st, False)
        s.push("x", sym, NULL_OFF, lin(p), st, False)
        s.push("x", sym, w_off + ks * W_BYTES, lin(1), st, False)
        s.push("x", sym, NULL_OFF, lin(3 - p), st, True)


def push_fc2_round(s, lay, j0, qb0, ks_a=None):
    ks = T6.KS["fc2"]  # 80
    ka = ks if ks_a is None else ks_a
    for c in GCOLS:
        j = j0 + c
        s.push("y", f"O{c}", lay.X2 + qb0 * 64 * QROW + j * 128, (1, 4, 64, 128), (0, 64 * QROW, QROW, 1), True)
    for c in GCOLS:
        j = j0 + c
        push_ac_with_res(s, c, lay.xf2(j), ka)
    # WG: 80 Hm steps (two 40-step halves as two_prog6) + 4 residual tiles (4D)
    s.push("w", "WG", lay.Hm + qb0 * ks * 8192, (40, 4, 4, 2048), (8192, ks * 8192, 2048, 1), False)
    s.push("w", "WG", lay.Hm + qb0 * ks * 8192 + 40 * 8192, (40, 4, 4, 2048), (8192, ks * 8192, 2048, 1), False)
    s.push("w", "WG", lay.X1 + qb0 * 64 * QROW + j0 * 128, (4, 4, 64, 128), (128, 64 * QROW, QROW, 1), True)


def wait_gemm_round(s):
    s.wait_all(("O0", "O1", "O2", "O3", "A0", "A1", "A2", "A3", "WG"))


def design_fc2():
    lay = TP0.Lay2(20)
    d = base4()
    args = dict(x=lay.xsz, w=lay.dsz, y=lay.dsz)
    s = Seq4(args)
    for kr in range(5):
        j0 = 4 * kr
        for u in range(NU):
            push_fc2_round(s, lay, j0, 4 * u)
            wait_gemm_round(s)
    assert not s.pending
    T6.emit(d, args, s.items)
    return d, args, lay


_DMA_RE = re.compile(
    r"aiex\.npu\.dma_memcpy_nd\(%[a-zA-Z0-9_]+\[0, 0, 0, (\d+)\]\[(\d+), (\d+), (\d+), (\d+)\].*?metadata = @([A-Za-z0-9_]+)(?:,\s*issue_token\s*=\s*true)?\s*\}"
)
_WAIT_RE = re.compile(r"^\s*aiex\.npu\.dma_wait\s+\{symbol = @([A-Za-z0-9_]+)\}\s*$")
_TILE_RE = re.compile(r"aie\.tile\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")
_SHIM_RE = re.compile(r"aie\.shim_dma_allocation\s+@(\S+)\s*\(\s*%(\w+)\s*,\s*(\w+)\s*,\s*(\d+)\s*\)")
_ALL_SYMS = tuple([f"O{c}" for c in GCOLS] + [f"A{c}" for c in GCOLS] + ["WG"])
_EXPECT_SHIM = {
    "WG": ("s0", "MM2S", 1),
    **{f"A{c}": (f"s{c}", "MM2S", 0) for c in GCOLS},
    **{f"O{c}": (f"s{c}", "S2MM", 0) for c in GCOLS},
}
_EXPECT_TILES = {(c, r) for c in GCOLS for r in range(6)}
_O_ROUND_BYTES = 4 * 64 * 128


def _req(cond, msg):
    if not cond:
        raise ValueError(msg)


def verify_mlir(txt, expect_fc2=True):
    """Static safety checks (works under python -O): strictly width 4 (cols 0..3 only), no row ops,
    exact shim allocations & WG multicast s0->m0..m3, strict DMA line parsing, token/wait tracking,
    and per-round/global tile, step, and byte count matching across WG, A0..A3, and O0..O3."""
    bad = ("@W0", "@W1", "@W2", "@W3", "row_k1", "row_k2", "row_flags")
    for tok in bad:
        _req(tok not in txt, f"forbidden token in MLIR: {tok}")

    tiles = [(int(c), int(r)) for c, r in _TILE_RE.findall(txt)]
    _req(txt.count("aie.tile(") == len(tiles), "unparsed aie.tile(...) occurrence in MLIR")
    for col, row in tiles:
        _req((col, row) in _EXPECT_TILES, f"unexpected tile ({col}, {row}); must be within cols 0..3, rows 0..5")
    missing_tiles = sorted(_EXPECT_TILES - set(tiles))
    _req(not missing_tiles, f"missing expected tile(s): {missing_tiles[:4]}")

    for c in GCOLS:
        _req(f"aie.flow(%s0, DMA : 1, %m{c}, DMA : 1)" in txt, f"missing WG multicast to m{c}")

    shims = _SHIM_RE.findall(txt)
    _req(txt.count("aie.shim_dma_allocation") == len(shims), "unparsed aie.shim_dma_allocation in MLIR")
    got_shim = {}
    for sym, tile, dr, ch in shims:
        _req(sym not in got_shim, f"duplicate shim_dma_allocation @{sym}")
        got_shim[sym] = (tile, dr, int(ch))
    _req(got_shim == _EXPECT_SHIM, f"shim allocations mismatch: got {got_shim}, expected {_EXPECT_SHIM}")

    wg_steps = 0
    a_tiles = {c: 0 for c in GCOLS}
    o_cnt = {c: 0 for c in GCOLS}
    o_bytes = {c: 0 for c in GCOLS}
    rnd_wg = 0
    rnd_a = {c: 0 for c in GCOLS}
    rnd_o = {c: 0 for c in GCOLS}
    rnd_o_bytes = {c: 0 for c in GCOLS}
    rnd_waits = {sym: 0 for sym in _ALL_SYMS}
    pending_tok = {sym: 0 for sym in _ALL_SYMS}
    rnd_idx = 0
    for line in txt.splitlines():
        if "aiex.npu.dma_memcpy_nd" in line:
            m = _DMA_RE.search(line)
            _req(m is not None, f"unparsed dma_memcpy_nd line: {line.strip()}")
            _, s0, s1, s2, s3 = (int(m.group(i)) for i in range(1, 6))
            sym = m.group(6)
            has_tok = "issue_token = true" in line or bool(re.search(r"issue_token\s*=\s*true", line))
            nbytes = s0 * s1 * s2 * s3
            _req(s0 > 0 and s1 > 0 and s2 > 0 and s3 > 0, f"non-positive DMA size in {line.strip()}")
            if sym == "WG":
                _req(s1 * s2 * s3 == 32768, f"unexpected WG step bytes {s1 * s2 * s3}: {line.strip()}")
                wg_steps += s0
                rnd_wg += s0
            elif sym in ("A0", "A1", "A2", "A3"):
                c = int(sym[1:])
                _req(nbytes % W_BYTES == 0, f"{sym} transfer {nbytes} not multiple of W_BYTES={W_BYTES}")
                nt = nbytes // W_BYTES
                a_tiles[c] += nt
                rnd_a[c] += nt
            elif sym in ("O0", "O1", "O2", "O3"):
                c = int(sym[1:])
                if expect_fc2:
                    _req(nbytes == _O_ROUND_BYTES, f"{sym} push bytes {nbytes} != {_O_ROUND_BYTES}")
                o_cnt[c] += 1
                o_bytes[c] += nbytes
                rnd_o[c] += 1
                rnd_o_bytes[c] += nbytes
            else:
                raise ValueError(f"unexpected DMA symbol @{sym}")
            if has_tok:
                pending_tok[sym] += 1
            continue
        if "aiex.npu.dma_wait" in line:
            mw = _WAIT_RE.search(line)
            _req(mw is not None, f"unparsed dma_wait line: {line.strip()}")
            sym = mw.group(1)
            _req(sym in pending_tok, f"unexpected dma_wait symbol @{sym}")
            _req(pending_tok[sym] > 0, f"spurious dma_wait @{sym} with no pending token (round {rnd_idx})")
            pending_tok[sym] -= 1
            rnd_waits[sym] += 1
            if sym == "WG":
                _req(rnd_wg > 0, f"empty round {rnd_idx}: dma_wait @WG with rnd_wg=0")
                for c in GCOLS:
                    _req(
                        rnd_a[c] == rnd_wg,
                        f"round {rnd_idx} DMA mismatch: A{c}={rnd_a[c]} tiles vs WG={rnd_wg} steps",
                    )
                    _req(
                        rnd_o[c] == rnd_o[0],
                        f"round {rnd_idx} O count mismatch: O{c}={rnd_o[c]} vs O0={rnd_o[0]}",
                    )
                    _req(
                        rnd_o_bytes[c] == rnd_o_bytes[0],
                        f"round {rnd_idx} O byte mismatch: O{c}={rnd_o_bytes[c]} vs O0={rnd_o_bytes[0]}",
                    )
                    if expect_fc2:
                        _req(rnd_o[c] == 1, f"round {rnd_idx} expected O{c}=1 push, got {rnd_o[c]}")
                        _req(
                            rnd_o_bytes[c] == _O_ROUND_BYTES,
                            f"round {rnd_idx} expected O{c}={_O_ROUND_BYTES} B, got {rnd_o_bytes[c]}",
                        )
                _req(rnd_o[0] > 0, f"round {rnd_idx} has 0 O pushes")
                if expect_fc2:
                    _req(rnd_wg == 84, f"round {rnd_idx} expected WG=84 steps, got {rnd_wg}")
                for s_all in _ALL_SYMS:
                    _req(rnd_waits[s_all] >= 1, f"round {rnd_idx} missing dma_wait @{s_all}")
                    _req(pending_tok[s_all] == 0, f"round {rnd_idx} unwaited pending token on @{s_all}")
                rnd_idx += 1
                rnd_wg = 0
                rnd_a = {c: 0 for c in GCOLS}
                rnd_o = {c: 0 for c in GCOLS}
                rnd_o_bytes = {c: 0 for c in GCOLS}
                rnd_waits = {s_all: 0 for s_all in _ALL_SYMS}

    _req(
        rnd_wg == 0
        and all(v == 0 for v in rnd_a.values())
        and all(v == 0 for v in rnd_o.values())
        and all(v == 0 for v in rnd_o_bytes.values())
        and all(v == 0 for v in rnd_waits.values())
        and all(v == 0 for v in pending_tok.values()),
        "trailing unwaited DMA transfers or pending tokens after final WG wait",
    )
    for c in GCOLS:
        _req(a_tiles[c] == wg_steps, f"total DMA mismatch: A{c}={a_tiles[c]} tiles vs WG={wg_steps} steps")
        _req(o_cnt[c] == o_cnt[0], f"total O count mismatch: O{c}={o_cnt[c]} vs O0={o_cnt[0]}")
        _req(o_bytes[c] == o_bytes[0], f"total O byte mismatch: O{c}={o_bytes[c]} vs O0={o_bytes[0]}")
    _req(wg_steps > 0 and o_cnt[0] > 0, "empty fc2 sequence")
    _req(wg_steps % o_cnt[0] == 0, f"WG steps {wg_steps} not divisible by O count {o_cnt[0]}")
    if expect_fc2:
        _req(rnd_idx == 30, f"expected 30 rounds, got {rnd_idx}")
        _req(wg_steps == 2520, f"expected WG=2520 steps, got {wg_steps}")
        _req(o_cnt[0] == 30, f"expected O0=30 pushes, got {o_cnt[0]}")
        _req(o_bytes[0] == 30 * _O_ROUND_BYTES, f"unexpected O0 bytes {o_bytes[0]}")
    return dict(wg_steps=wg_steps, a_tiles=[a_tiles[c] for c in GCOLS], o_cnt=[o_cnt[c] for c in GCOLS], rounds=rnd_idx)


def selftest_verify_mlir():
    """Positive check on design_fc2 + negative checks (broken A count, broken WG count, missing O3)."""
    txt = design_fc2()[0].text()
    stats = verify_mlir(txt, expect_fc2=True)
    print(f"SELFTEST POS fc2: PASS {stats}")

    lay = TP0.Lay2(20)
    args = dict(x=lay.xsz, w=lay.dsz, y=lay.dsz)

    # Negative 1: A{c} tile count off by 1 (ks_a=79 -> 83 tiles vs WG 84 steps)
    d1 = base4()
    s1 = Seq4(args)
    push_fc2_round(s1, lay, 0, 0, ks_a=79)
    wait_gemm_round(s1)
    T6.emit(d1, args, s1.items)
    try:
        verify_mlir(d1.text(), expect_fc2=False)
    except ValueError as e:
        print(f"SELFTEST NEG broken_a_count: FAIL as expected ({e})")
    else:
        raise RuntimeError("SELFTEST FAILED: accepted broken A tile count")

    # Negative 2: missing O3 push
    d2 = base4()
    s2 = Seq4(args)
    for c in (0, 1, 2):
        s2.push("y", f"O{c}", lay.X2 + c * 128, (1, 4, 64, 128), (0, 64 * QROW, QROW, 1), True)
    for c in GCOLS:
        push_ac_with_res(s2, c, lay.xf2(c), 80)
    s2.push("w", "WG", lay.Hm, (40, 4, 4, 2048), (8192, 80 * 8192, 2048, 1), False)
    s2.push("w", "WG", lay.Hm + 40 * 8192, (40, 4, 4, 2048), (8192, 80 * 8192, 2048, 1), False)
    s2.push("w", "WG", lay.X1, (4, 4, 64, 128), (128, 64 * QROW, QROW, 1), True)
    s2.wait_all(("O0", "O1", "O2", "A0", "A1", "A2", "A3", "WG"))
    T6.emit(d2, args, s2.items)
    try:
        verify_mlir(d2.text(), expect_fc2=False)
    except ValueError as e:
        print(f"SELFTEST NEG missing_o3: FAIL as expected ({e})")
    else:
        raise RuntimeError("SELFTEST FAILED: accepted O count mismatch")

    # Negative 3: WG step count off by 1 (39 instead of 40 in second half)
    d3 = base4()
    s3 = Seq4(args)
    for c in GCOLS:
        s3.push("y", f"O{c}", lay.X2 + c * 128, (1, 4, 64, 128), (0, 64 * QROW, QROW, 1), True)
    for c in GCOLS:
        push_ac_with_res(s3, c, lay.xf2(c), 80)
    s3.push("w", "WG", lay.Hm, (40, 4, 4, 2048), (8192, 80 * 8192, 2048, 1), False)
    s3.push("w", "WG", lay.Hm + 40 * 8192, (39, 4, 4, 2048), (8192, 80 * 8192, 2048, 1), False)
    s3.push("w", "WG", lay.X1, (4, 4, 64, 128), (128, 64 * QROW, QROW, 1), True)
    wait_gemm_round(s3)
    T6.emit(d3, args, s3.items)
    try:
        verify_mlir(d3.text(), expect_fc2=False)
    except ValueError as e:
        print(f"SELFTEST NEG broken_wg_count: FAIL as expected ({e})")
    else:
        raise RuntimeError("SELFTEST FAILED: accepted broken WG step count")

    print("SELFTEST OK")


if __name__ == "__main__" and "--selftest" in sys.argv:
    selftest_verify_mlir()

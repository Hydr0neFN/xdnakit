# SPDX-License-Identifier: Apache-2.0
"""E2c design: e2_prog.design4 (4 independent reuse-GEMM columns) with options opt = dict(rb, hs, ...).
rb "mem": the memory tile MM2S A BD does the [K/8][M][8] re-block (dims [(K/8, 8), (M, K), (8, 1)] over the 8192 B tile), the core S2MM A BD is linear.
hs N: the W slab of each core is loaded and replayed in N segments of S/N tiles, one lock pair per (core, segment): the reload of segment h of group j+1
starts once the last replay of group j has consumed segment h, not the whole slab. Host W stream order per group with hs: [segment][core][tile in segment]."""
import sys, os
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import core2, e2_prog, two_prog3 as TP
from design.tile import A_BYTES, OUT_BYTES, W_BYTES, K, M
from devices import npu1 as hw
NC = hw.CORE_ROWS
OPT = dict(rb="core", hs=0)
MBLK = [(K // 8, 8), (M, K), (8, 1)]
_BD, _COL = core2.BD, TP.column_reuse
def _bd(*a):
    acq, buf = a[0], a[1]
    if OPT["rb"] == "mem":
        if isinstance(buf, str) and buf[:1] == "a" and buf[1:2].isdigit() and a[5] is not None: a = a[:5] + (None,) + a[6:]   # core A BD: linear
        elif isinstance(acq[0], str) and acq[0].startswith("mac_"): a = a[:5] + (MBLK,) + a[6:]                                # memtile MM2S A BD: re-block
    return _BD(*a)
core2.BD = _bd; TP.BD = _bd
def column_hs(d, c, p, S, R, OPT_=1):
    NS = OPT["hs"]; assert S % NS == 0; SG = (S // NS) * W_BYTES; SB = S * W_BYTES
    sh, m = f"s{c}", f"m{c}"
    d.tile(sh, c, hw.ROW_SHIM); d.tile(m, c, hw.ROW_MEM)
    T = [f"t{c}{r}" for r in range(NC)]
    for r, t in enumerate(T): d.tile(t, c, hw.ROW_CORE0 + r)
    for i in (0, 1): d.buf(f"ma{i}_{c}", m, A_BYTES)
    d.lock(f"map_{c}", m, 2); d.lock(f"mac_{c}", m, 0)
    for r in range(NC):
        d.buf(f"mw{r}_{c}", m, SB)
        for i in (0, 1): d.buf(f"mo{r}{i}_{c}", m, OUT_BYTES)
        for h in range(NS): d.lock(f"mwp{r}{h}_{c}", m, R); d.lock(f"mwc{r}{h}_{c}", m, 0)
        d.lock(f"mop{r}_{c}", m, 2); d.lock(f"moc{r}_{c}", m, 0)
    for t in T: core2.add_core(d, t, p=p)
    ch = [("S2MM", 0, [TP.BD((f"map_{c}", 1), f"ma{i}_{c}", A_BYTES, 0, A_BYTES, None, (f"mac_{c}", 1)) for i in (0, 1)]),
          ("MM2S", 0, [TP.BD((f"mac_{c}", 1), f"ma{i}_{c}", A_BYTES, 0, A_BYTES, None, (f"map_{c}", 1)) for i in (0, 1)]),
          ("S2MM", 1, [TP.BD((f"mwp{r}{h}_{c}", R), f"mw{r}_{c}", SB, h * SG, SG, None, (f"mwc{r}{h}_{c}", R)) for h in range(NS) for r in range(NC)])]
    for r in range(NC):
        ch.append(("MM2S", 1 + r, [TP.BD((f"mwc{r}{h}_{c}", 1), f"mw{r}_{c}", SB, h * SG, SG, None, (f"mwp{r}{h}_{c}", 1)) for h in range(NS)]))
        ch.append(("S2MM", 2 + r, [TP.BD((f"mop{r}_{c}", 1), f"mo{r}{i}_{c}", OUT_BYTES, 0, OUT_BYTES, None, (f"moc{r}_{c}", 1)) for i in (0, 1)]))
    ch.append(("MM2S", 5, [TP.BD((f"moc{r}_{c}", 1), f"mo{r}{i}_{c}", OUT_BYTES, 0, OUT_BYTES, None, (f"mop{r}_{c}", 1)) for i in (0, 1) for r in range(NC)]))
    d.dma("memtile_dma", m, ch)
    d.flow(sh, 0, m, 0); d.flow(sh, 1, m, 1); d.flow(m, 5, sh, 0)
    for r, t in enumerate(T):
        d.flow(m, 0, t, 0); d.flow(m, 1 + r, t, 1); d.flow(t, 0, m, 2 + r)
    for n, dr, k in ((f"A{c}", "MM2S", 0), (f"W{c}", "MM2S", 1), (f"O{c}", "S2MM", 0)): d.shim(n, sh, dr, k)
_L1 = dict(core2.L1_MAP)
# L1 maps (address, bytes). "b": w0 / w1 in disjoint 8 KB-bank pairs {0,1} / {2,3}, o0 in bank 1, o1 in bank 3, a0 / a1 in banks 4 / 5, s in banks 6-7 (stack at 0);
# in 16 KB banks: w0 + o0 in bank 0, w1 + o1 in bank 1, a0 + a1 bank 2, s bank 3.
L1MAPS = {"b": {"o0": (10976, OUT_BYTES), "o1": (25312, OUT_BYTES), "w0": (2048, W_BYTES), "w1": (16384, W_BYTES)}}
def design4(cfg, bc=False, opt=None):
    OPT.update(rb=(opt or {}).get("rb", "core"), hs=(opt or {}).get("hs", 0))
    core2.L1_MAP = dict(_L1, **L1MAPS[opt["l1"]]) if (opt or {}).get("l1") else dict(_L1)
    TP.column_reuse = column_hs if OPT["hs"] else _COL
    return e2_prog.design4(cfg, bc)

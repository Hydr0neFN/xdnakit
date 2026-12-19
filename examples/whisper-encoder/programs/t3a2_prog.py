# SPDX-License-Identifier: Apache-2.0
"""T3a2: QKV and O-proj passes on the T3a (E2c-structure) column generator; kernel = production gemm_t0f.cc (k1 + k2dq), bit-identical target vs the v3 passes.
Common: 4 columns x 4 cores, core r of a column owns output tile (64 channels) t = base + 4 j + r in group j; its W slab (scale step + 10 data steps ...) sits in the memory tile and is replayed R times,
A (production int8 rows 1408 B: [128 B scale chunk][1280 B]) streams through the memory tile (re-block in the memtile MM2S BD) and is multicast to the 4 cores of the column.
 qkv: 60 output tiles = columns of J = 4,4,4,3 groups (tiles 16 c + 4 j + r), R = 24 token blocks, slab S = 11, output = v3 layout: three bf16 matrices Q K V (row stride QROW 2560 B, tile at column 128 t' B),
      one shim BD (R, 4 cores, 64 px, 128 B) per (column, group).
 o:   20 output tiles + bf16 residual. Columns split TOKENS (column c = token blocks 6c..6c+5, R = 6), every column runs all J = 5 groups (tile 4 j + r). The residual tile of (token block, tile) differs per core,
      so the A stream per token block is [11 int8 steps][4 residual tiles (tile 4j+0..3)] and core r owns W slab [scale, 10 data, res, null] (13 tiles): its W chain per pass = tiles 0..10, then for A residual
      position p = 0..3: the res tile if p == r else the null tile (flags 0: no-op step). Output: one (R, 4, 64, 128 B) shim BD per (column, group) into the X1 matrix.
Host streams: x = A matrix (qkv: XN rows, MAT8T; o: [X bf16 matrix MAT][Oq int8 rows MAT8T]), w = W slabs [column][group][core][tile], y = output matrices."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [ROOT, HERE]   # ROOT = xdnakit root (design/, devices/)
import core2, e2_prog, two_prog3 as TP, e2c_prog as P4
from design.tile import A_BYTES, OUT_BYTES, W_BYTES
from devices import npu1 as hw
import two_prog6 as T6
from two_prog6 import QROW, MAT, L
NC = hw.CORE_ROWS
Q8T = 1408
MAT8T = L * Q8T + 8192
CFG = {}
QKV_J = (4, 4, 4, 3)
O_J, O_R, O_S = 5, 6, 13

def column_t3a2(d, c, p, S, R, OPT_=1):
    o = CFG["mode"] == "o"; SB = S * W_BYTES
    sh, m = f"s{c}", f"m{c}"
    d.tile(sh, c, hw.ROW_SHIM); d.tile(m, c, hw.ROW_MEM)
    T = [f"t{c}{r}" for r in range(NC)]
    for r, t in enumerate(T): d.tile(t, c, hw.ROW_CORE0 + r)
    for i in (0, 1): d.buf(f"ma{i}_{c}", m, A_BYTES)
    d.lock(f"map_{c}", m, 2); d.lock(f"mac_{c}", m, 0)
    for r in range(NC):
        d.buf(f"mw{r}_{c}", m, SB)
        if o: d.buf(f"mo{r}_{c}", m, 2 * OUT_BYTES)
        else:
            for i in (0, 1): d.buf(f"mo{r}{i}_{c}", m, OUT_BYTES)
        d.lock(f"mwp{r}_{c}", m, R); d.lock(f"mwc{r}_{c}", m, 0)
        d.lock(f"mop{r}_{c}", m, 2); d.lock(f"moc{r}_{c}", m, 0)
        if o:
            for k in range(1, 5): d.lock(f"mx{r}{k}_{c}", m, 0)
    for t in T: core2.add_core(d, t, p=p)
    ch = [("S2MM", 0, [TP.BD((f"map_{c}", 1), f"ma{i}_{c}", A_BYTES, 0, A_BYTES, None, (f"mac_{c}", 1)) for i in (0, 1)]),
          ("MM2S", 0, [TP.BD((f"mac_{c}", 1), f"ma{i}_{c}", A_BYTES, 0, A_BYTES, None, (f"map_{c}", 1)) for i in (0, 1)]),
          ("S2MM", 1, [TP.BD((f"mwp{r}_{c}", R), f"mw{r}_{c}", SB, 0, SB, None, (f"mwc{r}_{c}", R)) for r in range(NC)])]
    for r in range(NC):
        if not o:
            ch.append(("MM2S", 1 + r, [TP.BD((f"mwc{r}_{c}", 1), f"mw{r}_{c}", SB, 0, SB, None, (f"mwp{r}_{c}", 1))]))
            ch.append(("S2MM", 2 + r, [TP.BD((f"mop{r}_{c}", 1), f"mo{r}{i}_{c}", OUT_BYTES, 0, OUT_BYTES, None, (f"moc{r}_{c}", 1)) for i in (0, 1)]))
        else:
            seq = [(0, 11)] + [((11 if q == r else 12), 1) for q in range(4)]            # (first tile, tiles) per BD
            lk = [f"mwc{r}_{c}"] + [f"mx{r}{k}_{c}" for k in range(1, 5)] + [f"mwp{r}_{c}"]
            ch.append(("MM2S", 1 + r, [TP.BD((lk[k], 1), f"mw{r}_{c}", SB, f0 * W_BYTES, n * W_BYTES, None, (lk[k + 1], 1)) for k, (f0, n) in enumerate(seq)]))
            ch.append(("S2MM", 2 + r, [TP.BD((f"mop{r}_{c}", 1), f"mo{r}_{c}", 2 * OUT_BYTES, i * OUT_BYTES, OUT_BYTES, None, (f"moc{r}_{c}", 1)) for i in (0, 1)]))
    if o: ch.append(("MM2S", 5, [TP.BD((f"moc{r}_{c}", 2), f"mo{r}_{c}", 2 * OUT_BYTES, 0, 2 * OUT_BYTES, None, (f"mop{r}_{c}", 2)) for r in range(NC)]))
    else: ch.append(("MM2S", 5, [TP.BD((f"moc{r}_{c}", 1), f"mo{r}{i}_{c}", OUT_BYTES, 0, OUT_BYTES, None, (f"mop{r}_{c}", 1)) for r in range(NC) for i in (0, 1)]))
    d.dma("memtile_dma", m, ch)
    d.flow(sh, 0, m, 0); d.flow(sh, 1, m, 1); d.flow(m, 5, sh, 0)
    for r, t in enumerate(T):
        d.flow(m, 0, t, 0); d.flow(m, 1 + r, t, 1); d.flow(t, 0, m, 2 + r)
    for n, dr, k in ((f"A{c}", "MM2S", 0), (f"W{c}", "MM2S", 1), (f"O{c}", "S2MM", 0)): d.shim(n, sh, dr, k)

def build_design(name):
    CFG["mode"] = name
    P4.OPT.update(rb="mem", hs=0); core2.L1_MAP = dict(P4._L1)
    TP.column_reuse = column_t3a2
    e2_prog.BDesign.sequence = lambda self, *a, **k: None
    if name == "qkv":
        S, R = 11, 24; cfg = {c: ("g", QKV_J[c], R, S, 2) for c in range(hw.COLS)}
    else:
        S, R = O_S, O_R; cfg = {c: ("g", O_J, R, S, 2) for c in range(hw.COLS)}
    d, _, _ = e2_prog.design4(cfg, False)
    return d, (seq_qkv(d, S, R) if name == "qkv" else seq_o(d, S, R))

def seq_qkv(d, S, R):
    wc = [QKV_J[c] * NC * S * W_BYTES for c in range(hw.COLS)]; wo = [sum(wc[:c]) for c in range(hw.COLS)]
    args = dict(x=MAT8T, w=sum(wc), y=3 * MAT); s = T6.Seq(args)
    for c in range(hw.COLS): s.push("w", f"W{c}", "W", wo[c], (1, 1, 1, wc[c]), (0, 0, 0, 1), False)
    for j in range(max(QKV_J)):
        for c in range(hw.COLS):
            if j >= QKV_J[c]: continue
            t = 16 * c + 4 * j
            s.push("x", f"A{c}", "A", 0, (R, S, 64, 128), (64 * Q8T, 128, Q8T, 1), False)
            s.push("y", f"O{c}", "O", (t // 20) * MAT + (t % 20) * 128, (R, NC, 64, 128), (64 * QROW, 128, QROW, 1), True)
    s.barrier(); T6.emit(d, args, s.items); return args

def seq_o(d, S, R):
    J = O_J; wsz = J * NC * S * W_BYTES
    args = dict(x=MAT + MAT8T, w=wsz, y=MAT); s = T6.Seq(args)
    for c in range(hw.COLS): s.push("w", f"W{c}", "W", 0, (1, 1, 1, wsz), (0, 0, 0, 1), False)
    na = [0] * hw.COLS
    def pa(c, off, sz, st):
        if na[c] >= 4: s.items.append(("w", f"A{c}"))                       # at most 4 A transfers in flight per column (task queue depth)
        s.push("x", f"A{c}", "A", off, sz, st, True); s.waits.remove(f"A{c}"); na[c] += 1
    for j in range(J):
        for c in range(hw.COLS): s.push("y", f"O{c}", "O", (R * c * 64) * QROW + 4 * j * 128, (R, NC, 64, 128), (64 * QROW, 128, QROW, 1), True)
        for qb in range(R):
            for c in range(hw.COLS):
                qg = R * c + qb
                pa(c, MAT + qg * 64 * Q8T, (1, 11, 64, 128), (0, 128, Q8T, 1))
                pa(c, qg * 64 * QROW + 4 * j * 128, (1, NC, 64, 128), (0, 128, QROW, 1))
    s.barrier()
    for c in range(hw.COLS): s.items += [("w", f"A{c}")] * min(na[c], 4)
    T6.emit(d, args, s.items); return args

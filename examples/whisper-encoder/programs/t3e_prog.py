# SPDX-License-Identifier: Apache-2.0
"""T3e: software-pipelined A-context pass rqo (quant-O, O-proj, LN2) for the whisper int8e3b chain. Same xclbin / kernels / tiles as the T3b rqo pass; only the
instruction stream (DMA order) changes: the row cores (column 0) run quant / LN2 for token chunk k while GEMM columns 1-3 run O-proj of other chunks.
 6 GEMM units of 256 tokens (unit k = rows 256k.., column 1 + k % 3, qb0 = 4k; a column runs units c-1 and c+2 one after the other).
 Q chunks (row tiles of 3 rows, multiples of 4 tiles) QB: chunk k covers rows < 3*QB[k+1] >= 256 (k + 1)  (all rows the GEMM unit k reads).
 L chunks LB: chunk k covers rows < 3*LB[k+1] <= 256 (k + 1)         (only rows whose O-proj output is final when L(k) is issued).
Row op tile outputs overshoot 8 KB (the tail of tile t is overwritten by tile t + 1): chunks are processed in token order, so a later chunk always overwrites the tail.
Token waits follow an estimated tick clock (1 tick = one j step of a GEMM unit): TQ / TL = estimated ticks of a full-size Q / L chunk."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [ROOT, HERE]   # ROOT = xdnakit root (design/, devices/)
import t0f_two_prog as TP
from t0f_two_prog import Q8T, KS8, NT8, W_BYTES, QROW

QB = [0, 88, 172, 256, 344, 428, 512]
LB = [0, 84, 168, 256, 340, 424, 512]
NU, KS, NJ, WT = 6, KS8["o"], NT8["o"], 1 + KS8["o"] + 1
assert all(3 * QB[k + 1] >= 256 * (k + 1) for k in range(NU)) and all(3 * LB[k + 1] <= 256 * (k + 1) for k in range(NU))
assert all((QB[k + 1] - QB[k]) % 4 == 0 and (LB[k + 1] - LB[k]) % 4 == 0 for k in range(NU)) and QB[-1] == LB[-1] == 512


def wait(s, sym):
    s.items.append(("w", sym)); s.waits.remove(sym)


def row_push(s, src, dst, xoff, t0, n):
    s.push("y", "O0", "O", dst + t0 * 3 * Q8T, (1, n, 4, 2048), (0, 3 * Q8T, 2048, 1), True)
    s.push("w", "W0", "W", src + t0 * 7680, (1, n, 4, 2048), (0, 7680, 2048, 1), False)
    s.push("x", "A0", "A", xoff, (n // 4, 1, 1, W_BYTES), (0, 0, 0, 1), False)


def gemm_step(s, lay, c, k, j):
    qb0 = 4 * k
    s.push("y", f"O{c}", "O", lay.X1 + j * 128 + qb0 * 64 * QROW, (1, 4, 64, 128), (0, 64 * QROW, QROW, 1), True)
    s.push("w", f"W{c}", "W", lay.Oq + qb0 * 64 * Q8T, (KS + 1, 4, 64, 128), (128, 64 * Q8T, Q8T, 1), False)
    s.push("w", f"W{c}", "W", lay.X + qb0 * 64 * QROW + j * 128, (1, 4, 64, 128), (0, 64 * QROW, QROW, 1), False)
    s.push("x", f"A{c}", "A", lay.xo(j), (1, 1, 1, WT * W_BYTES), (0, 0, 0, 1), False)


def pipe(s, lay, TQ, TL, maxrow=2):
    tasks = [("Q", k) for k in range(NU)] + [("L", k) for k in range(NU)]
    dur = lambda t: TQ * (QB[t[1] + 1] - QB[t[1]]) / 88 if t[0] == "Q" else TL * (LB[t[1] + 1] - LB[t[1]]) / 84
    ti, row_out, row_free = 0, [], 0.0
    q_done, unit_done = set(), set()
    cols = {c: dict(units=[c - 1, c + 2], ui=0, j=0, prev=None) for c in (1, 2, 3)}      # prev = (unit, j) pushed, tokens not yet waited
    tick = 0
    while True:
        while row_out and (row_out[0][1] <= tick):                                   # row tokens expected done
            t, _ = row_out.pop(0); wait(s, "O0")
            if t[0] == "Q": q_done.add(t[1])
        while ti < len(tasks) and len(row_out) < maxrow:
            t = tasks[ti]
            if t[0] == "L" and not all(u in unit_done for u in range(t[1] + 1)): break
            if t[0] == "Q": row_push(s, lay.O, lay.Oq, lay.xrq, QB[t[1]], QB[t[1] + 1] - QB[t[1]])
            else: row_push(s, lay.X1, lay.XN2, lay.xln, LB[t[1]], LB[t[1] + 1] - LB[t[1]])
            est = max(row_free, tick) + dur(t); row_free = est; row_out.append((t, est)); ti += 1
        busy = False
        for c, st in cols.items():
            nxt = None
            if st["ui"] < 2:
                u = st["units"][st["ui"]]
                if u in q_done: nxt = (u, st["j"])
            if nxt: gemm_step(s, lay, c, *nxt); busy = True
            if st["prev"]:
                wait(s, f"O{c}"); busy = True
                if st["prev"][1] == NJ - 1: unit_done.add(st["prev"][0])
                st["prev"] = None
            if nxt:
                st["prev"] = nxt; st["j"] += 1
                if st["j"] == NJ: st["ui"] += 1; st["j"] = 0
        if ti == len(tasks) and not row_out and all(c["ui"] == 2 and c["prev"] is None for c in cols.values()): break
        if not busy and row_out:                                                    # nothing else to do: wait the oldest row token now
            t, _ = row_out.pop(0); wait(s, "O0")
            if t[0] == "Q": q_done.add(t[1])
        tick += 1
        assert tick < 2000, "schedule stuck"
    s.barrier()


def design_rqo_pipe(TQ, TL):
    lay = TP.Lay2(20); d = TP.base(); args = dict(x=lay.xsz, w=lay.dsz, y=lay.dsz); s = TP.S8(args)
    pipe(s, lay, TQ, TL)
    TP.emit(d, args, s.items); return d, args, lay

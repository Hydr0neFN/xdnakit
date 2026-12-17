# SPDX-License-Identifier: Apache-2.0
"""The 5 flat 1x1 segment shapes of the PP-OCRv6 small recognizer as static 2-layer engine graphs  x -> t (GELU) -> y [+ x], bf16.
Shapes (segments of the rec model, numbered 1..13; the weights of every segment are packed per design by tools/build_ocr.py):
  s96  = 96 -> 192 -> 96  + res (seg 1-3)     a96  = 96 -> 192 -> 192 (seg 4)     b192 = 192 -> 384 -> 192 + res (seg 5-10)
  c384 = 192 -> 384 -> 384 (seg 11)           s384 = 384 -> 768 -> 384 + res (seg 12-13)
Flat canvas [H, 256] pixels; channels are stored in planes of pcx channels (x, y) / pct (t); channels beyond the real ones are 0.
NAME = ocr_o3d_<shape>_h<H>_x<pcx>_t<pct>   (pcx 128 or 256: plane channels of x and y; pct 128: plane channels of t)
CLI (toolchain container): python3 ocr/o3d.py write NAME...     writes ocr/groot/graphs/NAME.json"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); GRAPHS = f"{HERE}/groot/graphs"
W = 256
SH = {
    "s96": dict(cin=96, cmid=192, cout=96, res=True),
    "a96": dict(cin=96, cmid=192, cout=192, res=False),
    "b192": dict(cin=192, cmid=384, cout=192, res=True),
    "c384": dict(cin=192, cmid=384, cout=384, res=False),
    "s384": dict(cin=384, cmid=768, cout=384, res=True),
}
SEGSHAPE = ["s96"] * 3 + ["a96"] + ["b192"] * 6 + ["c384"] + ["s384"] * 2          # shape of segment 1..13
LADDER = [92, 130, 182, 256, 358]                                                    # bucket rows K: a design holds 256 * K / 6 columns x lines
_up = lambda x, m: -(-x // m) * m


def parse(name):
    m = re.fullmatch(r"ocr_o3d_(\w+?)_h(\d+)_x(\d+)_t(\d+)(?:_c(\d))?", name); assert m and m[1] in SH, name
    return m[1], int(m[2]), int(m[3]), int(m[4]), int(m[5] or 4)


def dname(sh, K):
    """design name of shape sh in the bucket of K rows"""
    H = 2 * K if sh == "s96" else (K + 1) // 2 if sh in ("c384", "s384") else K
    x = {"s96": 128, "a96": 128, "b192": 256, "c384": 256, "s384": 128}[sh]
    if sh == "a96" and K >= 200: x = 256
    if sh == "c384" and K == 24: x = 128
    return f"ocr_o3d_{sh}_h{H}_x{x}_t128"


def dims(sh, pcx, pct=128):
    """stored channel counts and plane widths: (cx, pcx_eff, ct, pct_eff, cy, pcy_eff)"""
    s = SH[sh]; px_ = min(pcx, _up(s["cin"], 128)); cx = _up(s["cin"], px_)
    py_ = px_ if s["res"] else min(pcx, _up(s["cout"], 128)); cy = cx if s["res"] else _up(s["cout"], py_)
    ct = _up(s["cmid"], 128); return cx, px_, ct, min(pct, ct), cy, py_


def plan(sh, H, pcx, pct, cols=4):
    """-> engine graph dict (the backbone planner) and the planner cost (s)."""
    sys.path[:0] = [ROOT]
    from design import backbone as B
    from design.rt import Tensor
    s = SH[sh]; cx, px_, ct, pt_, cy, py_ = dims(sh, pcx, pct)
    T = {"x": Tensor("x", H, W, cx, es=2, pc=px_), "t": Tensor("t", H, W, ct, es=2, pc=pt_), "y": Tensor("y", H, W, cy, es=2, pc=py_)}
    L = [dict(name="up", inp="x", out="t", res=None, k=1, s=1, pad=0, cin=s["cin"], cout=ct, relu=False, kind="conv", act="gelu"),
         dict(name="dn", inp="t", out="y", res="x" if s["res"] else None, k=1, s=1, pad=0, cin=ct, cout=cy, relu=False, kind="conv")]
    layers, pc, total = [], {n: t.pc for n, t in T.items()}, 0.0
    all_tiles = B.TILES
    for l in L:
        B.TILES = tuple(t for t in all_tiles if t[1] * T[l["out"]].cpb <= 4092)      # shim row < 4096 B
        cost, p = B._plan_layer(l, T[l["inp"]], T[l["out"]], T[l["res"]] if l["res"] else None, cols)
        assert p, (l["name"], "no plan fits the memory tile"); total += cost; prev = None
        for i, ((c0, c1), bands, cpp) in enumerate(p):
            last = i == len(p) - 1; out = l["out"] if last else f'{l["name"]}__p{i}'
            if not last: pc[out] = T[l["out"]].pc
            d = dict(name=l["name"] if len(p) == 1 else f'{l["name"]}_k{i}', k=1, s=1, pad=0, cin=c1 - c0, cout=T[l["out"]].c, **{"in": l["inp"], "out": out},
                     relu=False, dtype="bf16", res=(l["res"] if i == 0 else prev), grid=bands, src=l["name"], chunk=[c0, c1])
            if l.get("act") and last: d["act"] = l["act"]
            if cpp != cols: d["cpp"] = cpp
            if (c0, c1) != (0, T[l["inp"]].c): d["in_ch"] = [c0, c1]
            layers.append(d); prev = out
    B.TILES = all_tiles
    return dict(inputs={"x": [H, W, cx]}, dtypes={"x": "bf16"}, output="y", cols=cols, plane_ch=pc, layers=layers), total


def write(name):
    sh, H, pcx, pct, cols = parse(name); g, cost = plan(sh, H, pcx, pct, cols); g["est_s"] = cost
    os.makedirs(GRAPHS, exist_ok=True); json.dump(g, open(f"{GRAPHS}/{name}.json", "w"), indent=1); return g


def params(g, wt):
    """wt = {"up": (w [cmid, cin], b), "dn": (w [cout, cmid], b)} -> the engine parameters of every layer of graph g"""
    from design.tile import bf16_round
    P = {}
    for d in g["layers"]:
        w, b = wt[d["src"]]; c0, c1 = d["chunk"]
        Wm = np.zeros((d["cout"], c1 - c0, 1, 1), np.float32); cr = min(w.shape[1], c1) - c0
        if cr > 0: Wm[:w.shape[0], :cr, 0, 0] = w[:, c0:c0 + cr]
        B = np.zeros(d["cout"], np.float32)
        if c0 == 0: B[:b.shape[0]] = b
        P[d["name"]] = dict(w=bf16_round(Wm), bias=B)
    return P


def fast_bits():
    """round-to-nearest-even bf16 bits in numpy (the engine's slower reference gives the same bits)"""
    from design import tile as T
    def bits(x):
        u = np.ascontiguousarray(x, np.float32).view(np.uint32); return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    T.bf16_bits = bits


if __name__ == "__main__":
    {"write": lambda names: [write(n) for n in names]}[sys.argv[1]](sys.argv[2:])

# SPDX-License-Identifier: Apache-2.0
"""PP-OCRv6 small rec model (ONNX) -> what the NPU build needs. Needs numpy and onnx (pip install onnx); no torch.
  seg_weights(path): the 26 conv weights of the 13 flat 1x1 segments, as the lab importer fuses them (bias Add and BatchNorm folded)
  split_parts(path, dir): the host subgraphs stem, D1..D13, tail as onnx files (onnxruntime runs them on the CPU)
The node names ("Conv.8" ...) and tensor names are those of the pinned model file (tools/prepare_ocr.py checks its sha256)."""
import os

import numpy as np

UPDN = [(8, 9), (11, 12), (14, 15), (17, 18), (22, 23), (25, 26), (30, 31), (33, 34), (38, 39), (41, 42), (44, 45), (49, 50), (52, 53)]   # (up, dn) conv of segment 1..13
DWIN = ["relu.4", "add.10", "add.14", "add.18", "add.21", "add.27", "add.31", "add.37", "add.41", "add.47", "add.51", "add.54", "add.60"]   # input of host part D1..D13
SIN = ["multiply.0", "add.11", "add.15", "add.19", "multiply.1", "add.28", "multiply.2", "add.38", "multiply.3", "add.48", "add.52", "multiply.4", "add.61"]   # input of segment 1..13


def seg_weights(path):
    """-> [{"up": (w [O, C], b [O]), "dn": (w, b)}] for segment 1..13, float32"""
    import onnx
    from onnx import numpy_helper
    g = onnx.load(path).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    for n in g.node:                                              # constants and Identity aliases of weights
        if n.op_type == "Constant":
            init[n.output[0]] = numpy_helper.to_array(next(a for a in n.attribute if a.name == "value").t)
    alias = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Identity"}
    for k in list(alias):
        v = alias[k]
        while v in alias: v = alias[v]
        if v in init: init[k] = init[v]
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for i in n.input: cons.setdefault(i, []).append(n)
    by_name = {n.name: n for n in g.node}

    def fused(name):
        c = by_name[name]; assert c.op_type == "Conv", name
        w = init[c.input[1]].astype(np.float32); b = init[c.input[2]].astype(np.float32) if len(c.input) > 2 else None
        out, add = c.output[0], None
        nxt = cons.get(out, [])
        if len(nxt) == 1 and nxt[0].op_type == "Add":              # conv + bias Add
            a = nxt[0]; other = [i for i in a.input if i != out]
            bi = init.get(other[0]) if len(other) == 1 else None
            if bi is not None and bi.size == w.shape[0]:
                b = bi.reshape(-1).astype(np.float32); out = a.output[0]
        nxt = cons.get(out, [])
        if len(nxt) == 1 and nxt[0].op_type == "BatchNormalization":
            bn = nxt[0]; eps = next((x.f for x in bn.attribute if x.name == "epsilon"), 1e-5)
            s, B, mu, var = (init[x].astype(np.float32) for x in bn.input[1:5])
            sc = s / np.sqrt(var + eps); w = w * sc.reshape(-1, 1, 1, 1); b = ((b if b is not None else 0) - mu) * sc + B
        assert w.shape[2:] == (1, 1), (name, w.shape)
        return w[:, :, 0, 0], (b if b is not None else np.zeros(w.shape[0], np.float32))
    return [dict(up=fused(f"Conv.{u}"), dn=fused(f"Conv.{d}")) for u, d in UPDN]


def split_parts(path, out):
    import onnx
    import onnx.utils
    m = onnx.load(path); os.makedirs(out, exist_ok=True)
    nm = lambda s: f"p2o.pd_op.{s}.0"
    ex = onnx.utils.Extractor(m)
    parts = [("stem", ex.extract_model(["x"], [nm("relu.4")]))]
    parts += [(f"D{j + 1}", ex.extract_model([nm(DWIN[j])], [nm(SIN[j])])) for j in range(13)]
    parts += [("tail", ex.extract_model([nm("add.64")], ["fetch_name_0"]))]
    for n, mm in parts: onnx.save(mm, f"{out}/{n}.onnx")
    return [n for n, _ in parts]

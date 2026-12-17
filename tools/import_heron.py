#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""import_heron.py MODEL_DIR OUT_DIR: RT-DETR ResNet-50vd backbone (HF transformers, e.g. docling-layout-heron) -> engine
files. Needs torch + transformers (not the toolchain).

Writes OUT_DIR/folded.npz (BN folded into each conv: <conv>_w [co, ci, k, k], <conv>_b [co], fp32; conv names as in
design/backbone.py model()), OUT_DIR/bb640.json (engine graph) and OUT_DIR/bb640_weights.bin (the weight BO: every pass's
W tiles, bf16, in pass order). The model is public, but these files are derived from it: keep them out of commits.
"""
import json, os, sys
import numpy as np
import torch
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from design import backbone as B, graph as G   # noqa: E402


def fold(cl):
    """ConvLayer (convolution + normalization) -> (w, b) with BN folded, fp64 math, fp32 result."""
    c, bn = cl.convolution, cl.normalization
    s = bn.weight.double() * (bn.running_var.double() + getattr(bn, "eps", 1e-5)).rsqrt()   # FrozenBatchNorm2d: 1e-5
    w = c.weight.double() * s.view(-1, 1, 1, 1); b = bn.bias.double() - bn.running_mean.double() * s
    assert c.bias is None
    return w.detach().float().numpy(), b.detach().float().numpy()


def folded_convs(model):
    """{conv name: (w, b)} in design/backbone.py names; checks the structure against model()."""
    bb = model.model.backbone.model; out = {}
    for i, cl in enumerate(bb.embedder.embedder): out[f"stem{i}"] = fold(cl)
    for si, st in enumerate(bb.encoder.stages):
        for bi, blk in enumerate(st.layers):
            p = f"s{si}b{bi}"
            for j, cl in enumerate(blk.layer): out[f"{p}_c{j + 1}"] = fold(cl)
            sc = blk.shortcut
            if isinstance(sc, torch.nn.Sequential):
                assert isinstance(sc[0], torch.nn.AvgPool2d) and sc[0].kernel_size == 2 and sc[0].stride == 2
                out[p + "_sc"] = fold(sc[1])
            elif not isinstance(sc, torch.nn.Identity): out[p + "_sc"] = fold(sc)
    L, _ = B.model(640)
    for l in L:
        if l["kind"] in B.POOLS: continue
        w = out[l["name"]][0]; k = 3 if l["kind"] == "im2col" else (1 if l["kind"] == "avgconv" else l["k"])
        assert w.shape == (l["cout"], 3 if l["kind"] == "im2col" else l["cin"], k, k), (l["name"], w.shape)
    assert len(out) == sum(l["kind"] not in B.POOLS for l in L), "unexpected extra convs"
    return out


def main(mdir, odir):
    from transformers import AutoModelForObjectDetection
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    model = AutoModelForObjectDetection.from_pretrained(mdir).eval()
    conv = folded_convs(model); os.makedirs(odir, exist_ok=True)
    np.savez(f"{odir}/folded.npz", **{f"{n}_w": w for n, (w, b) in conv.items()}, **{f"{n}_b": b for n, (w, b) in conv.items()})
    g = G.load("bb640"); t, passes, sizes = G.plan(g)
    P = B.layer_params(g, conv)
    w = np.concatenate([G.pass_weights(s, P[s.layer]) for s in passes]).view(np.uint8)
    assert w.size == sizes["w"]
    w.tofile(f"{odir}/bb640_weights.bin")
    json.dump({k: v for k, v in g.items() if k != "small"}, open(f"{odir}/bb640.json", "w"))
    print(json.dumps(dict(convs=len(conv), params=int(sum(a.size + b.size for a, b in conv.values())), passes=len(passes),
                          weight_bo=int(w.size), arena=int(sizes["a"]), out=int(sizes["y"]))))


if __name__ == "__main__":
    main(*sys.argv[1:3])
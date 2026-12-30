#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A tiny PyTorch CNN -> weights and one input for tools/run_graph.py, and the comparison afterwards.

  export.py OUT                   write OUT/w.npz, OUT/x.npy and OUT/torch_y.npy (PyTorch's own output)
  export.py OUT --compare Y.npy   compare the NPU output with torch_y.npy

The weights are random: the example checks the arithmetic, not a task. docs/custom-graph.md explains each step."""
import os
import sys

import numpy as np
import torch
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval


def model():
    """The layers of graph.json: conv+BatchNorm+ReLU, conv+ReLU, 1x1 conv."""
    torch.manual_seed(0)
    a, bn = nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(16)
    b, c = nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.Conv2d(32, 10, 1)
    with torch.no_grad():                                        # give BatchNorm running statistics to fold
        bn(a(torch.randn(8, 1, 64, 64)))
    return nn.Sequential(a.eval(), bn.eval(), nn.ReLU(), b, nn.ReLU(), c).eval()


def export(out):
    net = model()
    x = torch.randn(1, 1, 64, 64)
    with torch.no_grad():
        y = net(x)
        a = fuse_conv_bn_eval(net[0], net[1])                    # the engine has no BatchNorm: fold it into the conv
    weights = {}
    for name, conv in (("a", a), ("b", net[3]), ("c", net[5])):  # the names of the layers in graph.json
        weights[name + ".w"] = conv.weight.detach().numpy()      # [cout, cin, k, k], as PyTorch stores it
        weights[name + ".bias"] = conv.bias.detach().numpy()     # [cout]
    os.makedirs(out, exist_ok=True)
    np.savez(f"{out}/w.npz", **weights)
    np.save(f"{out}/x.npy", x[0].permute(1, 2, 0).numpy())       # [h, w, c]: channels last
    np.save(f"{out}/torch_y.npy", y[0].permute(1, 2, 0).numpy())
    print(f"wrote {out}/w.npz, x.npy, torch_y.npy")


def compare(out, path):
    want, got = np.load(f"{out}/torch_y.npy"), np.load(path)
    if want.shape != got.shape:
        sys.exit(f"shape {got.shape}, expected {want.shape}")
    cos = float((got * want).sum() / (np.linalg.norm(got) * np.linalg.norm(want)))
    error = float(np.abs(got - want).max() / np.abs(want).max())
    head = [int(v.mean((0, 1)).argmax()) for v in (want, got)]   # the head (global average, argmax) runs on the CPU
    ok = cos >= 0.999 and head[0] == head[1]
    print(f"cosine {cos:.6f}, largest error {error:.4f} of the largest value, class {head[1]} (PyTorch: {head[0]})")
    print("COMPARE PASS" if ok else "COMPARE FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[2] == "--compare":
        sys.exit(compare(sys.argv[1], sys.argv[3]))
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    export(sys.argv[1])

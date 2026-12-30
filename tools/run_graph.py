#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""run_graph.py: build and run your own small CNN on the NPU (docs/custom-graph.md).

  run_graph.py build GRAPH.json                                       toolchain container, no NPU
  run_graph.py run GRAPH.json --weights W.npz --input X.npy --out Y.npy [--check]        NPU

GRAPH.json is the engine's layer list (design/graph.py) with one input, one data type ("int8" or "bf16") and ops
"conv" or "maxpool" (bf16). Channel counts are free (1..256): they are padded with zeros to the engine's block size.
W.npz: "<layer>.w" [cout, cin, k, k] and optional "<layer>.bias" [cout]; int8 layers also need "<layer>.scale"
(real output multiplier, scalar or [cout]) and, with "res", "<layer>.res_scale". X.npy is [h, w, c].
--check computes the CPU reference and compares (int8: every value equal; bf16: graph.py's tolerances).
Exit: 0 ok, 1 bad arguments or files, 2 check failed, 3 hang (stop all NPU work)."""
import argparse
import copy
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
import numpy as np                                                     # noqa: E402
from design import graph as G, reference as ref, tile as T             # noqa: E402
from design.rt import block_design                                     # noqa: E402
from runtime.xrt_runner import Hang, Runner                            # noqa: E402

BLOCK, MAX_C = 128, 256                  # channels per stored block; the largest tensor this runner takes
MAX_TILES = 126                          # output tiles of 16 x 16 pixels in one of the 4 columns
KSP = {(1, 1, 0), (1, 2, 0), (2, 2, 0), (3, 1, 0), (3, 1, 1), (3, 2, 0), (3, 2, 1)}          # (k, s, pad)
HANG_TEXT = ("HANG: {}\nStop all NPU work: do not retry, do not reset or reload the device. Reboot the machine "
             "(docs/safety.md).")


class Bad(Exception):
    """A problem with the user's graph or files; the message names it."""


def need(ok, msg):
    if not ok:
        raise Bad(msg)


def build_dir(name):
    return os.path.join(ROOT, os.environ.get("BUILD", "build"), name)


def design_name(path):
    return "user_" + re.sub(r"\W", "_", os.path.splitext(os.path.basename(path))[0])


def validate(g):
    """Check the user's graph; return ({tensor: (h, w, c)}, dtype)."""
    need(isinstance(g, dict) and {"inputs", "output", "layers"} <= set(g), 'the graph needs "inputs", "output", "layers"')
    need(len(g["inputs"]) == 1, "exactly one input is supported")
    need(g["layers"], "no layers")
    shape = {n: tuple(v) for n, v in g["inputs"].items()}
    for n, v in shape.items():
        need(len(v) == 3 and all(isinstance(x, int) and x > 0 for x in v), f"input {n}: shape must be [h, w, c]")
    dtypes = {L.get("dtype", "int8") for L in g["layers"]}
    need(len(dtypes) == 1 and dtypes <= {"int8", "bf16"}, f"all layers must have one dtype, int8 or bf16; got {dtypes}")
    dtype, names = dtypes.pop(), set()
    for L in g["layers"]:
        miss = {"name", "k", "s", "pad", "cin", "cout", "in", "out"} - set(L)
        need(not miss, f"layer {L.get('name', '?')}: missing {sorted(miss)}")
        n, op = L["name"], L.get("op", "conv")
        need(n not in names, f"layer name {n} used twice")
        names.add(n)
        need(op in ("conv", "maxpool"), f"layer {n}: op {op!r} is not supported (conv, maxpool)")
        need(L.get("rq", "mul16") == "mul16", f"layer {n}: only rq mul16 is supported")
        need(L["in"] in shape, f"layer {n}: input {L['in']!r} is not the graph input or an earlier output")
        need(L["out"] not in shape, f"layer {n}: output {L['out']!r} already exists")
        h, w, c = shape[L["in"]]
        need(L["cin"] == c, f"layer {n}: cin {L['cin']} but {L['in']} has {c} channels")
        need(1 <= c <= MAX_C and 1 <= L["cout"] <= MAX_C, f"layer {n}: channels must be 1..{MAX_C}")
        need((L["k"], L["s"], L["pad"]) in KSP, f"layer {n}: (k, s, pad) = {(L['k'], L['s'], L['pad'])} is not supported; "
             f"use one of {sorted(KSP)}")
        if op == "maxpool":
            need(dtype == "bf16" and (L["k"], L["s"], L["pad"]) == (2, 2, 0) and L["cin"] == L["cout"] and not L.get("res")
                 and not L.get("relu"), f"layer {n}: maxpool is bf16, k=2 s=2 pad=0, cin == cout, no res, no relu")
        oh, ow = (h + 2 * L["pad"] - L["k"]) // L["s"] + 1, (w + 2 * L["pad"] - L["k"]) // L["s"] + 1
        need(oh > 0 and ow > 0 and oh % 16 == 0 and ow % 16 == 0,
             f"layer {n}: output is {oh} x {ow}; height and width of every layer output must be multiples of 16")
        need(oh // 16 * (ow // 16) <= MAX_TILES,
             f"layer {n}: output {oh} x {ow} is too large for one run ((h/16) * (w/16) must be <= {MAX_TILES}, e.g. 176 x 176)")
        shape[L["out"]] = (oh, ow, L["cout"])
        if L.get("res"):
            need(dtype == "int8" or L["k"] < 3, f"layer {n}: a bf16 residual needs k 1 or 2")
            need(shape.get(L["res"]) == shape[L["out"]],
                 f"layer {n}: res {L['res']!r} must be an earlier tensor of shape {shape[L['out']]}")
    need(g["output"] == g["layers"][-1]["out"], '"output" must be the last layer\'s "out"')
    return shape, dtype


def padded(c):
    return (c + BLOCK - 1) // BLOCK * BLOCK


def engine_graph(user, name):
    """The user's graph with every channel count padded to a multiple of BLOCK."""
    validate(user)
    g = copy.deepcopy(user)
    g.update(name=name, var=[])
    g["inputs"] = {n: [h, w, padded(c)] for n, (h, w, c) in user["inputs"].items()}
    for L in g["layers"]:
        L["cin"], L["cout"] = padded(L["cin"]), padded(L["cout"])
    return g


def plan(g):
    """G.plan, plus one design build per pass: the DMA descriptor limits are only checked there."""
    layer = None
    try:
        t, passes, sizes = G.plan(g)
        for p in passes:
            layer = p.layer
            block_design([p], sizes, g["name"])
    except AssertionError as e:
        if layer is None:                                  # G.plan: the assertion message starts with the pass name
            a = e.args[0]
            layer = a[0] if isinstance(a, tuple) else a
        raise Bad(f"the engine cannot schedule layer {layer}: it exceeds a DMA or memory-tile limit. Use fewer channels "
                  "or a smaller k in that layer (docs/custom-graph.md, Limits)") from e
    return t, passes, sizes


def load_params(user, g, path):
    """W.npz -> the engine's per layer parameters, padded to the engine graph's channel counts."""
    z = np.load(path)
    used, params = set(), {}

    def take(key, shape, default=None):
        if key not in z.files:
            need(default is not None, f"{path}: missing {key!r}")
            return default
        used.add(key)
        a = z[key]
        need(a.shape == shape, f"{path}: {key} has shape {a.shape}, expected {shape}")
        return a

    def per_channel(key, co, cop):
        need(key in z.files, f"{path}: missing {key!r}")
        used.add(key)
        a = np.asarray(z[key], np.float64)
        need(a.shape in ((), (co,)), f"{path}: {key} must be a scalar or have shape ({co},)")
        need(np.all(np.isfinite(a)) and np.all(a >= 2.0 ** -24) and np.all(a <= 1), f"{path}: {key} must be in 2^-24 .. 1")
        full = np.full(cop, a.min())                  # padded channels: any value that does not raise a block's maximum
        full[:co] = a
        return full

    for U, L in zip(user["layers"], g["layers"]):
        n, k, co, ci, cop, cip = U["name"], U["k"], U["cout"], U["cin"], L["cout"], L["cin"]
        if U.get("op") == "maxpool":
            params[n] = {}
            continue
        w = take(n + ".w", (co, ci, k, k))
        bias = take(n + ".bias", (co,), np.zeros(co, np.int64))
        bf16 = L.get("dtype", "int8") == "bf16"
        if bf16:
            need(np.issubdtype(w.dtype, np.floating), f"{path}: {n}.w must be floating point for a bf16 layer")
        else:
            need(w.dtype == np.int8, f"{path}: {n}.w must be int8 for an int8 layer, not {w.dtype}")
            need(np.issubdtype(bias.dtype, np.integer), f"{path}: {n}.bias must be integers (in units of the int32 sum)")
            need(np.all(np.abs(bias.astype(np.int64)) < 2 ** 30), f"{path}: {n}.bias must be below 2^30 in size")
        wp = np.zeros((cop, cip, k, k), np.float32 if bf16 else np.int8)
        wp[:co, :ci] = w
        bp = np.zeros(cop, np.float32 if bf16 else np.int64)
        bp[:co] = bias
        if bf16:
            params[n] = dict(w=T.bf16_round(wp), bias=bp)
            continue
        scale = per_channel(n + ".scale", co, cop)
        res = per_channel(n + ".res_scale", co, cop) if U.get("res") else None
        # one shift per block of 8 channels serves both multipliers, so it follows the larger of the two
        _, shift = ref.make_mult(scale if res is None else np.maximum(scale, res), T.RQ_MUL16)
        f = 2.0 ** np.repeat(shift, 8)
        mult = np.minimum(np.round(scale * f), 2 ** 15 - 1).astype(np.int64)
        rm = np.zeros(cop, np.int64) if res is None else np.minimum(np.round(res * f), 2 ** 15 - 1).astype(np.int64)
        params[n] = dict(w=wp, bias=bp, mult=mult, shift=shift, res_mult=rm)
    extra = sorted(set(z.files) - used)
    need(not extra, f"{path}: arrays no layer uses: {extra}")
    return params


def load_input(user, g, path):
    name, (h, w, c) = next(iter(user["inputs"].items()))
    x = np.load(path)
    need(x.shape == (h, w, c), f"{path}: shape {x.shape}, but the graph input {name} is {(h, w, c)} (height, width, channels)")
    if g["layers"][0].get("dtype", "int8") == "bf16":
        need(np.issubdtype(x.dtype, np.floating), f"{path}: a bf16 graph takes floating point input")
        out = T.bf16_round(np.pad(x.astype(np.float32), ((0, 0), (0, 0), (0, padded(c) - c))))
    else:
        need(x.dtype == np.int8, f"{path}: an int8 graph takes int8 input, not {x.dtype}")
        out = np.pad(x, ((0, 0), (0, 0), (0, padded(c) - c)))
    return {name: out}


def reference(g, tensors, inputs, params):
    """CPU reference of every tensor, layer by layer."""
    val = dict(inputs)
    for L in g["layers"]:
        x, P = val[L["in"]], params[L["name"]]
        res = val[L["res"]] if L.get("res") else None
        if L.get("dtype", "int8") == "bf16":
            val[L["out"]] = G.bf16_layer_ref(L, x, P, res)
        else:
            y = tensors[L["out"]]
            acc = ref.conv_acc(x, P["w"], P["bias"], L["s"], L["pad"])[:y.h, :y.w]
            val[L["out"]] = ref.requant(acc, T.RQ_MUL16, P["mult"], P["shift"], res, P["res_mult"], bool(L.get("relu")))
    return val


def load_graph(path):
    with open(path) as f:
        user = json.load(f)
    name = design_name(path)
    return user, engine_graph(user, name), name


def build(path):
    _, g, name = load_graph(path)
    _, passes, sizes = plan(g)
    from design import build as B
    B.DESIGNS[name] = lambda: block_design(passes, sizes, name)
    d = build_dir(name)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(d + "/graph.json"):
        os.remove(d + "/graph.json")                                   # written only after a good build
    B.build(name)
    with open(d + "/graph.json", "w") as f:
        json.dump(g, f)
    print(f"built {os.path.relpath(d, ROOT)}")


def check_insts(path):
    p = subprocess.run([sys.executable, f"{ROOT}/tools/insts_tokens.py", path], capture_output=True, text=True)
    need(p.returncode == 0, f"instruction stream check failed, not sent to the NPU:\n{p.stdout}{p.stderr}")


def run(path, weights, input_path, out_path, check):
    user, g, name = load_graph(path)
    tensors, passes, sizes = plan(g)
    d = build_dir(name)
    try:
        with open(d + "/graph.json") as f:
            built = json.load(f)
    except OSError:
        raise Bad(f"no build in {os.path.relpath(d, ROOT)}: run `run_graph.py build` first")
    need(built == json.loads(json.dumps(g)), "the graph changed since it was built: run `run_graph.py build` again")
    params, inputs = load_params(user, g, weights), load_input(user, g, input_path)
    val = reference(g, tensors, inputs, params) if check else {**inputs, g["output"]: None}
    arena, w, _ = G.host_buffers(g, tensors, passes, sizes, val, params)
    check_insts(d + "/insts.bin")
    try:
        r = Runner(d + "/final.xclbin")
        ins = r.insts(d + "/insts.bin")
        ba, bw, by = r.bo(sizes["a"], 0), r.bo(sizes["w"], 1), r.bo(sizes["y"], 2)
        r.write(ba, arena)
        r.write(bw, w)
        r.write(by, np.full(sizes["y"], 85, np.int8))
        seconds = r.run(ins, ba, bw, by)
        arena_after, ybuf = r.read(ba, sizes["a"]), r.read(by, sizes["y"])
    except Hang as e:
        print(HANG_TEXT.format(e))
        return 3
    co = user["layers"][-1]["cout"]
    y = G.read_output(tensors, g, ybuf)[..., :co]
    np.save(out_path, y)
    print(f"ran {name}: {len(passes)} passes, {seconds * 1e3:.2f} ms, output {out_path} {y.shape} {y.dtype}")
    if not check:
        return 0
    wrong, detail = G.check(g, tensors, arena_after, ybuf, val, params)
    for key, m in detail.items():
        print(f"  {key}: {m}")
    if wrong:
        print(f"CHECK FAIL: {wrong} " + ("wrong values" if y.dtype == np.int8 else "failed comparisons"))
        return 2
    print("CHECK PASS: " + ("every value equals the CPU reference" if y.dtype == np.int8 else
                            f"bf16 within tolerance (cosine >= {G.COS_MIN}, per layer max error <= 2^-7 of the largest value)"))
    return 0


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="compile the graph (no NPU)").add_argument("graph")
    r = sub.add_parser("run", help="run it on the NPU")
    r.add_argument("graph")
    for flag in ("--weights", "--input", "--out"):
        r.add_argument(flag, required=True)
    r.add_argument("--check", action="store_true", help="compare with the CPU reference")
    args = a.parse_args(argv)
    try:
        if args.cmd == "build":
            build(args.graph)
            return 0
        return run(args.graph, args.weights, args.input, args.out, args.check)
    except (Bad, OSError, json.JSONDecodeError) as e:
        print(f"run_graph: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

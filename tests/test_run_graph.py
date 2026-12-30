# SPDX-License-Identifier: Apache-2.0
"""tools/run_graph.py without an NPU: channel padding keeps the values, the design plans, errors and hangs are reported."""
import importlib.util
import json
import pathlib

import numpy as np
import pytest

from design import reference as ref
from design.rt import block_design
from tests.sim import Sim

spec = importlib.util.spec_from_file_location("run_graph", pathlib.Path(__file__).resolve().parent.parent / "tools" / "run_graph.py")
rg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rg)


def layer(name, k, s, pad, cin, cout, src, dst, **kw):
    return dict(name=name, k=k, s=s, pad=pad, cin=cin, cout=cout, **{"in": src, "out": dst}, **kw)


def graph(dtype):
    return {"inputs": {"x": [64, 32, 3]}, "output": "y", "layers": [
        layer("a", 3, 2, 1, 3, 20, "x", "t", relu=True, dtype=dtype),
        layer("b", 3, 1, 1, 20, 20, "t", "u", relu=True, dtype=dtype),
        layer("c", 1, 1, 0, 20, 20, "u", "y", res="t", dtype=dtype)]}


def files(tmp_path, dtype, seed=0):
    rng = np.random.default_rng(seed)
    g = graph(dtype)
    z = {}
    for L in g["layers"]:
        shape = (L["cout"], L["cin"], L["k"], L["k"])
        if dtype == "int8":
            z[L["name"] + ".w"] = rng.integers(-128, 128, shape, np.int8)
            z[L["name"] + ".bias"] = rng.integers(-5000, 5000, L["cout"])
            z[L["name"] + ".scale"] = rng.uniform(1e-4, 1e-3, L["cout"])
        else:
            z[L["name"] + ".w"] = rng.standard_normal(shape).astype(np.float32) / 8
            z[L["name"] + ".bias"] = rng.standard_normal(L["cout"]).astype(np.float32) / 8
    if dtype == "int8":
        z["c.res_scale"] = np.float64(0.5)
    x = rng.integers(-128, 128, (64, 32, 3), np.int8) if dtype == "int8" else rng.standard_normal((64, 32, 3)).astype(np.float32)
    (tmp_path / "g.json").write_text(json.dumps(g))
    np.savez(tmp_path / "w.npz", **z)
    np.save(tmp_path / "x.npy", x)
    return g, z, x


@pytest.mark.parametrize("dtype", ["int8", "bf16"])
def test_padded_engine_graph_gives_the_users_values(tmp_path, dtype):
    user, z, x = files(tmp_path, dtype)
    _, g, name = rg.load_graph(str(tmp_path / "g.json"))
    tensors, passes, sizes = rg.plan(g)
    assert block_design(passes, sizes, name).text()
    params = rg.load_params(user, g, tmp_path / "w.npz")
    val = rg.reference(g, tensors, rg.load_input(user, g, tmp_path / "x.npy"), params)
    # the first layer, computed directly from the unpadded weights
    a = z["a.w"]
    if dtype == "int8":
        acc = ref.conv_acc(x, a, z["a.bias"], 2, 1)
        direct = np.clip(np.rint(acc * z["a.scale"]), 0, 127)
        assert np.abs(val["t"][..., :20].astype(int) - direct).max() <= 1        # 15 bit multiplier
    else:
        t = rg.T
        direct = t.bf16_round(np.maximum(ref.conv_f(t.bf16_round(x), t.bf16_round(a), z["a.bias"], 2, 1), 0))
        assert np.array_equal(val["t"][..., :20], direct)
    assert val["y"].shape == (32, 16, 128) and not val["y"][..., 20:].any()


@pytest.mark.parametrize("change, message", [
    (lambda g: g["layers"][0].update(cin=4), "cin 4 but x has 3 channels"),
    (lambda g: g["inputs"].update(x=[40, 32, 3]), "multiples of 16"),
    (lambda g: g["layers"][0].update(k=5, pad=2), "is not supported"),
    (lambda g: g["layers"][1].update(dtype="bf16"), "one dtype"),
    (lambda g: g["layers"][2].update(res="x"), "res 'x' must be"),
])
def test_bad_graph_is_named(tmp_path, capsys, change, message):
    g = graph("int8")
    change(g)
    (tmp_path / "g.json").write_text(json.dumps(g))
    assert rg.main(["build", str(tmp_path / "g.json")]) == 1
    assert message in capsys.readouterr().err


class FakeRunner:
    """Holds the buffers in host memory; run() leaves the output as it was (or hangs)."""
    hang = False

    def __init__(self, xclbin):
        pass

    def insts(self, path):
        return None

    def bo(self, size, arg):
        return np.zeros(size, np.uint8)

    def write(self, b, data):
        a = np.ascontiguousarray(data).reshape(-1).view(np.uint8)
        b[:a.size] = a

    def read(self, b, n):
        return b[:n].view(np.int8)

    def run(self, ins, *bos):
        if self.hang:
            raise rg.Hang("run state TIMEOUT after 4.00 s")
        return 0.001


def fake_npu(tmp_path, monkeypatch, hang):
    files(tmp_path, "int8")
    monkeypatch.setenv("BUILD", str(tmp_path / "build"))
    monkeypatch.setattr(rg, "Runner", type("R", (FakeRunner,), {"hang": hang}))
    monkeypatch.setattr(rg, "check_insts", lambda path: None)
    _, g, name = rg.load_graph(str(tmp_path / "g.json"))
    (tmp_path / "build" / name).mkdir(parents=True)
    (tmp_path / "build" / name / "graph.json").write_text(json.dumps(g))
    return ["run", str(tmp_path / "g.json"), "--weights", str(tmp_path / "w.npz"), "--input", str(tmp_path / "x.npy"),
            "--out", str(tmp_path / "y.npy")]


def test_hang_prints_the_stop_message(tmp_path, monkeypatch, capsys):
    assert rg.main(fake_npu(tmp_path, monkeypatch, True) + ["--check"]) == 3
    out = capsys.readouterr().out
    assert "do not retry, do not reset or reload the device" in out and "Reboot" in out
    assert not (tmp_path / "y.npy").exists()


def test_check_fails_on_a_wrong_output(tmp_path, monkeypatch, capsys):
    assert rg.main(fake_npu(tmp_path, monkeypatch, False) + ["--check"]) == 2
    assert "CHECK FAIL" in capsys.readouterr().out
    assert np.load(tmp_path / "y.npy").shape == (32, 16, 20)


def one_layer(c, cout, hw_in, k, s, pad, dtype, res):
    """One conv; with res, the same conv first makes the tensor that is added to it."""
    conv = {"k": k, "s": s, "pad": pad, "cin": c, "cout": cout, "in": "x", "dtype": dtype}
    layers = [dict(conv, name="a", out="y")]
    if res:
        layers = [dict(conv, name="a", out="r"), dict(conv, name="b", out="y", res="r")]
    return {"inputs": {"x": [hw_in, hw_in, c]}, "output": "y", "layers": layers}


@pytest.mark.parametrize("res", [False, True])
@pytest.mark.parametrize("dtype", ["int8", "bf16"])
def test_every_documented_shape_up_to_128_channels_schedules(dtype, res):
    for k, s, pad in sorted(rg.KSP):
        if res and dtype == "bf16" and k == 3:
            continue                                                  # documented limit, refused by validate()
        for out in (16, 176):                                         # one tile, the largest square grid
            user = one_layer(128, 128, (out - 1) * s + k - 2 * pad, k, s, pad, dtype, res)
            rg.plan(rg.engine_graph(user, "user_limits"))


def test_a_shape_the_engine_cannot_schedule_names_the_layer():
    with pytest.raises(rg.Bad, match="cannot schedule layer a: "):
        rg.plan(rg.engine_graph(one_layer(256, 256, 64, 3, 1, 1, "int8", False), "user_limits"))


@pytest.mark.parametrize("dtype", ["int8", "bf16"])
def test_simulated_run_matches_the_reference(tmp_path, dtype):
    user, _, _ = files(tmp_path, dtype)
    _, g, name = rg.load_graph(str(tmp_path / "g.json"))
    tensors, passes, sizes = rg.plan(g)
    params = rg.load_params(user, g, tmp_path / "w.npz")
    val = rg.reference(g, tensors, rg.load_input(user, g, tmp_path / "x.npy"), params)
    arena, w, _ = rg.G.host_buffers(g, tensors, passes, sizes, val, params)
    y = np.full(sizes["y"], 85, np.int8)
    Sim(block_design(passes, sizes, name), {"a": arena, "w": w, "y": y}, 0).run()
    bad, det = rg.G.check(g, tensors, arena, y, val, params)
    assert bad == 0, det

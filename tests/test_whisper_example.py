# SPDX-License-Identifier: Apache-2.0
"""examples/whisper-encoder without an NPU: layout checker, buffer sizes against the live artifact, weight packing (sizes, determinism),
and whisper_encoder.py against a fake pyxrt (launch order of the 6 passes per layer, FC2 inside context X, pad rows flushed around the attention run)."""
import hashlib
import json
import os
import subprocess
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples", "whisper-encoder")
sys.path[:0] = [ROOT, EX]
import make_artifact as MA   # noqa: E402

# sizes of the buffers of the production artifact (bytes), measured on the artifact the example comes from
L1 = dict(xsz=5901408, dsz=21872640, X=0, Q=6111232, XN=3940352)
L2 = dict(xsz=34765632, dsz=58654720, X=0, O=11821056, X2=15761408, xrq=10285056)
GOLD = ("a6b70fdb5708d493", "73dae8a90d7cd7f7")       # sha256 prefixes of the packed slabs of rand_layer(0) (regression guard of the packing code)


def test_manifest_sizes():
    m = MA.make_manifest()
    assert m["l1"] == L1 and m["l2"] == L2
    assert (m["MAT"], m["QROW"], m["W_BYTES"]) == (3940352, 2560, 8928)
    assert 32 * L1["xsz"] == 188845056 and 32 * (L2["xsz"] - L2["xrq"]) == 783378432     # x1.bin and x2.bin of the production artifact


def test_layout_checker():
    for args in ([], ["--negative"]):
        r = subprocess.run([sys.executable, os.path.join(EX, "chk_layout.py"), *args], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    r = subprocess.run([sys.executable, os.path.join(EX, "chk_layout.py")], capture_output=True, text=True)
    assert "LAYOUT PASS" in r.stdout


def rand_layer(seed=0):
    g = np.random.default_rng(seed)
    bf = lambda a: ((np.asarray(a, np.float32).view(np.uint32) >> 16) << 16).view(np.float32)       # bf16 values as float32
    shapes = {"attn.query": (1280, 1280), "attn.key": (1280, 1280), "attn.value": (1280, 1280), "attn.out": (1280, 1280),
              "mlp.0": (1280, 5120), "mlp.2": (5120, 1280)}
    W = {k: bf(g.standard_normal(s) * 0.05) for k, s in shapes.items()}
    for k, n in (("attn.query.b", 1280), ("attn.value.b", 1280), ("attn.out.b", 1280), ("mlp.0.b", 5120), ("mlp.2.b", 1280)):
        W[k] = bf(g.standard_normal(n) * 0.01)
    for k in ("attn_ln", "mlp_ln"):
        W[k + ".w"], W[k + ".b"] = bf(1 + g.standard_normal(1280) * 0.1), bf(g.standard_normal(1280) * 0.1)
    return W


def test_pack_layer():
    import pack_weights as PW
    l1, l2 = PW.TP.Lay1(), PW.TP.Lay2(PW.NH)
    x1, x2 = PW.pack_layer(rand_layer(), l1, l2)
    assert x1.dtype == np.uint8 and x1.size == L1["xsz"] and x2.size == L2["xsz"]
    y1, y2 = PW.pack_layer(rand_layer(), l1, l2)
    assert np.array_equal(x1, y1) and np.array_equal(x2, y2)                       # deterministic
    z1, _ = PW.pack_layer(rand_layer(1), l1, l2)
    assert not np.array_equal(x1, z1)
    assert x1[PW.W_BYTES:].any() and x2[l2.xrq:].any()
    got = hashlib.sha256(x1.tobytes()).hexdigest()[:16], hashlib.sha256(x2[l2.xrq:].tobytes()).hexdigest()[:16]
    assert got == GOLD, got


# ---- whisper_encoder.py against a fake pyxrt
def make_pyxrt(log):
    class Dev:
        def register_xclbin(self, xb):
            pass

    class Xclbin:
        def __init__(self, path):
            self.path = os.path.basename(path)

        def get_uuid(self):
            return self.path

        def get_kernels(self):
            return [types.SimpleNamespace(get_name=lambda: "k")]

    class Ctx:
        def __init__(self, dev, uuid):
            self.name = uuid

    class Run:
        def wait(self, ms):
            return 1

    class Kernel:
        def __init__(self, ctx, name):
            self.ctx = ctx.name

        def group_id(self, n):
            return n

        def __call__(self, op, ins, n, *bos):
            tag = int(np.frombuffer(bytes(ins.data[:4]), np.uint32)[0])
            log.append(("run", self.ctx, tag, tuple(b.id for b in bos)))
            return Run()

    class BO:
        cacheable = host_only = 0
        ids = 0

        def __init__(self, dev, size, flags, grp):
            BO.ids += 1
            self.id = BO.ids
            self.data = bytearray(size)

        def map(self):
            return memoryview(self.data)

        def write(self, b, off):
            self.data[off:off + len(b)] = b

        def sync(self, d, size=None, off=0):
            log.append(("sync", self.id, d, size, off))

    mod = types.ModuleType("pyxrt")
    mod.device = lambda i: Dev()
    mod.xclbin = Xclbin
    mod.hw_context = Ctx
    mod.kernel = Kernel
    mod.bo = BO
    mod.xclBOSyncDirection = types.SimpleNamespace(XCL_BO_SYNC_BO_TO_DEVICE="TO", XCL_BO_SYNC_BO_FROM_DEVICE="FR")
    mod.ert_cmd_state = types.SimpleNamespace(ERT_CMD_STATE_COMPLETED=1)
    return mod


TAGS = {"ln": 11, "rqo": 12, "qkv": 13, "fc1": 14, "fc2": 15, "e3f": 16}


@pytest.fixture
def artifact(tmp_path):
    m = MA.make_manifest()
    m["n_layer"] = 2
    files = {"lnq_xclbin": "lnq.xclbin", "x_xclbin": "x.xclbin", "e3f_xclbin": "e3f.xclbin",
             "x1": "x1.bin", "x2": "x2.bin", "frontend": "frontend.npz"}
    for k, t in TAGS.items():
        files[k + "_insts"] = k + "_insts.bin"
        np.array([t, 0, 0, 0], np.uint32).tofile(tmp_path / (k + "_insts.bin"))
    for k in ("lnq_xclbin", "x_xclbin", "e3f_xclbin"):
        (tmp_path / files[k]).write_bytes(b"x")
    np.zeros(2 * L1["xsz"], np.uint8).tofile(tmp_path / "x1.bin")
    np.zeros(2 * (L2["xsz"] - L2["xrq"]), np.uint8).tofile(tmp_path / "x2.bin")
    g = np.random.default_rng(3)
    fe = {"conv1.weight": (g.standard_normal((1280, 80, 3)) * 0.02).astype(np.float32), "conv1.bias": np.zeros(1280, np.float32),
          "conv2.weight": (g.standard_normal((1280, 1280, 3)) * 0.01).astype(np.float32), "conv2.bias": np.zeros(1280, np.float32),
          "positional_embedding": np.zeros((1500, 1280), np.float32), "ln_post.weight": np.ones(1280, np.float32),
          "ln_post.bias": np.full(1280, 0.5, np.float32)}
    np.savez(tmp_path / "frontend.npz", **fe)
    m["files"] = files
    json.dump(m, open(tmp_path / "manifest.json", "w"))
    return str(tmp_path)


def test_encoder_fake_npu(artifact, monkeypatch):
    log = []
    monkeypatch.setitem(sys.modules, "pyxrt", make_pyxrt(log))
    import whisper_encoder as WE
    enc = WE.WhisperEncoderNPU(artifact)
    mel = (np.random.default_rng(5).standard_normal((80, 3000)) * 0.5).astype(np.float32)
    out = enc(mel)
    assert out.shape == (1500, 1280) and np.isfinite(out).all() and np.allclose(out, 0.5)      # the fake device writes nothing: ln_post of zeros = its bias
    runs = [e for e in log if e[0] == "run"]
    names = {v: k for k, v in TAGS.items()}
    assert [names[e[2]] for e in runs] == ["ln", "qkv", "e3f", "rqo", "fc1", "fc2"] * 2
    ctx = [e[1] for e in runs]
    assert ctx[:6] == ["lnq.xclbin", "x.xclbin", "e3f.xclbin", "lnq.xclbin", "x.xclbin", "x.xclbin"]      # contexts A X E A X X (fc2 runs inside X)
    assert ctx[6:] == ctx[:6] and set(ctx) == {"lnq.xclbin", "x.xclbin", "e3f.xclbin"}                      # no context F
    assert ctx[6] == "lnq.xclbin"                                                                              # fc2 is followed by a launch on A (next layer)
    e = runs[2]                                              # attention: reads Q/K/V from bd1, writes O into bd2 (kernel args bd1, bd1, bd2)
    assert e[3][0] == e[3][1] and e[3][2] != e[3][0]
    bd1, bd2 = e[3][0], e[3][2]
    i_run = log.index(e)
    pads = [s for s in log[:i_run] if s[0] == "sync" and s[1] == bd1 and s[2] == "TO" and s[3] == 36 * 2560]
    assert sorted(p[4] for p in pads) == sorted(enc.l1["Q"] + i * enc.MAT + 1500 * 2560 for i in range(3))
    after = [s for s in log[i_run + 1:i_run + 3] if s[0] == "sync" and s[1] == bd2 and s[2] == "TO"]
    assert after and after[0][3:] == (36 * 2560, enc.l2["O"] + 1500 * 2560)
    assert not any(s[0] == "sync" and s[2] == "FR" and s[1] == bd1 for s in log)                # no Q/K/V read-back: the layout is in the DMAs
    assert set(enc.stats["prof_ms"]) >= {"fe", "lnq", "e3b", "rest"} and enc.stats["total_s"] > 0


# ---- fc2_in_x.py: prelude of the FC2-in-X instruction stream, on a tiny made-up CDO pair
def _cdo(path, writes):
    words = [0]                                                  # header: no further header words
    for a, v in writes:                                          # write64 (command 8, module 1): hi, lo, value
        words += [8 | (1 << 8) | (3 << 16), a >> 32, a & 0xFFFFFFFF, v]
    np.array(words, np.uint32).tofile(path)


def test_fc2_in_x_prelude(tmp_path):
    import struct
    import fc2_in_x as FX
    mt = lambda off: (1 << 20) | off                             # column 0, memory-tile row
    shim_ss, core_ss = 0x3F010, (2 << 20) | 0x3F020
    x = [(shim_ss, 7), (core_ss, 9), (mt(0xA0000), 1), (mt(0xC0000), 5)]
    f = [(shim_ss, 8), (mt(0xA0000), 11), (mt(0xA0004), 12), (mt(0xC0000), 2), (mt(0xA0634), 3)]
    _cdo(tmp_path / "x.bin", x)
    _cdo(tmp_path / "f.bin", f)
    body = [101, 102, 103]
    np.array([0x11, 0x22, 2, 16 + 4 * len(body)] + body, np.uint32).tofile(tmp_path / "fi.bin")
    st = FX.merge(str(tmp_path / "x.bin"), str(tmp_path / "f.bin"), str(tmp_path / "fi.bin"), str(tmp_path / "out.bin"))
    # 24 channel resets/releases, core_ss -> 0 (X only), shim_ss = F value, 1 BD block, 1 lock write, 1 queue start
    assert st["prelude_ops"] == 24 + 5 and st["queue"] == 1 and st["bds"] == 1 and st["f_ops"] == 2
    w = struct.unpack("<%dI" % (len(open(tmp_path / "out.bin", "rb").read()) // 4), open(tmp_path / "out.bin", "rb").read())
    assert w[0:2] == (0x11, 0x22) and w[2] == st["prelude_ops"] + 2 and w[3] == 4 * len(w) and list(w[-3:]) == body
    assert w[4:10] == (0, 0, mt(0xA0600), 0, 2, 0x18)           # first op: reset of memory-tile channel S2MM 0
    other = tmp_path / "f2.bin"
    _cdo(other, f + [((2 << 20) | 0x1D000, 1)])                  # a core BD that X does not have: the tiles are not identical
    with pytest.raises(SystemExit):
        FX.merge(str(tmp_path / "x.bin"), str(other), str(tmp_path / "fi.bin"), str(tmp_path / "o2.bin"))

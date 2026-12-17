# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""runtime/npu_backbone.py against a fake pyxrt: input packing, output decoding (plane/cp channel layout -> NCHW),
Hang on a failed run. No NPU is touched. The tensor table is the manifest of the bb640__dl 1-run artifacts."""
import json
import os
import sys
import types

import numpy as np
import pytest

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from runtime import npu_backbone as NB  # noqa: E402

T = {"img": dict(off=0, bytes=13107200, sh=320, sw=320, c=64, cp=64, planes=1, halo=0, h=320, w=320, bo="a"),
     "s3": dict(off=107482368, bytes=6553600, sh=80, sw=80, c=512, cp=128, planes=4, halo=0, h=80, w=80, bo="a"),
     "s4": dict(off=114035968, bytes=3276800, sh=40, sw=40, c=1024, cp=128, planes=8, halo=0, h=40, w=40, bo="a"),
     "s5": dict(off=0, bytes=1638400, sh=20, sw=20, c=2048, cp=256, planes=8, halo=0, h=20, w=20, bo="y")}
SIZES = {"a": 117_312_768, "w": 64, "y": 1_638_400}


def val(c, y, x):                      # the bf16 bits the fake kernel writes for channel c at (y, x)
    return (c * 7 + y * 3 + x) % 30000 + 1


def make_pyxrt(state):
    class BO:
        cacheable = host_only = 0

        def __init__(self, dev, size, flags, grp):
            self.buf = bytearray(size)

        def write(self, b, off):
            self.buf[off:off + len(b)] = b

        def sync(self, *a):
            pass

        def map(self):
            return memoryview(self.buf)

    class Run:
        def wait(self, ms):
            if state["fail"]:
                raise RuntimeError("timeout")
            return 0

    class Kernel:
        def __init__(self, *a):
            pass

        def group_id(self, i):
            return i

        def __call__(self, op, i0, i1, ba, bw, by):
            state["a"] = np.frombuffer(ba.buf, np.uint8).copy()          # what the host packed: image at offset 0
            for n in ("s3", "s4", "s5"):                                # the "NPU" writes the stage outputs
                t = T[n]
                buf = ba.buf if t["bo"] == "a" else by.buf
                a = np.frombuffer(buf, np.uint16, t["bytes"] // 2, t["off"]).reshape(t["planes"], t["sh"], t["sw"], t["cp"])
                for p in range(t["planes"]):
                    for j in (0, t["cp"] - 1):
                        a[p, :, :, j] = [[val(p * t["cp"] + j, y, x) for x in range(t["sw"])] for y in range(t["sh"])]
            return Run()

    ns = types.SimpleNamespace
    return ns(device=lambda i: ns(register_xclbin=lambda xb: None), xclbin=lambda p: ns(get_uuid=lambda: 0, get_kernels=lambda: [ns(get_name=lambda: "k")]),
              hw_context=lambda d, u: None, kernel=Kernel, bo=BO,
              ert_cmd_state=ns(ERT_CMD_STATE_COMPLETED=0), xclBOSyncDirection=ns(XCL_BO_SYNC_BO_TO_DEVICE=0, XCL_BO_SYNC_BO_FROM_DEVICE=1))


@pytest.fixture
def nb(tmp_path, monkeypatch):
    state = {"fail": False}
    monkeypatch.setitem(sys.modules, "pyxrt", make_pyxrt(state))
    m = {"tensors": T, "sizes": SIZES, "insts": ["i.bin"], "xclbin": "final.xclbin", "weights": "w.bin"}
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    np.arange(8, dtype=np.uint32).tofile(tmp_path / "i.bin")
    np.zeros(SIZES["w"], np.uint8).tofile(tmp_path / "w.bin")
    b = NB.NpuBackbone(str(tmp_path))
    b.state = state
    return b


def test_features_shapes_and_channel_layout(nb):
    x = np.zeros((1, 3, 640, 640), np.float32)
    s3, s4, s5 = nb.features(x)
    assert [s.shape for s in (s3, s4, s5)] == [(1, 512, 80, 80), (1, 1024, 40, 40), (1, 2048, 20, 20)]
    assert s3.dtype == np.float32
    for s, t in ((s3, T["s3"]), (s4, T["s4"]), (s5, T["s5"])):
        for p in range(t["planes"]):
            for j in (0, t["cp"] - 1):                      # channel c = plane * cp + j
                c = p * t["cp"] + j
                assert s[0, c, 3, 5] == NB.from_bf16_bits(np.array([val(c, 3, 5)], np.uint16))[0]
                assert s[0, c, t["h"] - 1, t["w"] - 1] == NB.from_bf16_bits(np.array([val(c, t["h"] - 1, t["w"] - 1)], np.uint16))[0]
    assert nb.last_npu_s >= 0 and nb.runs == 1


def test_input_is_packed_as_3x3_stride2_taps_in_bf16(nb):
    x = np.zeros((1, 3, 640, 640), np.float32)
    x[0, :, 10, 20] = [1.0, 2.0, -0.5]                      # pixel (y=10, x=20)
    nb.features(x)
    col = nb.state["a"][:T["img"]["bytes"]].view(np.uint16).reshape(320, 320, 64)
    # output position (5, 10) with stride 2 and padding 1 reads input (2*5-1+dy, 2*10-1+dx): (10, 20) is tap dy=1, dx=1 -> k = 3*(3*1+1) = 12
    assert col[5, 10, 12:15].tolist() == [0x3F80, 0x4000, 0xBF00]
    assert col[5, 10, 0:12].tolist() == [0] * 12 and col[5, 10, 27:].tolist() == [0] * 37


def test_failed_run_raises_hang(nb):
    nb.state["fail"] = True
    with pytest.raises(NB.Hang):
        nb.features(np.zeros((1, 3, 640, 640), np.float32))


def test_wrong_weight_size_is_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyxrt", make_pyxrt({"fail": False}))
    (tmp_path / "manifest.json").write_text(json.dumps({"tensors": T, "sizes": SIZES, "insts": ["i.bin"], "xclbin": "x", "weights": "w.bin"}))
    np.arange(8, dtype=np.uint32).tofile(tmp_path / "i.bin")
    np.zeros(10, np.uint8).tofile(tmp_path / "w.bin")
    with pytest.raises(ValueError):
        NB.NpuBackbone(str(tmp_path))

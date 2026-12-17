# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""npu_backbone.py: the docling-layout-heron backbone (ResNet-50vd, bf16) on an XDNA1 NPU. numpy + pyxrt only.

Artifacts (tools/make_artifacts.py; derived from the public model, not in git): ARTIFACT_DIR = manifest.json,
final.xclbin, insts_g<i>of<n>.bin, bb640_weights.bin (about 80 MB, uploaded once into a resident BO).
The engine runs the whole backbone in n runs of ONE xclbin (one hardware context).
Input : bf16 [3, 640, 640] as raw uint16 bits (features() rounds a float32 image for you).
Output: S3 [512, 80, 80], S4 [1024, 40, 40], S5 [2048, 20, 20], bf16 NCHW.
Every run is waited on with a deadline; a failed or late run raises Hang. After a Hang stop all NPU work: never retry,
reset or reload the device, reboot the machine (docs/safety.md).
"""
import json
import os
import time

import numpy as np

NAMES = ("s3", "s4", "s5")


def to_bf16_bits(x):
    """float32 array -> uint16 bf16 bits, round to nearest even (what torch .to(bfloat16) does; NaN is not handled)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def from_bf16_bits(b):
    return (np.asarray(b, np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


class Hang(RuntimeError):
    """A run did not complete. Stop all NPU work: do not retry, reset or reload the device."""


class NpuBackbone:
    def __init__(self, adir, dev=None, timeout_ms=10000):
        import pyxrt as x
        self.x, self.ms = x, int(timeout_ms)
        m = json.load(open(os.path.join(adir, "manifest.json")))
        self.m, self.t, self.sizes = m, m["tensors"], m["sizes"]
        self.dev = dev if dev is not None else x.device(0)
        self.xb = x.xclbin(os.path.join(adir, m["xclbin"]))
        self.dev.register_xclbin(self.xb)
        self.ctx = x.hw_context(self.dev, self.xb.get_uuid())
        self.k = x.kernel(self.ctx, self.xb.get_kernels()[0].get_name())
        self.OK = x.ert_cmd_state.ERT_CMD_STATE_COMPLETED
        self.TO, self.FR = x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, x.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
        self.ins = []
        for f in m["insts"]:
            a = np.fromfile(os.path.join(adir, f), np.uint32)
            b = x.bo(self.dev, a.nbytes, x.bo.cacheable, self.k.group_id(1))
            b.write(a.tobytes(), 0)
            b.sync(self.TO)
            self.ins.append((b, int(a.size)))
        self.bo = {n: x.bo(self.dev, int(self.sizes[n]), x.bo.host_only, self.k.group_id(3 + i)) for i, n in enumerate("awy")}
        w = np.fromfile(os.path.join(adir, m["weights"]), np.uint8)
        if w.size != self.sizes["w"]:
            raise ValueError(f"weights {w.size} B, manifest wants {self.sizes['w']}")
        self.map = {n: np.frombuffer(self.bo[n].map(), np.uint8, count=int(self.sizes[n])) for n in "awy"}
        for n in "awy":
            self.map[n][:] = 0
        self.map["w"][:] = w
        del w
        for n in "awy":
            self.bo[n].sync(self.TO)
        ti = self.t["img"]
        assert ti["halo"] == 0 and ti["planes"] == 1 and ti["c"] == 64 and ti["sh"] == ti["sw"] == 320
        self.runs = 0

    def _sync(self, n, d, off, nbytes):
        try:
            self.bo[n].sync(d, int(nbytes), int(off))
        except TypeError:
            self.bo[n].sync(d)

    def _put(self, xb):
        """xb: uint16 bf16 bits [3, 640, 640] -> im2col [320, 320, 64] (27 taps x channels, tap-major, rest 0) in the arena."""
        t = self.t["img"]; h = t["sh"]
        p = np.zeros((2 * h + 2, 2 * h + 2, 3), np.uint16)
        p[1:-1, 1:-1] = xb.transpose(1, 2, 0)
        col = np.zeros((h, h, 64), np.uint16)
        for dy in range(3):
            for dx in range(3):
                k = 3 * (3 * dy + dx)
                col[..., k:k + 3] = p[dy:dy + 2 * h:2, dx:dx + 2 * h:2]
        self.map[t["bo"]][t["off"]:t["off"] + t["bytes"]] = col.reshape(-1).view(np.uint8)
        self._sync(t["bo"], self.TO, t["off"], t["bytes"])

    def _get(self, name):
        t = self.t[name]; n = t["bo"]
        self._sync(n, self.FR, t["off"], t["bytes"])
        b = self.map[n][t["off"]:t["off"] + t["bytes"]].view(np.uint16).reshape(t["planes"], t["sh"], t["sw"], t["cp"])
        b = b[:, t["halo"]:t["halo"] + t["h"], t["halo"]:t["halo"] + t["w"]]
        return np.ascontiguousarray(b.transpose(0, 3, 1, 2)).reshape(t["c"], t["h"], t["w"])     # c = plane * cp + j

    def _run(self, ins):
        t = time.perf_counter()
        r = self.k(3, ins[0], ins[1], self.bo["a"], self.bo["w"], self.bo["y"])
        try:
            st = r.wait(self.ms)
        except RuntimeError as e:
            raise Hang(f"wait failed after {time.perf_counter() - t:.2f} s: {e}") from e
        if st != self.OK:
            raise Hang(f"run state {st} after {time.perf_counter() - t:.2f} s")
        return time.perf_counter() - t

    def __call__(self, xb):
        """xb: uint16 [3, 640, 640] (bf16 bits) -> (bytes of S3|S4|S5 bf16 NCHW, [shapes], npu seconds)."""
        xb = np.asarray(xb, np.uint16).reshape(3, 640, 640)
        self._put(xb)
        npu = sum(self._run(i) for i in self.ins)
        outs = [self._get(n) for n in NAMES]
        self.runs += 1
        return b"".join(o.tobytes() for o in outs), [list(o.shape) for o in outs], npu

    def features(self, x):
        """float32 [1, 3, 640, 640] (0..1 image) -> [S3, S4, S5] float32 NCHW with batch 1."""
        body, shapes, self.last_npu_s = self(to_bf16_bits(x.reshape(3, 640, 640)))
        out, pos = [], 0
        for sh in shapes:
            n = int(np.prod(sh))
            out.append(from_bf16_bits(np.frombuffer(body, np.uint16, n, pos)).reshape(1, *sh))
            pos += 2 * n
        return out

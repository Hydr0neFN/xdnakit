# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Minimal pyxrt runner: one hardware context, host-only buffers, every run with a timeout."""
import time
import numpy as np


class Hang(RuntimeError):
    """A run did not complete. Stop all NPU work: do not retry, reset or reload the device."""


class Runner:
    def __init__(self, xclbin, timeout_ms=4000):
        import pyxrt as x
        self.x, self.ms = x, timeout_ms
        self.dev = x.device(0); self.xb = x.xclbin(str(xclbin)); self.dev.register_xclbin(self.xb)
        self.ctx = x.hw_context(self.dev, self.xb.get_uuid())
        self.k = x.kernel(self.ctx, self.xb.get_kernels()[0].get_name())
        self.OK = x.ert_cmd_state.ERT_CMD_STATE_COMPLETED
        self.TO, self.FR = x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, x.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def insts(self, path):
        a = np.fromfile(path, np.uint32); b = self.x.bo(self.dev, a.nbytes, self.x.bo.cacheable, self.k.group_id(1))
        b.write(a.tobytes(), 0); b.sync(self.TO)
        return b, int(a.size)

    def bo(self, size, arg): return self.x.bo(self.dev, int(size), self.x.bo.host_only, self.k.group_id(3 + arg))

    def write(self, b, data):
        a = np.ascontiguousarray(data).reshape(-1).view(np.uint8)
        np.frombuffer(b.map(), np.uint8, count=a.size)[:] = a
        b.sync(self.TO)

    def read(self, b, n, dtype=np.int8):
        b.sync(self.FR)
        return np.frombuffer(b.map(), np.uint8, count=n).copy().view(dtype)

    def run(self, ins, *bos):
        t = time.perf_counter(); r = self.k(3, *ins, *bos)
        try: st = r.wait(self.ms)
        except RuntimeError as e: raise Hang(f"wait failed after {time.perf_counter() - t:.2f} s: {e}") from e   # XRT raises on timeout
        dt = time.perf_counter() - t
        if st != self.OK: raise Hang(f"run state {st} after {dt:.2f} s")
        return dt

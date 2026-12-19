# SPDX-License-Identifier: Apache-2.0
"""Whisper-large encoder (32 layers, hidden 1280, 20 heads, 1500 tokens per 30 s window) on the XDNA1 NPU. numpy + pyxrt only.

One layer = 6 NPU launches on 3 hardware contexts, no host work between them except one weight copy per layer (helper thread):

    A  lnq.xclbin     ln   layer norm 1 + per-token int8 quantise       (instruction stream ln)
    X  x.xclbin       qkv  int8 QKV passes, output Q, K, V bf16          (qkv)
    E  e3f.xclbin     fused attention. Its DMAs read Q, K, V straight from the QKV output buffer (the layout change and
                      the K transpose are in the BD dims and in the matmul loads) and write O row-major into the Rest buffer
    A                 rqo  O-projection int8 + residual, layer norm 2, quantise (rqo)
    X                 fc1  FC1 int8 + GELU                                (fc1)
    X                 fc2  FC2 bf16 + residual on 4 columns               (fc2: its instruction stream first rewrites the memory-tile DMAs,
                           locks and stream switches of context X to the FC2 layout, see fc2_in_x.py)

The fc2 stream leaves context X in the FC2 configuration. The firmware reloads the configuration of X on the next switch to X, so nothing is
undone after fc2. This needs a launch on another context (A) between fc2 and the next X launch: the layer loop does that (next layer norm,
or the first layer norm of the next window). Do not add an X launch right after fc2.

The host does the conv stem and ln_post in fp32 (numpy, BLAS) and zeroes the 36 pad rows of Q, K, V and O per layer.
A host problem (non-finite output) raises Int8Fallback; an NPU error raises Hang or the XRT error. After Hang do not retry,
reset the device or reload the driver (docs/safety.md).

The artifact directory comes from make_artifact.py (manifest.json, xclbins, instruction streams, x1.bin, x2.bin, frontend.npz).

The frontend `im2col` follows the whisper-xdna project (MIT, Copyright (c) 2026 Mikhail Kostryukov), see NOTICE.
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


class Hang(RuntimeError):
    """A run did not complete. Stop all NPU work: do not retry, reset or reload the device."""


class Int8Fallback(Exception):
    """The chain gave an unusable result without an NPU error: run this window on another encoder."""


def bits(a):
    """float32 -> bf16 bits, round to nearest even"""
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def flt(b):
    return (np.ascontiguousarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32)


def im2col(x, kernel, stride, pad):
    """x (C, T) -> (T_out, C * kernel), matching conv1d weight.reshape(O, C * k)."""
    C, T = x.shape
    xp = np.zeros((C, T + 2 * pad), dtype=x.dtype)
    xp[:, pad:pad + T] = x
    T_out = (T + 2 * pad - kernel) // stride + 1
    cols = np.empty((T_out, C * kernel), dtype=x.dtype)
    for j in range(kernel):
        cols[:, j::kernel] = xp[:, j:j + (T_out - 1) * stride + 1:stride].T
    return cols


class _Runner:
    """One hardware context, host-only buffers, every run with a deadline."""

    def __init__(self, dev, xclbin, timeout_ms):
        import pyxrt as x
        self.x, self.ms = x, int(timeout_ms)
        self.dev = dev if dev is not None else x.device(0)
        self.xb = x.xclbin(xclbin)
        self.dev.register_xclbin(self.xb)
        self.ctx = x.hw_context(self.dev, self.xb.get_uuid())
        self.k = x.kernel(self.ctx, self.xb.get_kernels()[0].get_name())
        self.OK = x.ert_cmd_state.ERT_CMD_STATE_COMPLETED
        self.TO, self.FR = x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, x.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE

    def insts(self, path):
        a = np.fromfile(path, np.uint32)
        b = self.x.bo(self.dev, a.nbytes, self.x.bo.cacheable, self.k.group_id(1))
        b.write(a.tobytes(), 0)
        b.sync(self.TO)
        return b, int(a.size)

    def bo(self, size, arg):
        b = self.x.bo(self.dev, int(size), self.x.bo.host_only, self.k.group_id(3 + arg))
        return b, np.frombuffer(b.map(), np.uint8, count=int(size))

    def run(self, ins, *bos):
        t = time.perf_counter()
        r = self.k(3, *ins, *bos)
        try:
            st = r.wait(self.ms)
        except RuntimeError as e:
            raise Hang(f"wait failed after {time.perf_counter() - t:.2f} s: {e}") from e
        if st != self.OK:
            raise Hang(f"run state {st} after {time.perf_counter() - t:.2f} s")


class _Blas:
    """Set the OpenBLAS thread count of numpy (the scipy_openblas64 library bundled with numpy) to 2 around the frontend and put it back. Any problem
    finding the library: no-op. Results do not depend on the thread count here (checked bit-identical on 53 windows); one thread costs about half the CPU seconds."""

    def __init__(self):
        self.lib = None
        try:
            import ctypes
            import glob
            d = os.path.join(os.path.dirname(np.__file__), os.pardir, "numpy.libs")
            for p in glob.glob(os.path.join(d, "libscipy_openblas*")):
                lib = ctypes.CDLL(p)
                if hasattr(lib, "scipy_openblas_set_num_threads64_") and hasattr(lib, "scipy_openblas_get_num_threads64_"):
                    self.lib = lib
                    break
        except Exception:
            self.lib = None

    def __enter__(self):
        self.n0 = self.lib.scipy_openblas_get_num_threads64_() if self.lib is not None else 0
        if self.lib is not None:
            self.lib.scipy_openblas_set_num_threads64_(2)
        return self

    def __exit__(self, *a):
        if self.lib is not None and self.n0 > 0:
            self.lib.scipy_openblas_set_num_threads64_(self.n0)


_S2 = np.float32(np.sqrt(2.0))
_A5, _A4, _A3, _A2, _A1, _PP = 1.061405429, -1.453152027, 1.421413741, -0.284496736, 0.254829592, 0.3275911


def gelu_inplace(x, rows=64):
    """x <- 0.5 * x * (1 + erf(x / sqrt2)) with a polynomial erf, in place and in row chunks that stay in cache (the unchunked form makes about 20 passes over a 15 MB array)."""
    for r in range(0, x.shape[0], rows):
        v = x[r:r + rows]
        z = v / _S2
        ax = np.abs(z)
        sg = np.sign(z)
        t = ax * _PP
        t += 1.0
        np.divide(1.0, t, out=t)
        a = t * _A5
        a += _A4
        a *= t
        a += _A3
        a *= t
        a += _A2
        a *= t
        a += _A1
        a *= t
        e = np.negative(ax)
        e *= ax
        np.exp(e, out=e)
        a *= e
        np.subtract(1.0, a, out=a)
        a *= sg
        a += 1.0
        v *= 0.5
        v *= a
    return x


PROF = ("fe", "load", "xin", "lnq", "pack", "e3b", "unpack", "rest", "xout", "post", "bg",
        "t_ln", "t_qkv", "t_rqo", "t_fc1", "t_fc2")    # bg: weight copy on the helper thread (not part of the serial sum); t_*: wall per launch


class WhisperEncoderNPU:
    """encoder = WhisperEncoderNPU(artifact_dir); out = encoder(mel) with mel float32 [80, 3000] (log-mel of one 30 s window) -> float32 [1500, 1280]."""

    def __init__(self, adir, dev=None):
        m = json.load(open(os.path.join(adir, "manifest.json")))
        self.m = m
        self.L, self.NV, self.D, self.n_layer = m["L"], m["NV"], m["D"], m["n_layer"]
        self.QROW, self.MAT, self.l1, self.l2 = m["QROW"], m["MAT"], m["l1"], m["l2"]
        f = lambda k: os.path.join(adir, m["files"][k])
        self.x1 = np.memmap(f("x1"), np.uint8, "r").reshape(self.n_layer, self.l1["xsz"])
        self.x2 = np.memmap(f("x2"), np.uint8, "r").reshape(self.n_layer, self.l2["xsz"] - self.l2["xrq"])
        z = np.load(f("frontend"))
        self.fe = {k: np.asarray(z[k], np.float32) for k in ("conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias", "positional_embedding", "ln_post.weight", "ln_post.bias")}
        self.c1 = np.ascontiguousarray(self.fe["conv1.weight"].reshape(self.fe["conv1.weight"].shape[0], -1).T)
        self.c2 = np.ascontiguousarray(self.fe["conv2.weight"].reshape(self.fe["conv2.weight"].shape[0], -1).T)
        self.blas = _Blas()
        L, NV, D, QROW, MAT, l1, l2 = self.L, self.NV, self.D, self.QROW, self.MAT, self.l1, self.l2
        # contexts: A (layer norm / quantise / O-projection streams), X (QKV, FC1 and FC2), E (attention)
        self.A = _Runner(dev, f("lnq_xclbin"), 4000)
        self.ia = {k: self.A.insts(f(f"{k}_insts")) for k in ("ln", "rqo")}
        self.slots = [(*self.A.bo(l1["xsz"], 0), *self.A.bo(l2["xsz"], 0)) for _ in range(2)]   # weights of layer l in slot l & 1 (bx1, mx1, bx2, mx2)
        self.bd1, self.md1 = self.A.bo(l1["dsz"], 1)
        self.bd2, self.md2 = self.A.bo(l2["dsz"], 1)
        # zeroed W_BYTES tiles at unused x2 bytes [null_off, null_off + null_tiles * W_BYTES): a step with flags == 0 is a no-op (keeps the residual slots aligned on F)
        no = int(m.get("null_off", 0))
        nz = int(m.get("null_tiles", 3)) * int(m["W_BYTES"])
        if no < 0 or nz < 0 or no + nz > l2["xrq"]:
            raise ValueError(f"invalid null tile range: no={no}, nz={nz}, xrq={l2['xrq']}")
        for _, _, bx2, mx2 in self.slots:
            mx2[no:no + nz] = 0
            bx2.sync(self.A.TO, nz, no)
        self.X = _Runner(self.A.dev, f("x_xclbin"), 4000)
        self.ix = {k: self.X.insts(f(f"{k}_insts")) for k in ("qkv", "fc1", "fc2")}      # fc2: runs inside X, no context F
        self.E = _Runner(self.A.dev, f("e3f_xclbin"), 20000)
        self.einsx = self.E.insts(f("e3f_insts"))
        self.ex, self.fut = ThreadPoolExecutor(1), None
        n = L * QROW
        self.n = n
        # device buffers as [L, D] uint16 views (rows >= NV are kept zero where the host writes them)
        u16 = lambda mp, o: mp[o: o + n].view(np.uint16).reshape(L, D)
        self.vx1, self.vx2 = u16(self.md1, l1["X"]), u16(self.md2, l2["X"])
        self.vy2 = u16(self.md2, l2["X2"])
        self.vx1[:] = 0
        self.vx2[:] = 0
        # pad rows (NV .. L) of Q, K, V in bd1 and of O in bd2: (offset, bytes)
        self.pad = [(l1["Q"] + i * MAT + NV * QROW, (L - NV) * QROW) for i in range(3)]
        self.opad = (l2["O"] + NV * QROW, (L - NV) * QROW)
        for o, k in self.pad:
            self.md1[o:o + k] = 0
        self.xp = None
        self.prof = dict.fromkeys(PROF, 0.0)
        self.cprof = dict.fromkeys(PROF, 0.0)
        self.stats = {}

    # ---- frontend / ln_post (CPU, fp32)
    def frontend(self, mel):
        """conv1 (k 3, stride 1) and conv2 (k 3, stride 2) as GEMMs over im2col matrices, GELU, positional embedding. conv1 writes into a persistent zero-padded
        (T + 2, C) buffer; the conv2 im2col matrix (To, 3 C) is filled from stride-2 row views of it into a persistent array: no transpose copy, no padded copy,
        no fresh 23 MB allocation. Same values as the plain im2col form (bit-identical)."""
        T = mel.shape[1]
        To = (T - 1) // 2 + 1
        C = self.c1.shape[1]
        if self.xp is None or self.xp.shape[0] != T + 2:
            self.xp = np.zeros((T + 2, C), np.float32)        # rows 0 and T + 1 stay zero (the conv2 padding)
            self.cols = np.empty((To, 3 * C), np.float32)
        xp, x1, cols = self.xp, self.xp[1:T + 1], self.cols
        c3 = cols.reshape(To, C, 3)
        with self.blas:
            np.matmul(im2col(mel, 3, 1, 1), self.c1, out=x1)
            x1 += self.fe["conv1.bias"]
            gelu_inplace(x1)
            for j in range(3):
                c3[:, :, j] = xp[j:j + 2 * To - 1:2]
            x = cols @ self.c2
            x += self.fe["conv2.bias"]
            gelu_inplace(x)
        x += self.fe["positional_embedding"][:x.shape[0]]
        return x.astype(np.float32, copy=False)

    def ln_post(self, x):
        mu = x.mean(-1, keepdims=True)
        v = ((x - mu) ** 2).mean(-1, keepdims=True)
        return ((x - mu) / np.sqrt(v + 1e-5) * self.fe["ln_post.weight"] + self.fe["ln_post.bias"]).astype(np.float32)

    # ---- timing (wall and CPU seconds per section, summed over the request)
    def _t0(self):
        return time.perf_counter(), time.process_time()

    def _lap(self, name, t):
        w, c = time.perf_counter(), time.process_time()
        self.prof[name] += w - t[0]
        self.cprof[name] += c - t[1]
        return w, c

    # ---- one layer
    def load_layer(self, l):
        """copy the weights of layer l from the page cache into slot l & 1 (helper thread: overlaps the NPU runs of the previous layer)"""
        A, l2 = self.A, self.l2
        bx1, mx1, bx2, mx2 = self.slots[l & 1]
        t, c = time.perf_counter(), time.thread_time()
        mx1[:] = self.x1[l]
        bx1.sync(A.TO)
        n = l2["xsz"] - l2["xrq"]
        mx2[l2["xrq"]:] = self.x2[l]
        bx2.sync(A.TO, n, l2["xrq"])
        self.prof["bg"] += time.perf_counter() - t
        self.cprof["bg"] += time.thread_time() - c

    def _prefetch(self, l):
        self.fut = self.ex.submit(self.load_layer, l)

    def layer(self, l):
        """X of this layer is in vx1 / vx2 (rows >= NV zero); the new X is left in vy2"""
        t = self._t0()
        self.fut.result()                                        # weights of layer l are in slot l & 1
        if l + 1 < self.n_layer:
            self._prefetch(l + 1)
        self._lap("load", t)
        self._compute(l)

    def attn(self):
        """Q, K, V on the device in bd1 (QKV pass) -> O on the device in bd2 (E3f). The pad rows of Q, K, V and O are zeroed: a masked key still gets a
        softmax weight of about 2^-90 (not 0), so the pad rows of V must be 0 for the same bytes as a packed layout."""
        t = self._t0()
        A = self.A
        for o, n in self.pad:                                 # md1 pad rows are kept 0 on the host; flush them over what the QKV pass wrote
            self.md1[o:o + n] = 0
            self.bd1.sync(A.TO, n, o)
        t = self._lap("pack", t)
        self.E.run(self.einsx, self.bd1, self.bd1, self.bd2)
        t = self._lap("e3b", t)
        o, n = self.opad
        self.md2[o:o + n] = 0
        self.bd2.sync(A.TO, n, o)
        self._lap("unpack", t)

    def _compute(self, l):
        A, l1, l2, n = self.A, self.l1, self.l2, self.n
        bx1, _, bx2, _ = self.slots[l & 1]
        t = self._t0()
        self.bd1.sync(A.TO, n, l1["X"])
        t = self._lap("xin", t)
        u = t
        A.run(self.ia["ln"], bx1, self.bd1, self.bd1)
        u = self._lap("t_ln", u)
        self.X.run(self.ix["qkv"], bx1, self.bd1, self.bd1)
        self._lap("t_qkv", u)
        self._lap("lnq", t)
        self.attn()
        t = self._t0()
        self.bd2.sync(A.TO, n, l2["X"])
        u = t
        A.run(self.ia["rqo"], bx2, self.bd2, self.bd2)
        u = self._lap("t_rqo", u)
        self.X.run(self.ix["fc1"], bx2, self.bd2, self.bd2)
        u = self._lap("t_fc1", u)
        self.X.run(self.ix["fc2"], bx2, self.bd2, self.bd2)         # leaves X in the FC2 configuration; the next launch is on A
        self._lap("t_fc2", u)
        self.bd2.sync(A.FR, n, l2["X2"])
        self._lap("rest", t)

    def set_x(self, x):
        """x uint16 [NV, D] -> X of the next layer (both buffers; rows >= NV stay zero)"""
        NV = self.NV
        self.vx1[:NV] = x
        self.vx2[:NV] = x

    def __call__(self, mel):
        t0, c0 = time.perf_counter(), time.process_time()
        if self.fut is not None:
            self.fut.result()                                    # a helper copy left over from a request that raised
        for k in PROF:
            self.prof[k] = self.cprof[k] = 0.0
        self._prefetch(0)                                        # layer 0 weights during the frontend
        mel = np.ascontiguousarray(mel, np.float32)
        x0 = self.frontend(mel)
        if x0.shape != (self.NV, self.D):
            raise Int8Fallback(f"frontend shape {x0.shape}")
        t1 = time.perf_counter()
        self._lap("fe", (t0, c0))
        t = self._t0()
        self.set_x(bits(x0))
        self._lap("xout", t)
        NV = self.NV
        for l in range(self.n_layer):
            self.layer(l)
            if l + 1 < self.n_layer:
                t = self._t0()
                self.set_x(self.vy2[:NV])
                self._lap("xout", t)
        t2 = time.perf_counter()
        t = self._t0()
        out = self.ln_post(flt(self.vy2[:NV]))
        self._lap("post", t)
        self.stats = dict(frontend_s=t1 - t0, layers_s=t2 - t1, total_s=time.perf_counter() - t0, cpu_s=time.process_time() - c0,
                          prof_ms={k: round(1e3 * self.prof[k]) for k in PROF}, cprof_ms={k: round(1e3 * self.cprof[k]) for k in PROF})
        if not np.isfinite(out).all():
            raise Int8Fallback("non-finite encoder output")
        return out

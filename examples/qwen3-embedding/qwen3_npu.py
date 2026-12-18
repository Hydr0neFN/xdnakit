# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Embedding-0.6B (bf16) on an AMD XDNA1 NPU: GEMMs on the NPU, the small ops on the host (numpy).

Model: 28 pre-norm decoder layers, D=1024, 16 q / 8 kv heads, head_dim 128, SwiGLU 3072, RMSNorm, QK-norm, NeoX RoPE,
causal attention, last-token pooling, L2 norm.

NPU part: every Linear (qkv, o, gate+up, down) runs on the prebuilt 16-core bf16 "reuse GEMM" xclbin
(S=10 steps of K=64, R=6 row blocks of 64 tokens, J=4 output groups, 4 columns x 4 cores).
One launch = 4 units, one per column. A unit = (K chunk of 640, N block of 1024). The K chunks of one output are summed on the host in fp32.
Layout (checked against the bf16 tile format of design/tile.py):
  x  per column: [J][R][S][64 tok][64 k] bf16   (the same A is replayed for each j)
  w  per column: [J][4 core][S][8192 B packed 64x64 bf16 tile + 736 B parameter block]
  y  per column: [J][R][2 token halves][4 core][32 tok x 64 ch bf16]
Weights are prepared once (prep_weights.py) and every launch has its own weight buffer, so a launch only writes x and reads y.
"""
import ctypes
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

D, NL, NQ, NKV, HD, FF = 1024, 28, 16, 8, 128, 3072
EPS, THETA = 1e-6, 1e6
S, R, J, NC = 10, 6, 4, 4
KCH, ROWS, NBLK = S * 64, R * 64, J * NC * 64           # K per unit, tokens per pass, N per unit
TILE_B, PARAM_B = 8192, 736
WT = TILE_B + PARAM_B
UNIT_W = J * NC * S * WT                                # weight bytes of one unit
LAUNCH_W = NC * UNIT_W
X_COL, Y_COL = J * R * S * TILE_B, J * R * 2 * NC * 4096   # bytes per column
F_FIRST, F_MAC, F_LAST, F_BF16 = 1, 2, 4, 128
NSLOT, HT = 3, 4                                         # x/y buffer sets in flight, host threads for the small ops
OPS = {"qkv": (4096, 1024), "o": (1024, 2048), "gu": (6144, 1024), "down": (1024, 3072)}   # name -> (N, K)


def _load_host_lib():
    """host_pack.so (build line in host_pack.c) moves the A packing, the x fill, the y convert+add and the output reorder to C. None = numpy path."""
    p = os.environ.get("HOST_PACK_SO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "host_pack.so"))
    if os.environ.get("HOST_PACK", "1") == "0" or not os.path.exists(p): return None
    L = ctypes.CDLL(p); P, I = ctypes.c_void_p, ctypes.c_int64
    L.hp_pack_a.argtypes = [P, I, I, I, I, I, I, I, I, P]; L.hp_fill_x.argtypes = [P, P, I, I, I, I, I]
    L.hp_acc_y.argtypes = [P, P, I, I, I, I, I]; L.hp_finish.argtypes = [P, P, I, I, I, I, I, I, I, I, I]
    F = ctypes.c_float
    L.hp_rms.argtypes = [P, P, P, I, I, I, F]; L.hp_qknorm_rope.argtypes = [P, I, P, P, P, P, I, I, I, F]; L.hp_copy_bf16r.argtypes = [P, I, P, I, I, I]
    L.hp_swiglu.argtypes = [P, P, I, I, I]; L.hp_attn.argtypes = [P, P, P, P, I, I, I, I, I, P]
    for f in (L.hp_pack_a, L.hp_fill_x, L.hp_acc_y, L.hp_finish, L.hp_rms, L.hp_qknorm_rope, L.hp_copy_bf16r, L.hp_swiglu, L.hp_attn): f.restype = None
    return L


def bf16_bits(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u + (0x7FFF + ((u >> 16) & 1))) >> 16).astype(np.uint16)


def bf16_float(b):
    return (np.ascontiguousarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16r(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u + (0x7FFF + ((u >> 16) & 1))) & np.uint32(0xFFFF0000)).view(np.float32)


def op_shape(name):
    n, k = OPS[name]
    return -(-k // KCH), n // NBLK          # K chunks, N blocks


def param_blocks():
    """(S, 736) uint8: parameter block of each step (flags, kb; no bias)."""
    out = np.zeros((S, PARAM_B), np.uint8)
    for k in range(S):
        p = np.zeros(PARAM_B // 4, np.int32)
        p[0] = F_MAC | F_BF16 | (F_FIRST if k == 0 else 0) | (F_LAST if k == S - 1 else 0)
        p[2] = 8                              # kb (tile.py: KB16 // 8 = 8)
        out[k] = p.view(np.uint8)
    return out


def pack_units(w):
    """w [N, K] float32 (bf16 values) -> uint8 [launch][4 col][J][NC][S][WT]; the last launch repeats its first unit to fill the columns."""
    n, k = w.shape
    nk = -(-k // KCH); nb = n // NBLK
    wp = np.zeros((n, nk * KCH), np.uint16); wp[:, :k] = bf16_bits(w)
    x = wp.reshape(nb, J, NC, 4, 4, 4, nk, S, 8, 8)          # nb j core | Jp b nn | nk s | kk kin
    x = x.transpose(0, 1, 2, 6, 7, 3, 8, 4, 9, 5)            # nb j core nk s Jp kk b kin nn
    t = np.ascontiguousarray(x).reshape(nb, J, NC, nk, S, 4096).view(np.uint8).reshape(nb, J, NC, nk, S, TILE_B)
    u = np.concatenate([t, np.broadcast_to(param_blocks(), (nb, J, NC, nk, S, PARAM_B))], -1)
    u = np.ascontiguousarray(u.transpose(3, 0, 1, 2, 4, 5)).reshape(nk * nb, UNIT_W)      # unit = (kc, nb), kc-major
    nl = -(-u.shape[0] // NC)
    if nl * NC > u.shape[0]:
        u = np.concatenate([u, np.broadcast_to(u[(nl - 1) * NC], (nl * NC - u.shape[0], UNIT_W))])
    return u.reshape(nl, LAUNCH_W)


def unpack_unit(unit):
    """inverse of pack_units for one unit: -> [J][NC][64 out][S*64 in] float32 (used by the mock runner and the tests)."""
    t = unit.reshape(J, NC, S, WT)[..., :TILE_B]
    x = bf16_float(np.ascontiguousarray(t).view(np.uint16)).reshape(J, NC, S, 4, 8, 4, 8, 4)   # j core s Jp kk b kin nn
    return x.transpose(0, 1, 3, 5, 7, 2, 4, 6).reshape(J, NC, 64, S * 64)


class Hang(RuntimeError):
    """A run did not complete: stop all NPU work, do not retry, reset or reload the device."""


class NpuRunner:
    """pyxrt wrapper: one hw context, async launches, host-only buffers."""
    def __init__(self, xclbin, insts, timeout_ms=20000, dev=None):
        import pyxrt as x
        self.x, self.ms = x, timeout_ms
        self.dev = dev if dev is not None else x.device(0); xb = x.xclbin(str(xclbin)); self.dev.register_xclbin(xb)
        self.ctx = x.hw_context(self.dev, xb.get_uuid())
        self.k = x.kernel(self.ctx, xb.get_kernels()[0].get_name())
        self.OK = x.ert_cmd_state.ERT_CMD_STATE_COMPLETED
        self.TO, self.FR = x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, x.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
        a = np.fromfile(insts, np.uint32)
        self.ib = x.bo(self.dev, a.nbytes, x.bo.cacheable, self.k.group_id(1)); self.ib.write(a.tobytes(), 0); self.ib.sync(self.TO); self.n = int(a.size)

    def bo(self, size, arg):
        b = self.x.bo(self.dev, int(size), self.x.bo.host_only, self.k.group_id(3 + arg))
        return b, np.frombuffer(b.map(), np.uint8, count=int(size))

    def start(self, bx, bw, by):
        bx.sync(self.TO); self.t0 = time.perf_counter()
        return self.k(3, self.ib, self.n, bx, bw, by)

    def wait(self, run, by):
        try: st = run.wait(self.ms)
        except RuntimeError as e: raise Hang(f"wait failed after {time.perf_counter() - self.t0:.2f} s: {e}") from e
        if st != self.OK: raise Hang(f"run state {st}")
        by.sync(self.FR)


class MockRunner:
    """CPU emulation of one launch from the same x / w / y bytes (checks the packing and the layout, not the hardware)."""
    class _B:
        def __init__(s, n): s.a = np.zeros(n, np.uint8)
    def __init__(self, *a, **k): pass

    def bo(self, size, arg):
        b = self._B(size); return b, b.a

    def start(self, bx, bw, by):
        x = bx.a.view(np.uint16).reshape(NC, J, R, S, 64, 64); w = bw.a
        y = by.a.view(np.uint16).reshape(NC, J, R, 2, NC, 32, 64)
        for c in range(NC):
            a = bf16_float(x[c, 0]).transpose(0, 2, 1, 3).reshape(R * 64, S * 64)
            wm = unpack_unit(w[c * UNIT_W:(c + 1) * UNIT_W])           # [J][NC][64][S*64]
            o = np.einsum("mk,jcnk->jcmn", a, wm)                      # [J][NC][R*64][64]
            o = bf16_bits(o).reshape(J, NC, R, 2, 32, 64).transpose(0, 2, 3, 1, 4, 5)
            y[c] = o
        return None

    def wait(self, run, by): pass


class Engine:
    def __init__(self, model_dir, backend="npu", xclbin=None, insts=None, preload=True, dev=None):
        self.dir = model_dir
        self.meta = json.load(open(os.path.join(model_dir, "meta.json")))
        sm = np.load(os.path.join(model_dir, "small.npz")); self.small = {k: sm[k] for k in sm.files}
        self.eq = np.load(os.path.join(model_dir, "emb_q.npy"), mmap_mode="r"); self.es = np.load(os.path.join(model_dir, "emb_s.npy"), mmap_mode="r")
        self.wfile = np.memmap(os.path.join(model_dir, "weights.bin"), np.uint8, "r")
        self.run = (MockRunner() if backend == "mock" else NpuRunner(xclbin or os.path.join(model_dir, "final.xclbin"), insts or os.path.join(model_dir, "insts.bin"), dev=dev))
        self.xb = [self.run.bo(NC * X_COL, 0) for _ in range(NSLOT)]; self.yb = [self.run.bo(NC * Y_COL, 2) for _ in range(NSLOT)]
        self.lib = _load_host_lib()
        if self.lib is not None:                      # reusable work buffers (largest op: 5 K chunks, 6 N blocks)
            self.chb = np.empty(5 * R * S * 4096, np.uint16); self.accb = np.empty(6 * J * R * 2 * NC * 32 * 64, np.float32)
            self.srcp = (ctypes.c_void_p * NC)(); self.smc = {k: np.ascontiguousarray(v, np.float32) for k, v in self.small.items()}
        self.pool = ThreadPoolExecutor(1); self.hpool = ThreadPoolExecutor(HT); self.scr = np.empty((J, R, 2, NC, 32, 64), np.uint32)
        self.wbo = {}
        if preload: self.load_weights()
        f = THETA ** (-np.arange(HD // 2, dtype=np.float64) * 2 / HD); self.inv_f = f
        self.stat = dict(launches=0, gemm_s=0.0, fill_s=0.0, wait_s=0.0, unpack_s=0.0, host_s=0.0)

    def load_weights(self):
        for key, off in self.meta["w"].items():
            nl = self.meta["nl"][key.split(".")[1]]
            for i in range(nl):
                if (key, i) in self.wbo: continue
                b, v = self.run.bo(LAUNCH_W, 1); v[:] = self.wfile[off + i * LAUNCH_W: off + (i + 1) * LAUNCH_W]
                if hasattr(b, "sync"): b.sync(self.run.TO)
                self.wbo[(key, i)] = b

    # ------------------------------------------------------------------ GEMM
    def gemm(self, layer, op, a):
        """a [M, K] float32 -> bf16(a @ W.T) as float32 [M, N]; W is the bf16 weight of the layer."""
        return self.gemm_np(layer, op, a) if self.lib is None else self.gemm_c(layer, op, a)

    def gemm_c(self, layer, op, a):
        """same as gemm_np (bit-identical result); the per-launch host work runs in C without the GIL."""
        t0 = time.perf_counter(); n, k = OPS[op]; nk, nb = op_shape(op); m = a.shape[0]; L = self.lib
        a = np.ascontiguousarray(a, np.float32); out = np.empty((m, n), np.float32); key = f"{layer}.{op}"
        units = [(kc, b) for kc in range(nk) for b in range(nb)]; nl = -(-len(units) // NC); nbo = n // NBLK
        for r0 in range(0, m, ROWS):
            rows = min(ROWS, m - r0); rb = -(-rows // 64); csz = rb * S * 4096
            ch = self.chb[:nk * csz]; acc = self.accb[:nb * J * rb * 16384]
            ap_, chp = a[r0:].ctypes.data, ch.ctypes.data; fut = {}; run = {}
            if rb == 1: L.hp_pack_a(ap_, rows, k, rb, S, 0, nk, 0, 1, chp)
            else: list(self.hpool.map(lambda t: L.hp_pack_a(ap_, rows, k, rb, S, t[0], t[0] + 1, t[1], t[1] + 1, chp), [(kc, r) for kc in range(nk) for r in range(rb)]))
            for li in range(nl + 2):
                if li < nl:
                    xs = li % NSLOT; t1 = time.perf_counter()
                    for c in range(NC):
                        ui = li * NC + c; self.srcp[c] = chp + (units[ui if ui < len(units) else li * NC][0]) * csz * 2
                    L.hp_fill_x(self.xb[xs][1].ctypes.data, ctypes.addressof(self.srcp), NC, J, R, csz, S * 4096)
                    if li - NSLOT in fut: fut.pop(li - NSLOT).result()            # y slot li % NSLOT is free again
                    self.stat["fill_s"] += time.perf_counter() - t1
                    run[li] = self.run.start(self.xb[xs][0], self.wbo[(key, li)], self.yb[xs][0]); self.stat["launches"] += 1
                if 0 <= li - 1 < nl:
                    t1 = time.perf_counter(); self.run.wait(run.pop(li - 1), self.yb[(li - 1) % NSLOT][0]); self.stat["wait_s"] += time.perf_counter() - t1
                    fut[li - 1] = self.pool.submit(self._unpack_c, self.yb[(li - 1) % NSLOT][1], units, li - 1, acc, rb)
            for f in fut.values(): f.result()
            accp, outp = acc.ctypes.data, out[r0:].ctypes.data
            if rows < 128: L.hp_finish(accp, outp, J, NC, rb, rows, n, 0, nb, 0, J)
            else: list(self.hpool.map(lambda t: L.hp_finish(accp, outp, J, NC, rb, rows, n, t[0], t[0] + 1, t[1], t[1] + 1), [(b, j) for b in range(nb) for j in range(J)]))
        self.stat["gemm_s"] += time.perf_counter() - t0
        return out

    def _unpack_c(self, yv, units, li, acc, rb):
        t1 = time.perf_counter()
        for c in range(NC):
            ui = li * NC + c
            if ui >= len(units): break
            kc, b = units[ui]
            self.lib.hp_acc_y(yv.ctypes.data + c * Y_COL, acc.ctypes.data + b * J * rb * 16384 * 4, J, R, rb, 16384, int(kc == 0))
        self.stat["unpack_s"] += time.perf_counter() - t1

    def gemm_np(self, layer, op, a):
        t0 = time.perf_counter(); n, k = OPS[op]; nk, nb = op_shape(op); m = a.shape[0]
        out = np.empty((m, n), np.float32); key = f"{layer}.{op}"
        units = [(kc, b) for kc in range(nk) for b in range(nb)]; nl = -(-len(units) // NC)
        for r0 in range(0, m, ROWS):
            blk = a[r0:r0 + ROWS]; rows = blk.shape[0]; rb = -(-rows // 64)
            ap = np.zeros((rb * 64, nk * KCH), np.uint16); ap[:rows, :k] = bf16_bits(blk)
            ch = np.ascontiguousarray(ap.reshape(rb, 64, nk, S, 64).transpose(2, 0, 3, 1, 4)).reshape(nk, rb, S * 4096)   # [kc][row block][S tiles]
            acc = np.zeros((nb, J, rb, 2, NC, 32, 64), np.float32); fut = {}; run = {}
            for li in range(nl + 2):
                if li < nl:
                    xs = li % NSLOT; xv = self.xb[xs][1].view(np.uint16).reshape(NC, J, R, S * 4096); t1 = time.perf_counter()
                    for c in range(NC):
                        ui = li * NC + c
                        xv[c, :, :rb] = ch[units[ui if ui < len(units) else li * NC][0]][None]
                    if li - NSLOT in fut: fut.pop(li - NSLOT).result()            # y slot li % NSLOT is free again
                    self.stat["fill_s"] += time.perf_counter() - t1
                    run[li] = self.run.start(self.xb[xs][0], self.wbo[(key, li)], self.yb[xs][0]); self.stat["launches"] += 1
                if 0 <= li - 1 < nl:
                    t1 = time.perf_counter(); self.run.wait(run.pop(li - 1), self.yb[(li - 1) % NSLOT][0]); self.stat["wait_s"] += time.perf_counter() - t1
                    fut[li - 1] = self.pool.submit(self._unpack, self.yb[(li - 1) % NSLOT][1], units, li - 1, acc, rb)
            for f in fut.values(): f.result()
            o = acc.transpose(0, 2, 3, 5, 1, 4, 6).reshape(nb, rb * 64, NBLK)      # nb, (R h t32), (J core ch)
            out[r0:r0 + rows] = bf16r(o.transpose(1, 0, 2).reshape(rb * 64, n)[:rows])
        self.stat["gemm_s"] += time.perf_counter() - t0
        return out

    def _unpack(self, yv, units, li, acc, rb):
        t1 = time.perf_counter(); y = yv.view(np.uint16).reshape(NC, J, R, 2, NC, 32, 64)
        for c in range(NC):
            ui = li * NC + c
            if ui >= len(units): break
            np.copyto(self.scr[:, :rb], y[c, :, :rb], casting="unsafe"); self.scr[:, :rb] <<= 16
            acc[units[ui][1]] += self.scr[:, :rb].view(np.float32)
        self.stat["unpack_s"] += time.perf_counter() - t1

    # ------------------------------------------------------------------ host ops
    def rms(self, x, w):
        x = x.astype(np.float32); return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w

    def rope(self, x, cs):
        c, s_ = cs; h = HD // 2; x1, x2 = x[..., :h], x[..., h:]
        return np.concatenate([x1 * c - x2 * s_, x2 * c + x1 * s_], -1)

    def _att_heads(self, qh, kh, vh, h0, h1, out, n):
        sc_ = 1.0 / np.sqrt(HD); QB = 128
        for a in range(0, n, QB):
            b = min(n, a + QB); sc = np.matmul(qh[h0:h1, a:b], kh[h0:h1, :b].transpose(0, 2, 1)) * sc_
            sc = np.where((np.arange(b)[None, :] > np.arange(a, b)[:, None])[None], np.float32(-1e30), sc)
            sc -= sc.max(-1, keepdims=True); p = np.exp(sc); p /= p.sum(-1, keepdims=True)
            out[h0:h1, a:b] = np.matmul(bf16r(p), vh[h0:h1, :b])

    def attention(self, q, k, v):
        """causal GQA for one sequence. q (n,16,128), k/v (n,8,128), bf16 inputs and bf16 probabilities."""
        n = q.shape[0]; q, k, v = bf16r(q), bf16r(k), bf16r(v)
        qh = q.transpose(1, 0, 2); kh = np.repeat(k.transpose(1, 0, 2), NQ // NKV, 0); vh = np.repeat(v.transpose(1, 0, 2), NQ // NKV, 0)
        out = np.empty((NQ, n, HD), np.float32); g = NQ // HT
        list(self.hpool.map(lambda i: self._att_heads(qh, kh, vh, i * g, (i + 1) * g, out, n), range(HT)))
        return out.transpose(1, 0, 2).reshape(n, NQ * HD)

    def swiglu(self, gu):
        a_, b_ = gu[:, :FF], gu[:, FF:]; out = np.empty_like(a_)

        def f(r0, r1): out[r0:r1] = a_[r0:r1] / (1 + np.exp(np.minimum(-a_[r0:r1], 80))) * b_[r0:r1]
        m = gu.shape[0]; st = max(64, -(-m // HT))
        list(self.hpool.map(lambda r: f(r, min(m, r + st)), range(0, m, st)))
        return out

    def embed_tokens(self, ids):
        ids = np.asarray(ids); rows = np.asarray(self.eq[ids], np.float32); sc = np.asarray(self.es[ids], np.float32)
        return (rows.reshape(len(ids), D // 32, 32) * sc[..., None]).reshape(len(ids), D)

    def _par(self, fn, total, minchunk=64):
        """fn(r0, r1) over [0, total) on the host threads (the C calls run without the GIL)."""
        if total <= minchunk: return fn(0, total)
        st = -(-total // HT); list(self.hpool.map(lambda r: fn(r, min(total, r + st)), range(0, total, st)))

    def forward(self, seqs):
        """seqs: list of token-id lists -> (len(seqs), 1024) float32, L2-normalised (last-token pooling)."""
        return self.forward_np(seqs) if self.lib is None else self.forward_c(seqs)

    def forward_c(self, seqs):
        """same as forward_np; rms, qk-norm + rope, attention and swiglu run in C (fp32, AVX2)."""
        L, sm = self.lib, self.smc; lens = [len(s) for s in seqs]; ends = np.cumsum(lens); starts = ends - np.array(lens)
        x = self.embed_tokens(np.concatenate([np.asarray(s) for s in seqs])); n = x.shape[0]
        ang = np.concatenate([np.arange(m, dtype=np.float64) for m in lens])[:, None] * self.inv_f[None, :]
        cs = np.ascontiguousarray(np.cos(ang), np.float32); sn = np.ascontiguousarray(np.sin(ang), np.float32)
        qb = np.empty((n, NQ, HD), np.float32); kb = np.empty((n, NKV, HD), np.float32); vb = np.empty((n, NKV, HD), np.float32); att = np.empty((n, NQ * HD), np.float32)
        g = NQ // HT; tasks = [(int(a), int(b), t) for a, b in zip(starts, ends) for t in range(HT)]; scr = np.empty((len(tasks), int(max(lens)) + 16), np.float32)
        rms = lambda x_, w: self._rms_c(x_, w)
        for l in range(NL):
            qkv = self.gemm(l, "qkv", rms(x, sm[f"an{l}"])); p0 = qkv.ctypes.data
            def qkr(a, b):
                L.hp_qknorm_rope(p0, 4096, sm[f"qn{l}"].ctypes.data, cs.ctypes.data, sn.ctypes.data, qb.ctypes.data, a, b, NQ, EPS)
                L.hp_qknorm_rope(p0 + NQ * HD * 4, 4096, sm[f"kn{l}"].ctypes.data, cs.ctypes.data, sn.ctypes.data, kb.ctypes.data, a, b, NKV, EPS)
                L.hp_copy_bf16r(p0 + (NQ + NKV) * HD * 4, 4096, vb.ctypes.data, a, b, NKV * HD)
            self._par(qkr, n)
            def at(i):
                a, b, t = tasks[i]
                L.hp_attn(qb.ctypes.data + a * NQ * HD * 4, kb.ctypes.data + a * NKV * HD * 4, vb.ctypes.data + a * NKV * HD * 4, att.ctypes.data + a * NQ * HD * 4,
                           int(b - a), NQ, NKV, t * g, (t + 1) * g, scr[i].ctypes.data)
            list(self.hpool.map(at, range(len(tasks))))
            x = x + self.gemm(l, "o", att)
            gu = self.gemm(l, "gu", rms(x, sm[f"fn{l}"])); sw = np.empty((n, FF), np.float32); gp = gu.ctypes.data
            self._par(lambda a, b: L.hp_swiglu(gp, sw.ctypes.data, a, b, FF), n)
            x = x + self.gemm(l, "down", sw)
        v = self.rms(x[ends - 1], sm["onorm"])
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def _rms_c(self, x, w):
        out = np.empty_like(x); L = self.lib; xp, op, wp = x.ctypes.data, out.ctypes.data, w.ctypes.data
        self._par(lambda a, b: L.hp_rms(xp, wp, op, a, b, D, EPS), x.shape[0]); return out

    def forward_np(self, seqs):
        """seqs: list of token-id lists -> (len(seqs), 1024) float32, L2-normalised (last-token pooling)."""
        lens = [len(s) for s in seqs]; ends = np.cumsum(lens); starts = ends - np.array(lens)
        x = self.embed_tokens(np.concatenate([np.asarray(s) for s in seqs])); pos = np.concatenate([np.arange(n, dtype=np.float64) for n in lens]); sm = self.small
        ang = pos[:, None] * self.inv_f[None, :]; cs = (np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :])
        for l in range(NL):
            h = self.rms(x, sm[f"an{l}"]); qkv = self.gemm(l, "qkv", h); n = x.shape[0]
            q = qkv[:, :NQ * HD].reshape(n, NQ, HD); k = qkv[:, NQ * HD:NQ * HD + NKV * HD].reshape(n, NKV, HD); v = qkv[:, NQ * HD + NKV * HD:].reshape(n, NKV, HD)
            q = self.rope(self.rms(q, sm[f"qn{l}"]), cs); k = self.rope(self.rms(k, sm[f"kn{l}"]), cs)
            att = np.concatenate([self.attention(q[a:b], k[a:b], v[a:b]) for a, b in zip(starts, ends)])
            x = x + self.gemm(l, "o", att)
            h = self.rms(x, sm[f"fn{l}"]); gu = self.gemm(l, "gu", h)
            x = x + self.gemm(l, "down", self.swiglu(gu))
        v = self.rms(x[ends - 1], sm["onorm"])
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def embed_batch(self, seqs, max_tokens=2048):
        """split a request into forwards of at most max_tokens tokens (sequences stay whole)."""
        out = [None] * len(seqs); cur, tok = [], 0
        for i, s in enumerate(seqs):
            if cur and tok + len(s) > max_tokens:
                for j, v in zip(cur, self.forward([seqs[j] for j in cur])): out[j] = v
                cur, tok = [], 0
            cur.append(i); tok += len(s)
        if cur:
            for j, v in zip(cur, self.forward([seqs[j] for j in cur])): out[j] = v
        return np.vstack(out)

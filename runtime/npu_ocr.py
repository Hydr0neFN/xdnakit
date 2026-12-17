# SPDX-License-Identifier: Apache-2.0
"""npu_ocr.py: PP-OCRv6 rec (small) on an XDNA1 NPU. numpy + onnxruntime + pyxrt (pyxrt only in NpuOcr.__init__).

The rec network is split: the host parts (stem, D1..D13, tail) run in onnxruntime on the CPU. The 13 flat 1x1 segments
(two bf16 convs + GELU each) run on the NPU as one of 25 designs (5 buckets x 5 shapes) of ONE xclbin = ONE hardware context.
A page is cut into 2-3 groups of whole batches. Each group runs in its own host thread; the device steps of all groups are
serialized by one lock.
Artifacts (tools/build_ocr.py; derived from the public model, not in git): ARTIFACT_DIR = manifest.json (with the sha256 of
every file), final.xclbin, insts/, weights.bin, parts/*.onnx, ocr_pack.so (built from runtime/ocr_pack.c).
Input : list of f32 batches [N, 3, 48, W] (the preprocessing of server/ocr.py).
Output: per batch (idx uint16 [N, T], prob float16 [N, T]) = argmax and max probability of every CTC frame.
Every run is waited on with a deadline; a failed or late run raises Hang. After a Hang stop all NPU work: never retry,
reset or reload the device, reboot the machine (docs/safety.md).
"""
import ctypes as C
import hashlib
import itertools
import json
import os
import queue
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor

import numpy as np

W = 256
COUT = dict(s96=96, a96=192, b192=192, c384=384, s384=384)
SEGSHAPE = ["s96"] * 3 + ["a96"] + ["b192"] * 6 + ["c384"] + ["s384"] * 2
NG3 = 16000                       # pages with Q >= NG3 use 3 groups, else 2
PACKT = 4                         # pack / unpack threads
MAX_BATCHES, MAX_N, MAX_W, H_IN = 512, 16, 4096, 48
MAX_SLOTS = 3                     # arena slots = group threads running at the same time (each slot pins 258 MB)
GREEDY_NB = 24                    # above this many batches the group split is greedy (the exact search grows with C(nb, ng))
CIN = dict(s96=96, a96=96, b192=192, c384=192, s384=384)
# planner model: ms per bucket row K on the device, host ms per K / Q (measured on the verified machine)
DEVK = dict(s96=0.085, a96=0.050, b192=0.140, c384=0.085, s384=0.175)
CONVK, LAUNCH = 0.022, 0.145
HOSTQ = dict(stem=0.0065, dw=0.0100 / 13, tail=0.0102)


class Hang(RuntimeError):
    """A run did not complete. Stop all NPU work: do not retry, reset or reload the device."""


def wq(w): return -(-w // 4)
def qcap(K): return (256 * K) // 6        # columns * lines a bucket of rows K holds
def batch_q(b): return b[0] * wq(b[3])


def fits(batches, ladder=(92, 130, 182, 256, 358)):
    """True when every batch [N, 3, 48, W] is a shape the designs can take."""
    return 1 <= len(batches) <= MAX_BATCHES and all(
        1 <= b.shape[0] <= MAX_N and b.shape[1:3] == (3, H_IN) and 16 <= b.shape[3] <= MAX_W and batch_q(b.shape) <= qcap(ladder[-1])
        for b in batches)


def model_wall(gs):
    """planner model: wall time of the groups [(idx, K, Q)] (one host, one device resource)"""
    ch = []
    for _, K, Q in gs:
        c = [("H", HOSTQ["stem"] * Q)]
        for sh in SEGSHAPE:
            c += [("H", HOSTQ["dw"] * Q), ("H", CONVK * K / 2), ("D", LAUNCH + DEVK[sh] * K), ("H", CONVK * K / 2)]
        c.append(("H", HOSTQ["tail"] * Q))
        ch.append(c)
    t = {"H": 0.0, "D": 0.0}; idx = [0] * len(ch); ready = [0.0] * len(ch)
    while any(idx[g] < len(ch[g]) for g in range(len(ch))):
        best = None
        for g in range(len(ch)):
            if idx[g] >= len(ch[g]):
                continue
            r, d = ch[g][idx[g]]; start = max(t[r], ready[g]); key = (start, ready[g], g)
            if best is None or key < best[0]:
                best = (key, g, r, d, start)
        _, g, r, d, start = best; t[r] = ready[g] = start + d; idx[g] += 1
    return max(ready)


def plan_groups(shapes, ng, ladder):
    """ng groups of whole contiguous batches; split points by the model wall; a group over the largest bucket is chunked. -> [(idx, K, Q)]"""
    nb = len(shapes); Qs = [batch_q(s) for s in shapes]; top = qcap(ladder[-1])

    def build(cuts):
        bounds = [0] + list(cuts) + [nb]; out = []
        for a, b in zip(bounds, bounds[1:]):
            cur, q = [], 0
            for i in range(a, b):
                if cur and q + Qs[i] > top:
                    out.append(cur); cur, q = [], 0
                cur.append(i); q += Qs[i]
            out.append(cur)
        res = []
        for g in out:
            q = sum(Qs[i] for i in g); K = next((K for K in ladder if qcap(K) >= q), None)
            if K is None:
                raise ValueError("batch too large")
            res.append((g, K, q))
        return res
    ng = max(1, min(ng, nb))
    if ng == 1:
        return build([])
    if nb > GREEDY_NB:           # cut where the running sum of Q passes k / ng of the total
        tot, cuts, run = sum(Qs), [], 0
        for i, q in enumerate(Qs[:-1]):
            run += q
            if run >= tot * (len(cuts) + 1) / ng and len(cuts) < ng - 1:
                cuts.append(i + 1)
        return build(cuts)
    return min((build(c) for c in itertools.combinations(range(1, nb), ng - 1)), key=model_wall)


def ngroups(Q): return 3 if Q >= NG3 else 2


class Conv:
    """pack / unpack between f32 NCHW batches and the device layout (runtime/ocr_pack.c)."""

    def __init__(self, path):
        L = C.CDLL(path)
        L.o3d_pack.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_long, C.c_void_p, C.c_int, C.c_int]
        L.o3d_unpack.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_long, C.c_void_p, C.c_int]
        self.L = L

    @staticmethod
    def _args(bs):
        nb = len(bs)
        return nb, (C.c_void_p * nb)(*[b.ctypes.data for b in bs]), (C.c_int * nb)(*[b.shape[0] for b in bs]), (C.c_int * nb)(*[b.shape[2] * b.shape[3] for b in bs])

    def pack(self, bs, dst, ps, H, nthr=PACKT):
        nb, p, n, hw = self._args(bs)
        if self.L.o3d_pack(nb, p, n, hw, bs[0].shape[1], ps, H * W * ps, dst.ctypes.data, nthr, 1) != 0:
            raise RuntimeError("pack failed")

    def unpack(self, bs, src, ps, H, nthr=PACKT):
        nb, p, n, hw = self._args(bs)
        if self.L.o3d_unpack(nb, p, n, hw, bs[0].shape[1], ps, H * W * ps, src.ctypes.data, nthr) != 0:
            raise RuntimeError("unpack failed")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class _Design:
    def __init__(self, d): self.__dict__.update(d)


class NpuOcr:
    """adir: the artifact directory. verify=True checks the sha256 of every file against the manifest first (the directory
    holds a shared library that is loaded into this process). Needs pyxrt and an XDNA1 NPU."""

    def __init__(self, adir, threads=None, timeout_ms=4000, verify=True, slots=2):
        import onnxruntime as ort
        import pyxrt as x
        self.adir, self.ms = adir, int(timeout_ms)
        self.m = m = json.load(open(os.path.join(adir, "manifest.json")))
        self.ladder = m["ladder"]; self.designs = {(d["shape"], d["K"]): _Design(d) for d in m["designs"]}
        if verify:
            bad = [f for f, h in m["files"].items() if sha256(os.path.join(adir, f)) != h]
            if bad:
                raise ValueError("artifact files differ from the manifest: %s" % bad[:3])
        self.check_designs()
        threads = int(threads or min(8, os.cpu_count() or 1))
        o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1; o.log_severity_level = 3
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        o.enable_cpu_mem_arena = False; o.enable_mem_pattern = False       # measured: host memory 3.4 GB -> 1.0 GB with the ORT arena off
        names = ["stem", "tail"] + [f"D{j + 1}" for j in range(13)]
        self.sess = {n: ort.InferenceSession(f"{adir}/parts/{n}.onnx", o, providers=["CPUExecutionProvider"]) for n in names}
        self.conv = Conv(os.path.join(adir, m["conv"]))
        self.x, self.dev_lock, self.pool, self._pool, self.stats = x, threading.Lock(), ThreadPoolExecutor(3), {}, {}
        self.dev = x.device(0)
        self.xb = x.xclbin(os.path.join(adir, m["xclbin"])); self.dev.register_xclbin(self.xb)
        self.ctx = x.hw_context(self.dev, self.xb.get_uuid()); self.k = x.kernel(self.ctx, self.xb.get_kernels()[0].get_name())
        self.OK = x.ert_cmd_state.ERT_CMD_STATE_COMPLETED
        self.TO, self.FR = x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, x.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE
        w = np.memmap(os.path.join(adir, m["weights"]), np.uint8, "r"); self.designs_dev = {}
        for key, d in self.designs.items():
            a = np.fromfile(os.path.join(adir, d.insts), np.uint32)
            b = x.bo(self.dev, a.nbytes, x.bo.cacheable, self.k.group_id(1)); b.write(a.tobytes(), 0); b.sync(self.TO)
            bw = {}
            for j, off in d.seg_w.items():
                bo = x.bo(self.dev, int(d.w_size), x.bo.host_only, self.k.group_id(4))
                np.frombuffer(bo.map(), np.uint8, count=int(d.w_size))[:] = w[off:off + d.w_size]
                bo.sync(self.TO); bw[int(j)] = bo
            self.designs_dev[key] = ((b, int(a.size)), bw)
        del w
        self.arena, self.free, self.dead = [], queue.Queue(), None      # dead: why the device is not used any more (sticky)
        self.ensure_slots(slots)

    def check_designs(self):
        """the pack library trusts these numbers (aligned stream stores, buffer bounds): refuse a manifest that does not fit"""
        for sh in COUT:
            for K in self.ladder:
                if (sh, K) not in self.designs:
                    raise ValueError(f"manifest has no design {sh} K={K}")
        for d in self.designs.values():
            if d.cap != d.H * W:
                raise ValueError(f"{d.name}: cap {d.cap} != {d.H * W}")
            for r, c, ps in ((d.x, CIN[d.shape], d.px), (d.y, COUT[d.shape], d.py)):
                if r["off"] % 64 or r["bytes"] < -(-c // ps) * d.H * W * ps * 2:
                    raise ValueError(f"{d.name}: bad buffer region {r}")

    def ensure_slots(self, n):
        """one (x, y) buffer pair (258 MB pinned) per group thread that runs at the same time; never more than MAX_SLOTS"""
        a = self.m["arena"]
        while len(self.arena) < min(n, MAX_SLOTS):
            x = self.x; ba = x.bo(self.dev, a["a"], x.bo.host_only, self.k.group_id(3)); by = x.bo(self.dev, a["y"], x.bo.host_only, self.k.group_id(5))
            ma, my = np.frombuffer(ba.map(), np.uint8, count=a["a"]), np.frombuffer(by.map(), np.uint8, count=a["y"]); ma[:] = 0; my[:] = 0
            ba.sync(self.TO); by.sync(self.TO); assert ma.ctypes.data % 64 == 0 and my.ctypes.data % 64 == 0
            self.arena.append((ba, by, ma, my)); self.free.put(len(self.arena) - 1)

    def _run1(self, n, x):
        s = self.sess[n]; return s.run([s.get_outputs()[0].name], {s.get_inputs()[0].name: x})[0]

    def _launch(self, d, key, j, slot):
        """sync the x region, run the design, sync the y region (under dev_lock). -> device seconds. Any failure after the first
        device call is a Hang and latches self.dead: no other group and no later page touches the device then."""
        ba, by, ma, my = self.arena[slot]; ins, bw = self.designs_dev[key]
        with self.dev_lock:
            if self.dead:
                raise Hang(self.dead)
            t = time.perf_counter()
            try:
                ba.sync(self.TO, d.x["bytes"], d.x["off"])
                t = time.perf_counter(); r = self.k(3, ins[0], ins[1], ba, bw[j], by)
                try:
                    st = r.wait(self.ms)
                except RuntimeError as e:
                    raise Hang(f"wait failed after {time.perf_counter() - t:.2f} s: {e}") from e
                dt = time.perf_counter() - t
                if st != self.OK:
                    raise Hang(f"run state {st} after {dt:.2f} s")
                by.sync(self.FR, d.y["bytes"], d.y["off"])
            except Hang as e:
                self.dead = str(e); raise
            except Exception as e:
                self.dead = f"{type(e).__name__} after {time.perf_counter() - t:.2f} s: {e}"; raise Hang(self.dead) from e
        return dt

    def _seg(self, slot, j, K, Xs, outs, acc):
        sh = SEGSHAPE[j]; d = self.designs[(sh, K)]
        if sum(b.shape[0] * b.shape[2] * b.shape[3] for b in Xs) > d.cap:
            raise ValueError("batch too large")
        t0 = time.perf_counter(); ba, by, ma, my = self.arena[slot]
        self.conv.pack(Xs, ma[d.x["off"]:], d.px, d.H); t1 = time.perf_counter()
        acc["dev"] += self._launch(d, (sh, K), j, slot); t2 = time.perf_counter()
        self.conv.unpack(outs, my[d.y["off"]:], d.py, d.H); t3 = time.perf_counter()
        acc["conv"] += (t1 - t0) + (t3 - t2); acc["launch"] += 1

    def _buf(self, slot, par, i, shape):
        n = int(np.prod(shape)); k = (slot, par, i); b = self._pool.get(k)
        if b is None or b.size < n:
            b = self._pool[k] = np.empty(n, np.float32)
        return b[:n].reshape(shape)

    def _group(self, slot, idx, K, page, res, acc):
        cur = [self._run1("stem", page[i]) for i in idx]
        for j in range(13):
            Xs = [self._run1(f"D{j + 1}", c) for c in cur]; cout = COUT[SEGSHAPE[j]]
            outs = [self._buf(slot, j & 1, b, (x.shape[0], cout, x.shape[2], x.shape[3])) for b, x in enumerate(Xs)]
            self._seg(slot, j, K, Xs, outs, acc); cur = outs
        for b, i in enumerate(idx):
            o = self._run1("tail", cur[b]); res[i] = (o.argmax(-1).astype(np.uint16), o.max(-1).astype(np.float16))

    def _task(self, idx, K, page, res, acc):
        slot = self.free.get()
        try:
            self._group(slot, idx, K, page, res, acc)
        finally:
            self.free.put(slot)

    def rec(self, page, ng=None):
        """page: list of f32 batches [N, 3, 48, W] (see fits()) -> [(idx uint16 [N, T], prob float16 [N, T])]. Raises Hang; after a
        Hang every later call raises it at once without touching the device."""
        if self.dead:
            raise Hang(self.dead)
        shapes = [list(b.shape) for b in page]; Q = sum(batch_q(s) for s in shapes)
        gs = plan_groups(shapes, ng or ngroups(Q), self.ladder)
        self.ensure_slots(len(gs))
        res = [None] * len(page); accs = [dict(conv=0.0, dev=0.0, launch=0) for _ in gs]
        fs = [self.pool.submit(self._task, idx, K, page, res, accs[n]) for n, (idx, K, q) in enumerate(gs)]
        errs = []
        for f in fs:
            try:
                f.result()
            except BaseException as e:
                if not isinstance(e, CancelledError):
                    errs.append(e)
                for g in fs:
                    g.cancel()                   # groups that did not start yet never start
        if errs:
            raise next((e for e in errs if isinstance(e, Hang)), errs[0])
        self.stats["last"] = dict(Q=Q, groups=len(gs), dev_ms=1e3 * sum(a["dev"] for a in accs), conv_ms=1e3 * sum(a["conv"] for a in accs),
                                  launches=sum(a["launch"] for a in accs))
        return res

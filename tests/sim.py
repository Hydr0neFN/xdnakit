# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Functional simulator of a Design: locks, DMA chains, broadcast streams, shim transfers and the conv core.

It runs on the CPU and finds wrong strides, races and deadlocks before a design touches the NPU (a hung design can
take the device down until a reboot). Agents run in a random order, so different seeds try different interleavings.
It does not model timing, packet headers or BD hardware limits.
"""
import numpy as np
from design import tile as T
from design.reference import requant


def order(off, length, dims):
    """Byte offsets of a transfer, in stream order."""
    if not dims: return np.arange(off, off + length)
    idx = np.array([off])
    for n, s in dims: idx = (idx[:, None] + np.arange(n) * s).reshape(-1)
    return idx


class Chan:
    """A DMA channel: a list of (acquire, buffer, index order, release); loops for ever unless it is a shim channel."""

    def __init__(self, sim, items, loop): self.sim, self.items, self.loop, self.i, self.cur, self.pos = sim, items, loop, 0, None, 0

    def ready(self):
        if self.cur: return True
        if self.i >= len(self.items): return False
        acq, buf, idx, rel = self.items[self.i]
        if acq:
            if self.sim.locks[acq[0]] < acq[1]: return False
            self.sim.locks[acq[0]] -= acq[1]
        self.cur, self.pos = (buf, idx() if callable(idx) else idx, rel), 0
        return True

    def left(self): return len(self.cur[1]) - self.pos

    def advance(self, n):
        self.pos += n
        if self.pos == len(self.cur[1]):
            if self.cur[2]: self.sim.locks[self.cur[2][0]] += self.cur[2][1]
            self.cur = None; self.i += 1
            if self.loop: self.i %= len(self.items)


def unpack_w(b):
    return np.moveaxis(b.reshape(T.N // 16, T.K // 8, 2, 8, 8), (0, 2, 4, 1, 3), (0, 1, 2, 3, 4)).reshape(T.N, T.K).astype(np.int64)


class Core:
    """Reference model of the core program (kernels/aie2/conv_i8.cc)."""

    def __init__(self, sim, t): self.sim, self.t, self.n, self.o, self.state = sim, t, 0, 0, 0

    def take(self, name):
        n = f"{name}_{self.t}"
        if self.sim.locks[n] < 1: return False
        self.sim.locks[n] -= 1
        return True

    def give(self, name): self.sim.locks[f"{name}_{self.t}"] += 1

    def step(self):
        b, t, i = self.sim.bufs, self.t, self.n % 2
        if self.state == 0 and self.take("ac"): self.state = 1
        elif self.state == 1 and self.take("wc"): self.state = 2
        elif self.state == 2:
            W = b[f"w{i}_{t}"]; self.p = p = np.frombuffer(W[T.K * T.N:].tobytes(), T.PARAMS)[0]
            self.A = A = b[f"a{i}_{t}"].reshape(T.K // 8, T.M, 8).transpose(1, 0, 2).reshape(T.M, T.K)
            if p["flags"] & T.F_BF16:                               # kernels/aie2/conv_bf16.h, fp32 sums
                f, self.half = p["flags"], 0; Af = T.bf16_float(np.ascontiguousarray(A).view(np.uint16))
                if f & T.F_CAST: self.S = A[:, 8 * p["res_block"]:][:, :T.N].astype(np.float32)
                elif f & T.F_MAXP: self.S = Af.copy() if f & T.F_FIRST else np.maximum(self.S, Af)   # Ph2a bf16 max pooling
                elif f & (T.F_FIRST | T.F_MAC):
                    y = (Af.astype(np.float64) @ T.unpack_w_bf16(W[:T.K * T.N]).T.astype(np.float64)).astype(np.float32)
                    self.S = y + (p["bias"].view(np.float32) if f & T.F_FIRST else self.S)
                self.state = 3 if f & T.F_LAST else 4
                return True
            if p["flags"] & (T.F_FIRST | T.F_MAC):
                k = p["kb"] * 8; y = A[:, :k].astype(np.int64) @ unpack_w(W[:T.K * T.N])[:, :k].T
                self.S = y + (p["bias"] if p["flags"] & T.F_FIRST else self.S)
                assert np.abs(self.S).max() < 2 ** 31
            self.state = 3 if p["flags"] & T.F_LAST else 4
        elif self.state == 3 and self.p["flags"] & T.F_BF16 and self.take("op"):   # two tiles: pixels 0-31, 32-63
            f = self.p["flags"]; y = self.S.astype(np.float64)
            if f & T.F_RES: y = y + T.bf16_float(np.ascontiguousarray(self.A).view(np.uint16))
            if f & T.F_RELU: y = np.maximum(y, 0)
            rows = T.bf16_bits(y.astype(np.float32)).view(np.int8).reshape(T.M, 2 * T.N)[32 * self.half:32 * self.half + 32]
            b[f"o{self.o}_{t}"][:] = rows.reshape(T.M, T.N // 8, 8).transpose(1, 0, 2).reshape(-1)
            self.o ^= 1; self.give("oc"); self.half += 1; self.state = 3 if self.half < 2 else 4
        elif self.state == 3 and self.take("op"):
            p, f = self.p, self.p["flags"]; r = self.A[:, p["res_block"] * 8:][:, :T.N] if f & T.F_RES else None
            y = requant(self.S, p["rq"], p["mult"], p["shift"], r, p["res_mult"], bool(f & T.F_RELU), p["pre"])
            b[f"o{self.o}_{t}"][:] = y.reshape(T.M, T.N // 8, 8).transpose(1, 0, 2).reshape(-1)
            self.o ^= 1; self.give("oc"); self.state = 4
        elif self.state == 4: self.give("ap"); self.give("wp"); self.n += 1; self.state = 0
        else: return False
        return True


class Sim:
    def __init__(self, d, args, seed=0):
        self.d, self.locks, self.rng = d, dict(d.locks), np.random.default_rng(seed)
        self.bufs = {n: self.rng.integers(-128, 128, s, np.int8) for n, (s, _) in d.bufs.items()}; self.bufs.update(args)
        self.ch = {}
        for (t, dr, c), bds in d.chans.items():
            self.ch[t, dr, c] = Chan(self, [(b.acq, b.buf, order(b.off, b.len, b.dims), b.rel) for b in bds], True)
        for sym, key in d.shims.items():
            its = [(None, a, order(off, int(np.prod(sz)), list(zip(sz, st))), None) for a, s, _, off, sz, st, _ in d.seq[1] if s == sym] \
                if d.seq else []
            self.ch[key] = Chan(self, its, False)
        self.links = {}
        for a, b in d.flows: self.links.setdefault(self.key(a, "MM2S"), []).append(self.key(b, "S2MM"))
        self.cores = [Core(self, t) for t in d.cores]

    @staticmethod
    def key(end, dr): return (end[0], dr, end[1])

    def move(self, src, dsts):
        if src not in self.ch or any(k not in self.ch for k in dsts): return False
        s, ds = self.ch[src], [self.ch[k] for k in dsts]
        if not s.ready() or not all([x.ready() for x in ds]): return False
        n = min([s.left()] + [x.left() for x in ds]); n = min(n, int(self.rng.choice((64, 1024, 1 << 30)))) & ~3
        if any(x.cur[1].max() >= len(self.bufs[x.cur[0]]) for x in [s] + ds): raise RuntimeError(f"{src}: access past the buffer end")
        data = self.bufs[s.cur[0]][s.cur[1][s.pos:s.pos + n]]
        for x in ds: self.bufs[x.cur[0]][x.cur[1][x.pos:x.pos + n]] = data
        for x in [s] + ds: x.advance(n)
        return True

    def run(self):
        if getattr(self.d, "rt", None): return self.run_rt()
        acts = [lambda a=a, b=b: self.move(a, b) for a, b in self.links.items()] + [c.step for c in self.cores]
        shim = [self.ch[k] for k in self.d.shims.values()]
        while any(c.i < len(c.items) for c in shim):
            hit = False
            for i in self.rng.permutation(len(acts)): hit |= acts[i]()
            if not hit: raise RuntimeError("deadlock; locks " + str({k: v for k, v in self.locks.items() if v}))
        while any([c.step() for c in self.cores]): pass
        if self.locks != self.d.locks: raise RuntimeError("locks are not back at their start values: a second run would fail")

    def run_rt(self):
        """design/rt.py: per pass set the memory-tile locks, run its tasks and shim transfers until every output transfer
        is done (the waits), then check that every memory-tile task has ended (the next pass reuses its BDs)."""
        acts = [lambda a=a, b=b: self.move(a, b) for a, b in self.links.items()] + [c.step for c in self.cores]
        for ph in self.d.rt:
            self.locks.update(ph["locks"]); mem = []
            for key in [k for k in self.ch if k[0].startswith("m")]: del self.ch[key]
            for (tile, dr, ch), ts in ph["tasks"].items():
                c, its = tile[1:], []
                for chain, rep in ts:
                    for e in range(rep + 1):
                        for b in chain:
                            base = b.off + (e % b.it[0]) * b.it[1] if b.it else b.off
                            its.append(((f"{b.acq[0]}_{c}", b.acq[1]) if b.acq else None, f"L2_{c}", lambda o=base, b=b: order(o, b.len, b.dims),
                                        (f"{b.rel[0]}_{c}", b.rel[1])))
                self.ch[tile, dr, ch] = Chan(self, its, False); mem.append(self.ch[tile, dr, ch])
            shim = {}
            for a, sym, off, sz, st in ph["xfers"]:
                shim.setdefault(sym, []).append((None, a, order(off, int(np.prod(sz)), list(zip(sz, st))), None))
            for sym, key in self.d.shims.items(): self.ch[key] = Chan(self, shim.get(sym, []), False)
            outs = [self.ch[self.d.shims[s]] for s in set(ph["waits"])]
            assert len(ph["waits"]) == sum(len(shim[s]) for s in set(ph["waits"])), "one wait per S2MM transfer"
            while any(c.i < len(c.items) for c in outs):
                hit = False
                for i in self.rng.permutation(len(acts)): hit |= acts[i]()
                if not hit: raise RuntimeError(f"{ph['name']}: deadlock; locks " + str({k: v for k, v in self.locks.items() if v}))
            for _ in range(50):
                for i in self.rng.permutation(len(acts)): acts[i]()
            left = [k for k, c in self.ch.items() if c in mem + [self.ch[k] for k in self.d.shims.values()] and (c.cur or c.i < len(c.items))]
            if left: raise RuntimeError(f"{ph['name']}: tasks still running after the waits: {left}")
        while any([c.step() for c in self.cores]): pass
        rt_set = {k for ph in self.d.rt for k in ph["locks"]}       # set by the sequence at the start of every pass
        bad = {k: v for k, v in self.locks.items() if k not in rt_set and v != self.d.locks[k]}
        if bad: raise RuntimeError(f"core locks are not back at their start values: {bad}")

# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Small text emitter for aie-dialect MLIR: tiles, locks, buffers, DMA chains, shim transfers."""
from devices import npu1 as hw
from design import toolchain

ACQ = "AcquireGreaterEqual"


def mem(n, t="i8"): return f"memref<{n}x{t}>"


class BD:
    """One buffer descriptor: wait for acq = (lock, n), move `length` elements, then rel = (lock, n)."""

    def __init__(self, acq, buf, size, off, length, dims, rel, ty="i8"):
        self.acq, self.buf, self.size, self.off, self.len, self.rel, self.ty = acq, buf, size, off, length, rel, ty
        self.dims = [d for d in dims or [] if d[0] > 1]
        n = 1
        for s, _ in self.dims: n *= s
        assert not self.dims or n == length, (self.dims, length)
        for v in (acq[1], rel[1]): assert 0 < v <= hw.LOCK_MAX, (buf, v)
        for i, (n, _) in enumerate(self.dims):                 # the innermost size counts 32-bit words
            assert (n // 4 if i == len(self.dims) - 1 else n) <= hw.DMA_MAX_WRAP, (buf, self.dims)


class Design:
    def __init__(self, device=hw.NAME):
        self.head = ["module {", f"  aie.device({device}) {{"]; self.fns, self.L, self.bds = [], [], {}
        self.locks, self.bufs, self.flows, self.chans, self.shims, self.cores, self.seq = {}, {}, [], {}, {}, [], None  # for tests/sim.py

    def a(self, s): self.L.append("    " + s)

    def fn(self, name, args, ret="", obj="k.o"):
        self.fns.append(f'    func.func private @{name}({", ".join(args)}){" -> " + ret if ret else ""} attributes {{link_with = "{obj}"}}')

    def tile(self, n, c, r): self.a(f"%{n} = aie.tile({c}, {r})")

    def lock(self, n, t, v):
        self.locks[n] = v; self.a(f'%{n} = aie.lock(%{t}) {{init = {v} : i32, sym_name = "{n}"}}')

    def lock_id(self, n, t, i, v):
        """A lock with a fixed id (runtime-written BDs name locks by id)."""
        self.locks[n] = v; self.a(f'%{n} = aie.lock(%{t}, {i}) {{init = {v} : i32, sym_name = "{n}"}}')

    def buf(self, n, t, size, ty="i8", addr=None):
        self.bufs[n] = (size, ty); at = f"address = {addr} : i32, " if addr is not None else ""
        self.a(f'%{n} = aie.buffer(%{t}) {{{at}sym_name = "{n}"}} : {mem(size, ty)}')

    def flow(self, a, i, b, j):
        self.flows.append(((a, i), (b, j))); self.a(f"aie.flow(%{a}, DMA : {i}, %{b}, DMA : {j})")

    def shim(self, n, t, d, c):
        self.shims[n] = (t, d, c); self.a(f"aie.shim_dma_allocation @{n} (%{t}, {d}, {c})")

    def dma(self, kind, tile, chans):
        """kind: memtile_dma | mem. chans: [(dir, channel, [BD, ...])], each chain loops for ever."""
        lim = hw.MEM_DMA_DIMS if kind == "memtile_dma" else hw.CORE_DMA_DIMS
        if kind == "memtile_dma":
            use = [sum(len(b) for _, c, b in chans if c % 2 == p) for p in (0, 1)]; self.bds[tile] = use
            assert max(use) <= hw.MEM_BDS_PER_PARITY, f"{tile}: BDs per channel parity {use}"
        L = [f"%{tile}_dma = aie.{kind}(%{tile}) {{"]
        for i, (d, c, bds) in enumerate(chans):
            nxt = f"^s{i + 1}" if i + 1 < len(chans) else "^end"
            if i: L.append(f"^s{i}:")
            self.chans[tile, d, c] = bds
            L.append(f"  %{tile}_{i} = aie.dma_start({d}, {c}, ^c{i}_0, {nxt})")
            for j, b in enumerate(bds):
                assert len(b.dims) <= lim, (tile, b.buf, b.dims)
                (pa, va), (pr, vr) = toolchain.lock_value(b.acq[1]), toolchain.lock_value(b.rel[1])
                L += [f"^c{i}_{j}:", *("  " + x for x in pa + pr), f"  aie.use_lock(%{b.acq[0]}, {ACQ}, {va})",
                      "  " + toolchain.dma_bd(b.buf, mem(b.size, b.ty), b.off, b.len, b.dims),
                      f"  aie.use_lock(%{b.rel[0]}, Release, {vr})", f"  aie.next_bd ^c{i}_{(j + 1) % len(bds)}"]
        self.L += ["    " + x for x in L + ["^end:", "  aie.end", "}"]]

    def core(self, tile, body, stack):
        self.cores.append(tile)
        self.L += ["    " + x for x in [f"%{tile}_core = aie.core(%{tile}) {{"] + ["  " + b for b in body] +
                   ["  aie.end", f"}} {{stack_size = {stack} : i32}}"]]

    def sequence(self, args, xfers, waits, pre=(), check_waits=True):
        """args: {name: bytes}. xfers: (arg, shim symbol, bd id, offset, sizes[4], strides[4], token).
        pre: register writes (column, row, address, value, mask) before the transfers.
        The npu1 lowering gives every shim S2MM transfer a completion token, whatever `token` says. Each token needs its
        own dma_wait. With fewer waits the first run looks right, the next writes nothing and a later one hangs (docs/dma-rules.md)."""
        for sym in {x[1] for x in xfers if self.shims[x[1]][1] == "S2MM"}:
            n, w = sum(x[1] == sym for x in xfers), waits.count(sym)
            if check_waits and n != w: raise ValueError(f"{sym}: {n} S2MM transfers but {w} waits")
        xfers = [x[:6] + (x[6] or self.shims[x[1]][1] == "S2MM",) for x in xfers]
        self.seq = (args, xfers, waits)
        self.a("aie.runtime_sequence(" + ", ".join(f"%{n} : {mem(b)}" for n, b in args.items()) + ") {")
        for c, r, ad, v, mk in pre:
            if toolchain.NPU_OPS_SSA:
                for x in toolchain.maskwrite32(ad, v, mk, c, r): self.a("  " + x)
            else: self.a(f"  aiex.npu.maskwrite32 {{address = {ad:#x} : ui32, column = {c} : i32, row = {r} : i32, value = {v:#x} : ui32, mask = {mk:#x} : ui32}}")
        for arg, sym, i, off, sz, st, tok in xfers:
            assert sz[-1] % 4 == 0 and off % 4 == 0
            self.a(f"  aiex.npu.dma_memcpy_nd(%{arg}[0, 0, 0, {off}][{', '.join(map(str, sz))}][{', '.join(map(str, st))}]) "
                   f"{{id = {i} : i64, metadata = @{sym}{', issue_token = true' if tok else ''}}} : {mem(args[arg])}")
        for w in waits: self.a(f"  aiex.npu.dma_wait {{symbol = @{w}}}")
        self.a("}")

    def text(self): return "\n".join(self.head + self.fns + self.L + ["  }", "}", ""])

# SPDX-License-Identifier: Apache-2.0
"""The int8 conv core as MLIR, and a one-core design that streams test tiles through it."""
from devices import npu1 as hw
from design import toolchain
from design.mlir import ACQ, BD, Design, mem
from design.tile import A_BYTES, F_BENCH, F_BF16, F_LAST, K, L1_MAP, M, N, OUT_BYTES, STACK, SUM_BYTES, W_BYTES

TY = dict(A=mem(A_BYTES), W=mem(W_BYTES), S=mem(SUM_BYTES // 4, "i32"), O=mem(OUT_BYTES))


def add_fns(d, p="conv_", obj="k.o"):
    d.fn(p + "k1", (TY["A"], TY["W"], TY["S"]), obj=obj); d.fn(p + "k2", TY.values(), obj=obj); d.fn(p + "k2h", TY.values(), obj=obj); d.fn(p + "flags", (TY["W"],), "i32", obj=obj)


def add_core(d, t, bench=False, p="conv_", lin=False):
    """Core tile `t`: two input DMAs (A blocked to [K/8][M][8], W linear), one output DMA (rows [M][N]), the step loop.

    The program has no layer constants: each W tile carries its flags (design/tile.py).
    """
    for n, size in (("a", A_BYTES), ("w", W_BYTES), ("o", OUT_BYTES)):
        for i in (0, 1): d.buf(f"{n}{i}_{t}", t, size, addr=L1_MAP[f"{n}{i}"][0])
        d.lock(f"{n}p_{t}", t, 2); d.lock(f"{n}c_{t}", t, 0)
    d.buf(f"s_{t}", t, SUM_BYTES // 4, "i32", L1_MAP["s"][0])
    blk = [(M, 8), (K // 8, M * 8), (8, 1)]; rows = [(M, 8), (N // 8, M * 8), (8, 1)]
    if lin: blk = rows = None                                 # T0c row cores: stream order = L1 order (no 8-byte-unit permutation)
    d.dma("mem", t, [("S2MM", 0, [BD((f"ap_{t}", 1), f"a{i}_{t}", A_BYTES, 0, A_BYTES, blk, (f"ac_{t}", 1)) for i in (0, 1)]),
                     ("S2MM", 1, [BD((f"wp_{t}", 1), f"w{i}_{t}", W_BYTES, 0, W_BYTES, None, (f"wc_{t}", 1)) for i in (0, 1)]),
                     ("MM2S", 0, [BD((f"oc_{t}", 1), f"o{i}_{t}", OUT_BYTES, 0, OUT_BYTES, rows, (f"op_{t}", 1)) for i in (0, 1)])])
    A, W, S, O = TY.values()
    call = lambda f, i, o: f"func.call @{f}(%a{i}_{t}, %w{i}_{t}, %s_{t}, %o{o}_{t}) : ({A}, {W}, {S}, {O}) -> ()"

    def emit(i, o):
        if not bench: return [call(p + "k2", i, o)]
        return [f"%b{i}{o} = arith.andi %f{i}, %cb : i32", f"%h{i}{o} = arith.cmpi ne, %b{i}{o}, %z : i32", f"scf.if %h{i}{o} {{",
                "  " + call("conv_bench", i, o), "} else {", "  " + call(p + "k2", i, o), "}"]

    one = "%lk1" if toolchain.LOCK_VALUE_SSA else "1"              # lock value operand (mlir-aie 1.5.0: SSA)
    B = ["%lk1 = arith.constant 1 : i32"] * toolchain.LOCK_VALUE_SSA + ["%c0 = arith.constant 0 : index", "%c1 = arith.constant 1 : index", "%cmax = arith.constant 9223372036854775806 : index",
         "%z = arith.constant 0 : i32", f"%cl = arith.constant {F_LAST} : i32", f"%cb = arith.constant {F_BENCH} : i32", f"%cbf = arith.constant {F_BF16} : i32",
         "%one = arith.constant 1 : i32", "%r = scf.for %n = %c0 to %cmax step %c1 iter_args(%t0 = %z) -> (i32) {"]
    for i in (0, 1):                                          # %t = index of the next output buffer
        B += ["  " + x for x in [
            f"aie.use_lock(%ac_{t}, {ACQ}, {one})", f"aie.use_lock(%wc_{t}, {ACQ}, {one})",
            f"func.call @{p}k1(%a{i}_{t}, %w{i}_{t}, %s_{t}) : ({A}, {W}, {S}) -> ()",
            f"%f{i} = func.call @{p}flags(%w{i}_{t}) : ({W}) -> i32",
            f"%l{i} = arith.andi %f{i}, %cl : i32", f"%e{i} = arith.cmpi ne, %l{i}, %z : i32",
            f"%t{i + 1} = scf.if %e{i} -> (i32) {{",
            f"  aie.use_lock(%op_{t}, {ACQ}, {one})", f"  %q{i} = arith.cmpi eq, %t{i}, %z : i32", f"  scf.if %q{i} {{",
            *("    " + x for x in emit(i, 0)), "  } else {", *("    " + x for x in emit(i, 1)), "  }",
            f"  aie.use_lock(%oc_{t}, Release, {one})", f"  %x{i} = arith.xori %t{i}, %one : i32",
            # bf16 step (F_BF16): a second output tile (pixels 32..63) into the other buffer, by conv_k2h
            f"  %g{i} = arith.andi %f{i}, %cbf : i32", f"  %d{i} = arith.cmpi ne, %g{i}, %z : i32",
            f"  %y{i} = scf.if %d{i} -> (i32) {{",
            f"    aie.use_lock(%op_{t}, {ACQ}, {one})", f"    %u{i} = arith.cmpi eq, %x{i}, %z : i32", f"    scf.if %u{i} {{",
            "      " + call(p + "k2h", i, 0), "    } else {", "      " + call(p + "k2h", i, 1), "    }",
            f"    aie.use_lock(%oc_{t}, Release, {one})", f"    %v{i} = arith.xori %x{i}, %one : i32", f"    scf.yield %v{i} : i32",
            "  } else {", f"    scf.yield %x{i} : i32", "  }",
            f"  scf.yield %y{i} : i32",
            "} else {", f"  scf.yield %t{i} : i32", "}",
            f"aie.use_lock(%ap_{t}, Release, {one})", f"aie.use_lock(%wp_{t}, Release, {one})"]]
    d.core(t, B + ["  scf.yield %t2 : i32", "}"], STACK)


def one_core(steps, outs, bench=False, via_mem=False, row=0):
    """Shim -> one core -> shim. Streams `steps` (A, W) tile pairs and receives `outs` output tiles.

    The W tiles of one run must hold exactly `outs` F_LAST flags, else the output DMA never completes (a hang).
    bench=True adds conv_bench (core timer reads, needs conv_bench.cc). Not for hardware: its first run hung.
    Hardware timing uses host wall time over many runs (tests/npu.py).
    """
    d = Design(hw.NAME + "_1col"); add_fns(d, bench)
    d.tile("sh", 0, hw.ROW_SHIM); d.tile("t", 0, hw.ROW_CORE0 + row)
    if via_mem:                                               # shim -> memtile -> core -> memtile -> shim, linear ping-pong
        d.tile("m", 0, hw.ROW_MEM); ch = []
        for k, (n, size) in enumerate((("a", A_BYTES), ("w", W_BYTES), ("o", OUT_BYTES))):
            for i in (0, 1): d.buf(f"m{n}{i}", "m", size)
            d.lock(f"m{n}p", "m", 2); d.lock(f"m{n}c", "m", 0)
            ch.append(("S2MM", k, [BD((f"m{n}p", 1), f"m{n}{i}", size, 0, size, None, (f"m{n}c", 1)) for i in (0, 1)]))
            ch.append(("MM2S", k, [BD((f"m{n}c", 1), f"m{n}{i}", size, 0, size, None, (f"m{n}p", 1)) for i in (0, 1)]))
        d.dma("memtile_dma", "m", ch)
        for k in (0, 1): d.flow("sh", k, "m", k); d.flow("m", k, "t", k)
        d.flow("t", 0, "m", 2); d.flow("m", 2, "sh", 0)
    else:
        d.flow("sh", 0, "t", 0); d.flow("sh", 1, "t", 1); d.flow("t", 0, "sh", 0)
    add_core(d, "t", bench)
    for n, dr, c in (("A", "MM2S", 0), ("W", "MM2S", 1), ("O", "S2MM", 0)): d.shim(n, "sh", dr, c)
    sz = {"x": steps * A_BYTES, "w": steps * W_BYTES, "y": outs * OUT_BYTES}
    lin = lambda a, s, i, tok: (a, s, i, 0, (1, 1, 1, sz[a]), (0, 0, 0, 1), tok)
    bus = [(0, hw.ROW_CORE0, hw.CORE_PROCESSOR_BUS, 1, 1)] if bench else []   # conv_bench reads the timer
    d.sequence(sz, [lin("y", "O", 0, True), lin("w", "W", 1, False), lin("x", "A", 2, False)], ["O"], bus)
    return d

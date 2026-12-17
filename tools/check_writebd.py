#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Compare the memory-tile BDs that design/rt.py writes by hand (npu.writebd) with the ones the toolchain makes from the
same BDs written as aiex.dma_configure_task. Usage: check_writebd.py GRAPH [...]. Exit 1 on a difference.

Known toolchain fault (mlir-aie 1.3.4, AIEDMATasksToNPU.cpp): d2_size is taken from dims[2] of the MLIR list (the
innermost or the second size), not from the d2 dim. design/rt.py writes the real d2 count; this tool checks that.
"""
import os, re, subprocess, sys
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from design import graph as G          # noqa: E402
from design.rt import LOCKS, LOCK_ID, assign_bds, mem_tasks   # noqa: E402
from devices import npu1 as hw         # noqa: E402

OPT = "/opt/mlir-aie/ironenv/lib/python3.13/site-packages/mlir_aie/bin/aie-opt"


def probe(s):
    tasks, _ = mem_tasks(s); bds, _ = assign_bds(tasks)
    L = ["module {", "  aie.device(npu1) {", "    %s0 = aie.tile(0, 0)", "    %m0 = aie.tile(0, 1)",
         f'    %L2 = aie.buffer(%m0) {{address = 0 : i32, sym_name = "L2"}} : memref<{hw.L2_BYTES}xi8>']
    L += [f'    %{n} = aie.lock(%m0, {LOCK_ID[n]}) {{init = 0 : i32, sym_name = "{n}"}}' for n in LOCKS]
    L.append("    aie.runtime_sequence(%x : memref<16xi8>) {"); mine = {}; k = 0
    for (dr, ch), ts in bds.items():
        for ids, chain, rep in ts:
            L.append(f"      %t{k} = aiex.dma_configure_task(%m0, {dr}, {ch}) {{")
            for j, b in enumerate(chain):
                dims = list(b.dims)
                if b.it: inner = dims or [(b.len, 1)]; dims = [b.it] + [(1, 0)] * (3 - len(inner)) + inner
                dm = (", [" + ", ".join(f"<size = {n}, stride = {sd}>" for n, sd in dims) + "]") if dims else ""
                L += [f"        aie.use_lock(%{b.acq[0]}, AcquireGreaterEqual, {b.acq[1]})",
                      f"        aie.dma_bd(%L2 : memref<{hw.L2_BYTES}xi8>, {b.off}, {b.len}{dm}) {{bd_id = {ids[j]} : i32}}",
                      f"        aie.use_lock(%{b.rel[0]}, Release, {b.rel[1]})",
                      f"        aie.next_bd ^b{k}_{j + 1}" if j + 1 < len(chain) else "        aie.end"]
                if j + 1 < len(chain): L.append(f"      ^b{k}_{j + 1}:")
                f = b.fields(ids[j], ids[j + 1] if j + 1 < len(chain) else None); f["column"] = 0; mine[ids[j]] = (f, b)
            L += [f"      }} {{repeat_count = {rep} : i32}}", f"      aiex.dma_start_task(%t{k})"]; k += 1
    L += ["    }", "  }", "}"]
    return "\n".join(L), mine


def main():
    bad = 0
    for name in sys.argv[1:]:
        _, passes, _ = G.plan(G.load(name))
        for s in passes:
            txt, mine = probe(s); open("/tmp/wbd.mlir", "w").write(txt)
            r = subprocess.run([OPT, "--aie-dma-tasks-to-npu", "/tmp/wbd.mlir"], capture_output=True, text=True)
            if r.returncode: print(f"BAD {name}/{s.name}: aie-opt failed\n{r.stderr[:2000]}"); bad += 1; continue
            n = 0
            for m in re.finditer(r"aiex\.npu\.writebd \{([^}]*)\}", r.stdout):
                tc = {k: int(v) for k, v in re.findall(r"(\w+) = (-?\d+) : i32", m.group(1))}
                f, b = mine[tc["bd_id"]]; n += 1
                diff = {k: (f[k], tc[k]) for k in tc if f.get(k) != tc[k] and k != "d2_size"}
                d2 = len(b.dims) == 3 and f["d2_size"] != b.dims[0][0]
                if diff or d2: bad += 1; print(f"BAD {name}/{s.name} bd {tc['bd_id']}: mine/toolchain {diff} d2 {f['d2_size']} dims {b.dims}")
            masks = re.findall(r"maskwrite32 \{address = (\d+) : ui32, mask = (\d+) : ui32, value = (\d+)", r.stdout)
            for a, mk, v in masks:
                bd = ((int(a) & 0xFFFFF) - hw.MEM_BD_BASE - 4) // hw.MEM_BD_STRIDE
                if int(v) + hw.MEM_DMA_OWN_BASE // 4 != (hw.MEM_DMA_OWN_BASE + mine[bd][1].off) // 4 or int(mk) != hw.MEM_BD_ADDR_MASK: bad += 1; print(f"BAD base address bd {bd}")
            ok = n == len(mine) and len(masks) == n
            bad += not ok
            print(f"{'ok ' if ok else 'BAD'} {name}/{s.name}: {n} BDs compared, {len(masks)} base addresses")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

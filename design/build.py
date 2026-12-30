#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build designs to build/<name>/{final.xclbin,insts.bin}. Usage: build.py [--dry] [name ...] (default: all).
--dry plans each design and writes its MLIR text in memory only: no toolchain, no files."""
import os, sys, time, traceback
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT]
from design.conv import LAYERS, PROBES, empty_design, layer_design, small   # noqa: E402
from design.core import one_core                      # noqa: E402
from design.graph import design as graph_design       # noqa: E402
from design.rt import rt_probe                        # noqa: E402
from design import tile as T                          # noqa: E402
from devices import npu1 as hw                        # noqa: E402

CORE_STEPS, CORE_OUTS = 36, 12                        # stream length of the one-core test
# one-core timing streams (host wall time): 3 and 9 steps per output tile; "core" is the short 3-step stream
CORE_T = {"core_t3": (288, 96), "core_t9": (288, 32)}
DESIGNS = {"core": lambda: one_core(CORE_STEPS, CORE_OUTS)}
DESIGNS.update({n: (lambda so=so: one_core(*so)) for n, so in CORE_T.items()})
BENCH_DESIGNS = {"core_bench": lambda: one_core(CORE_STEPS, CORE_OUTS, True)}   # timer reads: not for hardware
for _s in LAYERS.values():
    DESIGNS[_s.name] = lambda s=_s: layer_design(s)
    DESIGNS[_s.name + "_small"] = lambda s=_s: layer_design(small(s))
# Data path regression tests (docs/dma-rules.md): one core through the memory tile, one core in the top row, then
# res3_3x3 on one column with one feature of the layer data path switched at a time.
CORE_PROBES = {"mt_pass": dict(via_mem=True), "core_r3": dict(row=3)}
# Stem max pooling on the conv core (design/pool.py): 12 output tiles of 6 steps, same one-core stream as "core".
CORE_MAXPOOL = (72, 12)
DESIGNS.update({n: (lambda kw=kw: one_core(CORE_STEPS, CORE_OUTS, **kw)) for n, kw in CORE_PROBES.items()})
DESIGNS["core_maxpool"] = lambda: one_core(*CORE_MAXPOOL)
DESIGNS.update({n: (lambda s=s: layer_design(s)) for n, s in PROBES.items()})
DESIGNS.update({f"empty{c}": (lambda c=c: empty_design(c)) for c in (1, hw.COLS)})
# Runtime-written memory-tile BDs, one feature at a time (docs/dma-rules.md): one core through the memory tile.
RT_PROBES = {"core_rtm_" + v.replace(",", "_"): v for v in ("plain", "base0", "setlock", "iter", "setlock,iter", "split2", "shim3", "task")}
DESIGNS.update({n: (lambda v=v: rt_probe(v)) for n, v in RT_PROBES.items()})
# Engine core (design/graph.py + design/rt.py): one run per graph of graphs/*.json, each also as a 1-column "_small" form.
GRAPHS = sorted(n[:-5] for n in os.listdir(f"{ROOT}/graphs") if n.endswith(".json"))
DESIGNS.update({n + x: (lambda n=n + x: graph_design(n)) for n in GRAPHS for x in ("_small", "", "_small_x2")})
# Ph1f timing variants (design/graph.py load): not in run_tests.sh, built on request (build.py <name>).
VARIANTS = {f"{g}{sm}__{v}" for g in ("res3_block", "rt_expand", "rt_reduce", "rt_3x3") for sm in ("", "_small")
            for v in ("j2", "o2", "j2_o2", "h16", "h48", "h16_j2_o2", "h48_j2_o2")} | {"res3_block_x2"} | \
    {"res3_block__j1", "rt_expand__j1", "res3_block_bf16__j1", "rt_3x3_bf16__j1"}            # Ph1g: J has 2 slots by default
VARIANT_DESIGNS = {n: (lambda n=n: graph_design(n)) for n in sorted(VARIANTS)}
# Ph2a: ResNet-50vd backbone forms (design/backbone.py). bbt160 = stem + pool + one block of stages 0 and 1 (random
# weights, in run_tests.sh); bb640__g<i>of<n> = the whole docling backbone in n runs (built on request).
DESIGNS.update({n: (lambda n=n: graph_design(n)) for n in ("bbt160_small", "bbt160", "bbt320", "bbt160h")})   # Ph2c: bbt320 has cpp 1, bbt160h hi/lo
BB_RUNS = int(os.environ.get("BB_RUNS", "8"))
VARIANT_DESIGNS.update({f"bb640__g{i}of{n}": (lambda i=i, n=n: graph_design(f"bb640__g{i}of{n}")) for n in (1, 2, 4, BB_RUNS) for i in range(n)})
# Ph3: dl = delta programming (design/rt.py block_design): memory-tile BDs and locks written only when they changed
VARIANT_DESIGNS.update({f"bb640__dl_g{i}of{n}": (lambda i=i, n=n: graph_design(f"bb640__dl_g{i}of{n}")) for n in (1, BB_RUNS) for i in range(n)})
# Ph3 retests on the dl form: hi/lo shortcut (bb640h) and weight halves on both shim channels (wc)
VARIANT_DESIGNS.update({f"{b}_g0of1": (lambda b=b: graph_design(f"{b}_g0of1")) for b in ("bb640h__dl", "bb640__dl_wc", "bb640h__dl_wc")})
# Ph2c: bb640x4 = the same backbone with every plane on all 4 columns (no Pass.cpl), for the timing comparison
VARIANT_DESIGNS.update({f"{b}__g{i}of8": (lambda i=i, b=b: graph_design(f"{b}__g{i}of8")) for i in range(8) for b in ("bb640x4", "bb640v", "bb640h", "bb640hw")})
VARIANT_DESIGNS.update({n: (lambda n=n: graph_design(n)) for n in ("bbt160hw_small", "bbt160hw", "bbt320hw")})   # Ph2c probe forms
VARIANT_DESIGNS.update({f"bb640h__pad100_g{i}of8": (lambda i=i: graph_design(f"bb640h__pad100_g{i}of8")) for i in range(8)})   # Ph2c insts cost


def build(name, dry=False):
    known = {**DESIGNS, **BENCH_DESIGNS, **VARIANT_DESIGNS}
    if dry: known[name]().text(); print(f"DRY {name} ok", flush=True); return
    t = time.time(); out = f"{ROOT}/{os.environ.get('BUILD', 'build')}/{name}"; work = out + "/work"; os.makedirs(work, exist_ok=True)
    for f in ("final.xclbin", "insts.bin"):
        if os.path.exists(f"{out}/{f}"): os.remove(f"{out}/{f}")
    d = known[name](); txt = d.text(); open(out + "/design.mlir", "w").write(txt)
    from aie.utils.compile.utils import compile_cxx_core_function, compile_mlir_module   # after planning: a bad graph fails first
    src = "conv_bench.cc" if name in BENCH_DESIGNS else "conv_i8.cc"
    compile_cxx_core_function(f"{ROOT}/kernels/{hw.ARCH}/{src}", hw.ARCH, work + "/k.o",
                              compile_args=[f"-DDIM_M={T.M}", f"-DDIM_K={T.K}", f"-DDIM_N={T.N}", f"-DTIMER_LOW={hw.TIMER_LOW}"])
    compile_mlir_module(txt, insts_path=out + "/insts.bin", xclbin_path=out + "/final.xclbin", work_dir=work, device=None)
    print(f"BUILD {name} ok {time.time() - t:.1f}s insts {os.path.getsize(out + '/insts.bin')} B", flush=True)


def main(argv):
    dry = "--dry" in argv; fail = 0; unknown = False
    for n in [a for a in argv if a != "--dry"] or list(DESIGNS):
        if n not in DESIGNS and n not in BENCH_DESIGNS and n not in VARIANT_DESIGNS:
            fail += 1; unknown = True; print(f"BUILD {n} FAILED: unknown design {n!r}", flush=True); continue
        try: build(n, dry)
        except Exception as e:  # noqa: BLE001
            fail += 1; traceback.print_exc(file=sys.stdout); print(f"BUILD {n} FAILED: {type(e).__name__}: {e}", flush=True)
    if unknown: print("Valid names: " + " ".join([*DESIGNS, *BENCH_DESIGNS, *VARIANT_DESIGNS]), flush=True)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

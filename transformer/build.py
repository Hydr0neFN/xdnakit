#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the 16-core reuse-GEMM xclbins for transformer workloads.

Run in the toolchain container:
    BUILD=build python3 transformer/build.py name... [--dry]   (no names = all)

Writes $BUILD/transformer_<name>/{final.xclbin,insts.bin,design.mlir}.
Kernels: kernels/aie2/transformer/gemm_tfm.cc (int8 K128 + bf16 K64 steps) and rowop_tfm.cc.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from devices import npu1 as hw       # noqa: E402
from design import tile as T         # noqa: E402
from transformer import program      # noqa: E402
from transformer.config import CFG   # noqa: E402

_SP = os.path.join(sys.prefix, "lib", f"python{sys.version_info[0]}.{sys.version_info[1]}", "site-packages", "mlir_aie")
RTLIB = os.path.join(_SP, "aie_runtime_lib", "AIE2")
KH = os.path.join(_SP, "include", "aie_kernels")
KD = os.path.join(ROOT, "kernels", hw.ARCH, "transformer")


def build(name, dry=False):
    dt, S, R, J, OPR = CFG[name]
    cfg = {c: ("g", J, R, S, OPR) for c in range(hw.COLS)}
    t = time.time()
    out = os.path.join(ROOT, os.environ.get("BUILD", "build"), f"transformer_{name}")
    work = os.path.join(out, "work")
    os.makedirs(work, exist_ok=True)
    d, sz, off = program.build_design(cfg)
    txt = d.text()
    with open(os.path.join(out, "design.mlir"), "w") as f:
        f.write(txt)
    print(name, "sizes", sz, "offsets", off, "mlir lines", txt.count("\n"), "bds", d.bds, flush=True)
    if dry: return
    from aie.utils.compile.utils import compile_cxx_core_function, compile_mlir_module
    base = [f"-DDIM_M={T.M}", f"-DDIM_K={T.K}", f"-DDIM_N={T.N}", f"-DTIMER_LOW={hw.TIMER_LOW}",
            f"-I{RTLIB}", f"-I{KH}", f"-I{KD}", f"-I{KD}/vendor"]
    ren = [f"-Dconv_{x}=row_{x}" for x in ("k1", "k2", "k2h", "flags")]
    compile_cxx_core_function(os.path.join(KD, "gemm_tfm.cc"), hw.ARCH, os.path.join(work, "g.o"), compile_args=base)
    compile_cxx_core_function(os.path.join(KD, "rowop_tfm.cc"), hw.ARCH, os.path.join(work, "r.o"), compile_args=base + ren)
    for f in ("final.xclbin", "insts.bin"):
        p = os.path.join(out, f)
        if os.path.exists(p): os.remove(p)
    compile_mlir_module(txt, insts_path=os.path.join(out, "insts.bin"), xclbin_path=os.path.join(out, "final.xclbin"),
                        work_dir=work, device=None)
    print(f"BUILD transformer_{name} ok {time.time() - t:.1f}s insts {os.path.getsize(os.path.join(out, 'insts.bin'))} B", flush=True)


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or list(CFG)
    for n in names:
        try: build(n, dry="--dry" in sys.argv)
        except Exception as e: print(f"BUILD transformer_{n} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)

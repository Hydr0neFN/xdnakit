#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the NPU programs of the Whisper encoder chain (no NPU needed).

Run in the toolchain container (docs/toolchain.md), from the repository root:
    BUILD=build tools/dk.sh python3 examples/whisper-encoder/build.py [name ...] [--dry]     (no names = all)

Names (each writes $BUILD/whisper_encoder/<name>/{final.xclbin,insts.bin,design.mlir}):
    lnq   context A: layer norm + int8 quantise rows, xclbin of the row core and 12 GEMM cores   (xclbin: lnq.xclbin)
    ln    instruction stream of LN1 + quantise on context A                                      (insts only)
    rqo   instruction stream of O-projection + residual + LN2 + quantise on context A            (insts only)
    qkv   context X: QKV int8 pass, E2c-structure (xclbin: t3b_x.xclbin; the FC1 pass reuses it)
    fc1   instruction stream of the FC1 pass + GELU on context X                                 (insts only)
    fc2   FC2 bf16 pass on 4 columns, start column 1, A re-block in the memory tile ("F_rb", programs/c2a_prog.py). Its xclbin is only
          a source of the configuration (CDO); the chain never loads it. Its instruction stream is the body of the stream of fc2x
    e3f   context E: fused attention that reads Q/K/V and writes O row-major through the DMAs    (xclbin: e3f.xclbin)
    fc2x  instruction stream of FC2 inside context X (insts only; no compiler; needs qkv and fc2 built first): fc2_in_x.py
Order for "all": fc2x comes last. --dry writes design.mlir only (no compiler needed; use it to check the program generators).
make_artifact.py then packs the results with the weights.
"""
import glob
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(HERE, "programs")]
from devices import npu1 as hw       # noqa: E402
from design import tile as T         # noqa: E402
import t0f_two_prog as TP            # noqa: E402
import t3b_prog                      # noqa: E402
import t3e_prog                      # noqa: E402
import c20f_prog                     # noqa: E402
import e3f_prog                      # noqa: E402
import c2a_prog                      # noqa: E402
import fc2_in_x                      # noqa: E402

_SP = os.path.join(sys.prefix, "lib", f"python{sys.version_info[0]}.{sys.version_info[1]}", "site-packages", "mlir_aie")
RTLIB = os.path.join(_SP, "aie_runtime_lib", "AIE2")
KH = os.path.join(_SP, "include", "aie_kernels")
KD = os.path.join(HERE, "kernels")                                   # this example: gemm_t0f.cc, rowop_t0f.cc, conv_t0f.h, e3f_fa.cc
KT = os.path.join(ROOT, "kernels", "aie2", "transformer")            # shared with examples/qwen3-embedding: ln_vendor.h, vendor/common/bf16_limbs.h
OUT = os.path.join(ROOT, os.environ.get("BUILD", "build"), "whisper_encoder")
INC = [f"-I{RTLIB}", f"-I{KH}", f"-I{KD}", f"-I{KT}", f"-I{KT}/vendor"]
BASE = [f"-DDIM_M={T.M}", f"-DDIM_K={T.K}", f"-DDIM_N={T.N}", f"-DTIMER_LOW={hw.TIMER_LOW}", *INC]
REN = [f"-Dconv_{x}=row_{x}" for x in ("k1", "k2", "k2h", "flags")]

L1, L2 = TP.Lay1(), TP.Lay2(20)
NV = 1500


def e3f_manifest():
    """The part of the artifact manifest the E3f program needs (buffer offsets of the LNQ / Rest buffers)."""
    return {"MAT": TP.MAT, "l1": {"Q": L1.Q, "dsz": L1.dsz}, "l2": {"O": L2.O, "dsz": L2.dsz}}


def design_ln():
    d = TP.base()
    args = dict(x=L1.xsz, w=L1.dsz, y=L1.dsz)
    s = TP.S8(args)
    s.rowop(L1.X, L1.XN, 0)
    TP.emit(d, args, s.items)
    return d, args


DESIGNS = {      # name -> (factory returning (design, args), kernels to compile)
    "lnq": (lambda: TP.design_lnq()[:2], "gr"),
    "ln": (design_ln, "gr"),
    "rqo": (lambda: t3e_prog.design_rqo_pipe(2.5, 4.5)[:2], "gr"),
    "qkv": (lambda: t3b_prog.build_design("x_qkv"), "gr"),
    "fc1": (lambda: t3b_prog.build_design("x_fc1"), "gr"),
    "fc2": (lambda: c2a_prog.design_fc2_rb()[:2], "g"),
    "e3f": (lambda: e3f_prog.design([5, 5, 5, 5], e3f_manifest()), "e"),
}


def compile_objs(kinds, work):
    from aie.utils.compile.utils import compile_cxx_core_function
    if "g" in kinds:
        compile_cxx_core_function(os.path.join(KD, "gemm_t0f.cc"), hw.ARCH, os.path.join(work, "g.o"), compile_args=BASE)
    if "r" in kinds:
        compile_cxx_core_function(os.path.join(KD, "rowop_t0f.cc"), hw.ARCH, os.path.join(work, "r.o"), compile_args=BASE + REN)
    if "e" in kinds:                    # E3d production flags (k247, 8 units, 4 mmul, split) + bit 256 (layout in the DMAs) + K transpose in the mmul loads
        flags = ["-DE3_SKIP=0", "-DE3_LAZY=64.0f", f"-DE3C_K={247 | 256}", "-DE3C_EU=8", "-DE3C_MU=4", "-DE3C_SPLIT=1", f"-DE3_NV={NV}", "-DE3F_TR=5"]
        compile_cxx_core_function(os.path.join(KD, "e3f_fa.cc"), hw.ARCH, os.path.join(work, "e3f.o"), compile_args=flags + INC)


def core_elfs(work):
    """relative path -> sha256 of every core ELF under work/elfs_main_core_*"""
    out = {}
    for d in sorted(glob.glob(os.path.join(work, "elfs_main_core_*"))):
        for root, _, files in os.walk(d):
            for f in files:
                p = os.path.join(root, f)
                out[os.path.relpath(p, work)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def build_fc2x(dry=False):
    """FC2 inside context X: prelude (registers of F_rb that differ from X) + the FC2 instruction stream. Needs the work dirs of qkv and fc2."""
    t = time.time()
    xw, fw = (os.path.join(OUT, n, "work") for n in ("qkv", "fc2"))
    out = os.path.join(OUT, "fc2x")
    os.makedirs(out, exist_ok=True)
    if dry:
        print("fc2x: nothing to do with --dry (needs the compiled qkv and fc2)", flush=True)
        return
    cdo = os.path.join("cdo_main", "main_aie_cdo_init.bin")
    need = [os.path.join(xw, cdo), os.path.join(fw, cdo), os.path.join(OUT, "fc2", "insts.bin")]
    miss = [p for p in need if not os.path.isfile(p)]
    if miss:
        raise FileNotFoundError("build qkv and fc2 first (without --dry); missing " + ", ".join(miss))
    ex, ef = core_elfs(xw), core_elfs(fw)
    if not ex or ex != ef:
        raise RuntimeError("the core ELFs of qkv (X) and fc2 (F_rb) differ: FC2 cannot run inside X")
    st = fc2_in_x.merge(need[0], need[1], need[2], os.path.join(out, "insts.bin"), os.path.join(out, "prelude.txt"))
    print(f"BUILD fc2x ok {time.time() - t:.1f}s {st} core ELFs identical: {len(ex)}", flush=True)


def build(name, dry=False):
    if name == "fc2x":
        return build_fc2x(dry)
    t = time.time()
    out = os.path.join(OUT, name)
    work = os.path.join(out, "work")
    os.makedirs(work, exist_ok=True)
    factory, kinds = DESIGNS[name]
    d, args = factory()
    txt = d.text()
    with open(os.path.join(out, "design.mlir"), "w", newline="\n") as f:
        f.write(txt)
    print(name, "args", args, "mlir lines", txt.count("\n"), "bds", d.bds, flush=True)
    if name == "fc2":
        print("verify", c20f_prog.verify_mlir(txt, expect_fc2=True), flush=True)
    if dry:
        return
    from aie.utils.compile.utils import compile_mlir_module
    compile_objs(kinds, work)
    for f in ("final.xclbin", "insts.bin"):
        p = os.path.join(out, f)
        if os.path.exists(p):
            os.remove(p)
    compile_mlir_module(txt, insts_path=os.path.join(out, "insts.bin"), xclbin_path=os.path.join(out, "final.xclbin"), work_dir=work, device=None)
    print(f"BUILD {name} ok {time.time() - t:.1f}s insts {os.path.getsize(os.path.join(out, 'insts.bin'))} B", flush=True)


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or [*DESIGNS, "fc2x"]
    bad = [n for n in names if n not in DESIGNS and n != "fc2x"]
    if bad:
        sys.exit("unknown name %s; known: %s" % (bad, [*DESIGNS, "fc2x"]))
    rc = 0
    for n in names:
        try:
            build(n, dry="--dry" in sys.argv)
        except Exception as e:
            rc = 1
            print(f"BUILD {n} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    sys.exit(rc)

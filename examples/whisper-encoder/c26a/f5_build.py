#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Phase F step 1 (container npucnn:v150 + patched 5-col aiecc; /w = ph1a ro, /c = c20w ro, /c7 = this dir rw).
F5_rb: f5_prog fc2 on 20 cores with the A re-block in the memtile MM2S A BDs (frb_build.py form), so core tiles
(ELF, BDs, locks) match t3b_x.xclbin. Output /c7/build/<name>/{design.mlir, final.xclbin, insts.bin, work/}.
Usage: python3 /c7/f5_build.py NAME [--dry]"""
import os, re, shutil, sys, time
os.environ.setdefault("PH1A_ROOT", "/w"); os.environ.setdefault("C20W_ROOT", "/c")
sys.path[:0] = ["/c7", "/w", "/c/tfm", "/w/tfm"]
import design.mlir as DM                    # noqa: E402
from design.tile import K, M               # noqa: E402
MBLK = [(K // 8, 8), (M, K), (8, 1)]
_BD = DM.BD
HITS = {"core_lin": 0, "mt_blk": 0}
def bd(*a):
    acq, buf = a[0], a[1]
    if isinstance(buf, str) and re.fullmatch(r"a[01]_t\d\d", buf) and a[5] is not None:
        HITS["core_lin"] += 1; a = a[:5] + (None,) + a[6:]
    elif isinstance(acq[0], str) and re.fullmatch(r"mwc\d_\d", acq[0]):
        assert a[5] is None; HITS["mt_blk"] += 1; a = a[:5] + (MBLK,) + a[6:]
    return _BD(*a)
import two_prog3 as TP3                     # noqa: E402
TP3.BD = bd
import core4                                # noqa: E402
core4.BD = bd
import f5_prog as P                         # noqa: E402

def main(name, dry):
    t = time.time(); out = f"/c7/build/{name}"; work = out + "/work"; os.makedirs(work, exist_ok=True)
    d, args, _ = P.design_fc2(); txt = d.text()
    print("hits", HITS, "args", args, "bds", d.bds, flush=True)
    assert HITS == {"core_lin": 40, "mt_blk": 40}, HITS
    print("verify", P.verify_mlir(txt), flush=True)
    open(out + "/design.mlir", "w").write(txt)
    if dry: return
    from aie.utils.compile.utils import compile_mlir_module
    shutil.copy("/c/build/c20f_fc2/work/g.o", work + "/g.o")
    compile_mlir_module(txt, insts_path=out + "/insts.bin", xclbin_path=out + "/final.xclbin", work_dir=work, device=None)
    print(f"BUILD {name} ok {time.time() - t:.1f}s xclbin {os.path.getsize(out + '/final.xclbin')} insts {os.path.getsize(out + '/insts.bin')}", flush=True)

if __name__ == "__main__":
    main(sys.argv[1], "--dry" in sys.argv)

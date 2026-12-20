#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""c5: Whisper frontend (conv1 k3 + GELU, conv2 k3 s2 + GELU) as F_rb-structure GEMM rounds (16 cores, c20f/F_rb static design unchanged:
only the runtime sequence differs). Container npucnn:v150; /w = ph1a ro, /c = c20w ro, /c3 = c3 ro, /c5 = this dir rw.
Usage: python3 /c5/fe_build.py NAME [--dry]  -> /c5/build/NAME/{design.mlir, final.xclbin, insts.bin, work/, layout.json}
Layout (bytes):
  weights BO (arg x): [3 null tiles][conv1: 20 j x (4 + 1) tiles][conv2: 20 j x (60 + 1) tiles]   (W_BYTES each; tile ks = k2 step: F_LAST|F_GELU)
  data BO (arg w = arg y): MEL [3080 rows x 160 B] (row r = bf16 mel[:, r - 1], row 0 and rows > 3000 zero)
                           H1  [3080 rows x 2560 B] (row 0 zero; rows 1.. = conv1 output rows 0..3071)
                           OUT [1536 rows x 2560 B] (conv2 output, rows >= 1500 garbage)
  conv1: A row t = 256 bf16 from MEL + t * 160 B (taps t-1, t, t+1 x 80 ch, then 16 extra values x zero weights); M 3072 (12 waves).
  conv2: A row t = 3840 bf16 from H1 + t * 5120 B (h1p rows 2t, 2t+1, 2t+2 = taps x 1280 ch, tap-major); M 1536 (6 waves).
  The 4 per-round residual tiles are read from H1 and ignored (k2 tile has no F_RES)."""
import json, os, shutil, sys, time
sys.path[:0] = ["/c3"]
import frb_build as FB                      # noqa: E402  (BD hooks for the F_rb form, sys.path for /w /c)
P = FB.P
from t0f_two_prog import W_BYTES            # noqa: E402

ROWB = 2560
MEL, MEL_ROWS, MEL_ROW = 0, 3080, 160
H1 = 524288
H1_ROWS = 3080
OUT = H1 + H1_ROWS * ROWB
DSZ = OUT + 1536 * ROWB
KS1, KS2, NT = 4, 60, 20
W1 = 3 * W_BYTES
W2 = W1 + NT * (KS1 + 1) * W_BYTES
XSZ = W2 + NT * (KS2 + 1) * W_BYTES


def conv_round(s, ks, j0, qb0, a_off, a_row, xw, out_off):
    for c in P.GCOLS:
        s.push("y", f"O{c}", out_off + qb0 * 64 * ROWB + (j0 + c) * 128, (1, 4, 64, 128), (0, 64 * ROWB, ROWB, 1), True)
    for c in P.GCOLS:
        P.push_ac_with_res(s, c, xw(j0 + c), ks)
    s.push("w", "WG", a_off + qb0 * 64 * a_row, (ks, 4, 64, 128), (128, 64 * a_row, a_row, 1), False)
    s.push("w", "WG", H1 + qb0 * 64 * ROWB + j0 * 128, (4, 4, 64, 128), (128, 64 * ROWB, ROWB, 1), True)


def design_fe(which=("c1", "c2")):
    d = P.base4()
    args = dict(x=XSZ, w=DSZ, y=DSZ)
    s = P.Seq4(args)
    if "c1" in which:
        for kr in range(NT // 4):
            for u in range(12):
                conv_round(s, KS1, 4 * kr, 4 * u, MEL, MEL_ROW, lambda j: W1 + j * (KS1 + 1) * W_BYTES, H1 + ROWB)
                P.wait_gemm_round(s)
    if "c2" in which:
        for kr in range(NT // 4):
            for u in range(6):
                conv_round(s, KS2, 4 * kr, 4 * u, H1, 2 * ROWB, lambda j: W2 + j * (KS2 + 1) * W_BYTES, OUT)
                P.wait_gemm_round(s)
    assert not s.pending
    P.T6.emit(d, args, s.items)
    return d, args


def main(name, dry, which):
    t = time.time(); out = f"/c5/build/{name}"; work = out + "/work"; os.makedirs(work, exist_ok=True)
    d, args = design_fe(which); txt = d.text()
    print("hits", FB.HITS, "args", args, "bds", d.bds, flush=True)
    assert FB.HITS == {"core_lin": 32, "mt_blk": 32}, FB.HITS
    open(out + "/design.mlir", "w").write(txt)
    json.dump(dict(MEL=MEL, MEL_ROWS=MEL_ROWS, MEL_ROW=MEL_ROW, H1=H1, H1_ROWS=H1_ROWS, OUT=OUT, DSZ=DSZ, ROWB=ROWB, KS1=KS1, KS2=KS2, NT=NT,
                   W1=W1, W2=W2, XSZ=XSZ, W_BYTES=W_BYTES, NULL_OFF=0, which=list(which)), open(out + "/layout.json", "w"), indent=1)
    if dry: return
    from aie.utils.compile.utils import compile_mlir_module
    shutil.copy("/c/build/c20f_fc2/work/g.o", work + "/g.o")
    compile_mlir_module(txt, insts_path=out + "/insts.bin", xclbin_path=out + "/final.xclbin", work_dir=work, device=None)
    print(f"BUILD {name} ok {time.time() - t:.1f}s xclbin {os.path.getsize(out + '/final.xclbin')} insts {os.path.getsize(out + '/insts.bin')}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    w = tuple(x[3:] for x in a if x.startswith("--w")) or ("c1", "c2")
    main(a[0], "--dry" in a, w)

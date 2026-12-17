# SPDX-License-Identifier: Apache-2.0
"""OCR extensions of the CNN engine without touching design/, kernels/ or graphs/ (run_tests.sh stale check):
install() swaps the planner's graph root to ocr/groot (graphs with an optional layer key "act": "gelu"), ORs F_GELU into
the W-tile flags of those layers, and makes the bf16 reference apply the same GELU (numpy model of ocr/kernels/conv_ocr.cc).
build(name) = design/build.py build() with ocr/kernels/conv_ocr.cc."""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
GROOT = os.path.join(HERE, "groot"); F_GELU = 512
_cur = [0]; ACT = {}
RTLIB = os.path.join(sys.prefix, "lib", f"python{sys.version_info[0]}.{sys.version_info[1]}", "site-packages/mlir_aie/aie_runtime_lib/AIE2")


def install():
    from design import graph as G, tile as T
    from ocr.gelu_lut import gelu_kernel
    G.ROOT = GROOT
    load0, pw0, w0, ref0 = G.load, G._plane_weights, T.w_tile_bf16, G.bf16_layer_ref

    def load(name):
        g = load0(name)
        for L in g["layers"]: ACT[L["name"]] = F_GELU if L.get("act") == "gelu" else 0
        return g

    def plane_weights(s, P, plane):
        _cur[0] = ACT.get(s.layer, 0); return pw0(s, P, plane)

    def w_tile(w, flags, *a, **k): return w0(w, flags | _cur[0], *a, **k)

    def ref(L, x, P, res=None):
        if L.get("act") != "gelu": return ref0(L, x, P, res)
        from design import reference as R
        y = R.conv_f(x, P["w"], P["bias"], L["s"], L["pad"])
        if res is not None: y = y + res
        return gelu_kernel(T.bf16_round(y))

    G.load, G._plane_weights, T.w_tile_bf16, G.bf16_layer_ref = load, plane_weights, w_tile, ref


def build(name):
    from aie.utils.compile.utils import compile_cxx_core_function, compile_mlir_module
    from design import graph as G
    from design import tile as T
    from devices import npu1 as hw
    install(); t = time.time(); out = f"{ROOT}/{os.environ.get('BUILD', 'build')}/{name}"; work = out + "/work"; os.makedirs(work, exist_ok=True)
    for f in ("final.xclbin", "insts.bin"):
        if os.path.exists(f"{out}/{f}"): os.remove(f"{out}/{f}")
    txt = G.design(name).text(); open(out + "/design.mlir", "w").write(txt)
    compile_cxx_core_function(f"{HERE}/kernels/conv_ocr.cc", hw.ARCH, work + "/k.o",
                              compile_args=[f"-DDIM_M={T.M}", f"-DDIM_K={T.K}", f"-DDIM_N={T.N}", f"-DTIMER_LOW={hw.TIMER_LOW}", f"-I{RTLIB}"])
    compile_mlir_module(txt, insts_path=out + "/insts.bin", xclbin_path=out + "/final.xclbin", work_dir=work, device=None)
    print(f"BUILD {name} ok {time.time() - t:.1f}s insts {os.path.getsize(out + '/insts.bin')} B", flush=True)


if __name__ == "__main__":
    sys.path[:0] = [ROOT]; fail = 0
    for n in sys.argv[1:]:
        try: build(n)
        except Exception as e:  # noqa: BLE001
            fail += 1; print(f"BUILD {n} FAILED: " + "\n".join(x for x in str(e).splitlines() if "rror" in x)[:1500], flush=True)
    sys.exit(1 if fail else 0)

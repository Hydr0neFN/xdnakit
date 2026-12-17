#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""docs/upstream-issues.md 3: is the memory-tile D2 wrap written? Compile-only (never run on the NPU).
Builds core_rtm_plain plus extra memory-tile BDs written from the runtime sequence, then decodes word 4 (D2 wrap/stride)
and word 5 (D3 stride). Usage (in the container): BUILD=<dir> python3 tools/check_d2wrap.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, ROOT + "/tools"]
from design import toolchain                          # noqa: E402
from design.rt import rt_probe                        # noqa: E402
from devices import npu1 as hw                        # noqa: E402
from insts_decode import membd, ops                   # noqa: E402

F = dict(buffer_length=480, buffer_offset=0, enable_packet=0, out_of_order_id=0, packet_id=0, packet_type=0, d0_size=4,
         d0_stride=0, d1_size=3, d1_stride=7, d2_size=5, d2_stride=31, iteration_current=0, iteration_size=0, iteration_stride=0,
         next_bd=0, row=hw.ROW_MEM, use_next_bd=0, valid_bd=1, lock_rel_val=0, lock_rel_id=0, lock_acq_enable=0, lock_acq_val=0,
         lock_acq_id=0, d0_zero_before=0, d1_zero_before=0, d2_zero_before=0, d0_zero_after=0, d1_zero_after=0, d2_zero_after=0, column=0)
cases = {40: dict(F, bd_id=40)}                                        # d2_size given, no D3
# 1.5.0 writebd refuses d3_size/d3_stride on an npu1 memory tile ("no fourth addressing dimension"), so no BD 41.
lines = ["  aiex.npu.writebd {" + ", ".join(f"{k} = {v} : i32" for k, v in f.items()) + "}" for f in cases.values()]
if toolchain.MEM_TASKS:                                                # a 4-dim BD through dma_configure_task (bd 42)
    lines += ["  %d2t = aiex.dma_configure_task(%m0, MM2S, 5) {",
              "    " + toolchain.dma_bd("L2_0", "memref<524288xi8>", 0, 2 * 5 * 3 * 16, [(2, 4096), (5, 512), (3, 64), (16, 1)]) + " {bd_id = 42 : i32}",
              "    aie.end", "  }", "  aiex.dma_free_task(%d2t)"]
d = rt_probe("plain"); i = max(k for k, x in enumerate(d.L) if x.strip() == "}"); d.L[i:i] = ["    " + x for x in lines]
out = f"{ROOT}/{os.environ.get('BUILD', 'build')}/check_d2wrap"; os.makedirs(out + "/work", exist_ok=True)
from aie.utils.compile.utils import compile_cxx_core_function, compile_mlir_module   # noqa: E402
from design import tile as T                                                         # noqa: E402
compile_cxx_core_function(f"{ROOT}/kernels/{hw.ARCH}/conv_i8.cc", hw.ARCH, out + "/work/k.o",
                          compile_args=[f"-DDIM_M={T.M}", f"-DDIM_K={T.K}", f"-DDIM_N={T.N}", f"-DTIMER_LOW={hw.TIMER_LOW}"])
open(out + "/design.mlir", "w").write(d.text())
compile_mlir_module(d.text(), insts_path=out + "/insts.bin", xclbin_path=out + "/final.xclbin", work_dir=out + "/work", device=None)
_, o = ops(out + "/insts.bin")
for kind, adr, v in o:
    reg = adr & 0xFFFFF
    if kind == "blk" and (adr >> 20) & 0x1F == 1 and len(v) == 8 and (reg - 0xA0000) // 0x20 in (40, 41, 42):
        f = membd(v); print(f"mlir-aie {toolchain.MLIR_AIE} BD{(reg - 0xA0000) // 0x20}: d0w={f['d0w']} d1w={f['d1w']} d1s={f['d1s']} "
                             f"d2w={f['d2w']} d2s={f['d2s']} d3s={f['d3s']} len={f['len']}")

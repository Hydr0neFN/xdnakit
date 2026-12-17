# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Compile the core kernel alone (quick syntax / program-size check). Usage in the container: python3 tools/kc.py"""
import os, sys
sys.path[:0] = ["/w"]
from aie.utils.compile.utils import compile_cxx_core_function  # noqa: E402
from design import tile as T  # noqa: E402
from devices import npu1 as hw  # noqa: E402
os.makedirs("/w/logs/ph1g/kc", exist_ok=True)
compile_cxx_core_function("/w/kernels/aie2/conv_i8.cc", hw.ARCH, "/w/logs/ph1g/kc/k.o",
                          compile_args=[f"-DDIM_M={T.M}", f"-DDIM_K={T.K}", f"-DDIM_N={T.N}", f"-DTIMER_LOW={hw.TIMER_LOW}"])
print("kc ok")

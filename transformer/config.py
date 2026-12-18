# SPDX-License-Identifier: Apache-2.0
"""16-core reuse-GEMM configs for transformer linear layers.

All four columns are type "g" (program.column_reuse): per column and group j the memory tile holds one W slab per core
(S steps) and replays it R times (R row blocks of 64 tokens); A is broadcast to the 4 cores of a column, W is private
per core (64 output channels each).
name -> (dtype, S, R, J, OPR). int8 step = K128 with the dequant epilogue (F_DQ: bf16 out; the transformer kernel has
no int8 requant epilogue), bf16 step = K64 (two 4 KB out tiles per output).
"""
CFG = {}
def add(dt, S, R, J): CFG[f"{dt}_s{S}_r{R}_j{J}"] = (dt, S, R, J, 2)
for S, R, J in ((10, 24, 1), (10, 24, 5), (10, 6, 5), (4, 24, 5), (12, 24, 5)): add("i8", S, R, J)
for S, R, J in ((10, 24, 1), (10, 24, 4), (10, 6, 4), (5, 24, 4)): add("b", S, R, J)
KSTEP = {"i8": 128, "b": 64}

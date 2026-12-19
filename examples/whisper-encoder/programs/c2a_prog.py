# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""C2a, part 1: the FC2 design with the A re-block in the memory tile ("F_rb").

design_fc2() of c20f_prog puts the A re-block (the 8x8 block order of an A tile) in the core S2MM BD. The QKV / FC1 design of context X
(t3b_prog, E2c structure) does it in the memory tile MM2S BD instead. design_fc2_rb() builds the FC2 design in the second form. Then the core
tiles of FC2 (ELF, BDs, locks) are the same as the core tiles of X, and FC2 differs from X only in the stream switches, the shim mux and the
memory-tile DMA setup. fc2_in_x.py turns that difference into a prelude of register writes, so FC2 can run inside context X (no context F).

The patch is local: BD() is wrapped only while design_fc2_rb() builds the design. The other designs of build.py are not affected.
"""
import contextlib
import re
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import core4                                            # noqa: E402
import two_prog3 as TP3                                 # noqa: E402
import two_prog4 as TP4                                 # noqa: E402
import c20f_prog                                        # noqa: E402
from design.tile import K, M                            # noqa: E402

MBLK = [(K // 8, 8), (M, K), (8, 1)]                    # memory-tile MM2S dimension list of the A re-block (same as in the X design)
EXPECT_HITS = {"core_lin": 32, "mt_blk": 32}            # 4 columns x 4 cores x 2 A buffers; 4 columns x 4 W slabs x 2 BDs


@contextlib.contextmanager
def _rb_mem(hits):
    """column_p4 was built from the source of two_prog3.column_p and keeps its own copy of the globals (with BD), core4 looks BD up in its module."""
    orig = core4.BD

    def bd(*a):
        acq, buf = a[0], a[1]
        if isinstance(buf, str) and re.fullmatch(r"a[01]_t\d\d", buf) and a[5] is not None:      # core S2MM A BD: drop the re-block
            hits["core_lin"] += 1
            a = a[:5] + (None,) + a[6:]
        elif isinstance(acq[0], str) and re.fullmatch(r"mwc\d_\d", acq[0]):                      # memory-tile MM2S A BD: add the re-block
            assert a[5] is None
            hits["mt_blk"] += 1
            a = a[:5] + (MBLK,) + a[6:]
        return orig(*a)

    g = TP4.column_p4.__globals__
    saved = g["BD"], core4.BD
    g["BD"], core4.BD = bd, bd
    try:
        yield
    finally:
        g["BD"], core4.BD = saved


def design_fc2_rb():
    """-> (design, args, layout), like c20f_prog.design_fc2(), with the A re-block in the memory tile."""
    hits = {"core_lin": 0, "mt_blk": 0}
    with _rb_mem(hits):
        out = c20f_prog.design_fc2()
    if hits != EXPECT_HITS:
        raise RuntimeError(f"A re-block patch hit {hits}, expected {EXPECT_HITS}: the program generators changed")
    return out

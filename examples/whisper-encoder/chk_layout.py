# SPDX-License-Identifier: Apache-2.0
"""Offline check of the E3f layout (numpy only, no NPU, no toolchain).

e3f_prog.py moves the Q/K/V gather (with the K transpose) and the O scatter of the fused attention from the host into the DMA descriptors.
This script simulates the address generators of every DMA stage (the same dims lists as the program) on random bytes of the QKV output buffer
and compares the result with the host pack / unpack of the earlier chain (E3d: `E3dHostLayout`, the code of the former host encoder).
It checks all 20 heads x 24 K/V tiles, the Q stream of the 4 columns and the O stream; the O scatter must equal a row-major [1536][1280] bf16 matrix.
It prints LAYOUT PASS or LAYOUT FAIL. `--negative` mutates 4 dims lists and expects LAYOUT FAIL for each (the check can fail).

usage: python3 examples/whisper-encoder/chk_layout.py [--negative]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(os.path.dirname(HERE)), os.path.join(HERE, "programs"), HERE]
import e3f_prog as F                                  # noqa: E402
from make_artifact import make_manifest               # noqa: E402

NKB, NQB = 24, 48
if __name__ == "__main__" and "--negative" in sys.argv:    # run the check again with one mutated dims list at a time: every run must say LAYOUT FAIL
    import contextlib
    import io
    import runpy
    keep = {n: list(getattr(F, n)) for n in ("CORE_V", "MT_K", "MT_Q", "MT_O")}
    rc = 0
    for n, dims in keep.items():
        mut = list(dims)
        mut[0], mut[1] = (dims[0][0], dims[1][1]), (dims[1][0], dims[0][1])      # swap the strides of the two outer dims
        setattr(F, n, mut)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                runpy.run_path(__file__, run_name="chk_inner")
        except SystemExit:
            pass
        except Exception as e:                                                  # a wrong address list can also run out of range: that is a failed check too
            buf.write(f"\nLAYOUT FAIL ({type(e).__name__})\n")
        res = buf.getvalue().strip().splitlines()[-1]
        print(f"mutated {n}: {res}")
        rc |= not res.startswith("LAYOUT FAIL")
        setattr(F, n, dims)
    sys.exit(rc)
m = make_manifest()


class E3dHostLayout:
    """Host side of the earlier chain (E3d, K/V in the grouped layout): pack Q, K, V (uint16 [L, D]) into the K/V buffer x and the Q buffer w of the
    four attention columns, unpack O from the y buffer. Same bytes as the former host encoder."""

    def __init__(self, NV, NH, e3):
        self.NV, self.NH, self.e3 = NV, NH, e3
        self.em = [np.zeros(e3["sz"][n], np.uint8) for n in "xwy"]
        self._views()

    def set_y(self, y):
        self.em[2] = y
        self._views()

    def _views(self):
        NV = self.NV
        heads, off, QT = self.e3["heads"], self.e3["off"], self.e3["QT"]
        self.av = []
        for c, hn in enumerate(heads):
            kv = self.em[0][off[c][0]: off[c][0] + hn * NKB * 2 * (64 + 8192)].reshape(hn, NKB, 2, 64 + 8192)
            kv[:, :, :, :64] = 0
            for j in range(NKB):
                kv[:, j, :, :4] = np.frombuffer(np.int32(NV - j * 64 if (j + 1) * 64 > NV else 64).tobytes(), np.uint8)
            dk = kv[:, :, 0, 64:].view(np.uint16).reshape(hn, NKB, 4, 8, 4, 8, 4)        # K [nbg 4][kb 8][nbl 4][8 d][4 key]
            dv = kv[:, :, 1, 64:].view(np.uint64).reshape(hn, NKB, 4, 8, 4, 8)           # V [nbg 4][kb 8][nbl 4][8 key] (4 dv per u64)
            dq = self.em[1][off[c][1]: off[c][1] + hn * NQB * 4096].view(np.uint64).reshape(hn, NQB, 8, 8, 4, 2)
            sy = self.em[2][off[c][2]: off[c][2] + hn * NQB * QT].view(np.uint64).reshape(hn, NQB, 16, 8, 4)
            self.av.append((dk, dv, dq, sy))

    def pack_attn(self, q, k, v):
        NH = self.NH
        k6 = k.reshape(NKB, 4, 4, 4, NH, 8, 8)              # blk, nbg, nbl, key, h, kb, d
        v6 = v.view(np.uint64).reshape(NKB, 8, 8, NH, 4, 4)   # blk, kb, key, h, nbg, nbl
        q6 = q.view(np.uint64).reshape(NQB, 8, 4, NH, 8, 2)
        hc = 0
        for dk, dv, dq, _ in self.av:
            hn = dk.shape[0]
            for b in range(4):
                dk[..., b] = k6[:, :, :, b, hc:hc + hn].transpose(3, 0, 1, 4, 2, 5)
            dv[...] = v6[:, :, :, hc:hc + hn].transpose(3, 0, 4, 1, 5, 2)
            dq[...] = q6[:, :, :, hc:hc + hn].transpose(3, 0, 4, 1, 2, 5)
            hc += hn

    def unpack_attn(self, out):
        NH = self.NH
        o6 = out.view(np.uint64).reshape(NQB, 8, 4, NH, 16)
        hc = 0
        for _, _, _, sy in self.av:
            hn = sy.shape[0]
            o6[:, :, :, hc:hc + hn] = sy.transpose(1, 3, 4, 0, 2)
            hc += hn


def addrs(dims, off=0):
    """byte addresses in stream order for dims [(size, stride)] outermost first"""
    a = np.array([off], np.int64)
    for n, s in dims:
        a = (a[:, None] + np.arange(n, dtype=np.int64)[None, :] * s).reshape(-1)
    return a


def shim(sz, st, off):
    return addrs(list(zip(sz, st)), off)


rng = np.random.default_rng(7)
L, D, NV, MAT, q0 = m["L"], m["D"], m["NV"], m["MAT"], m["l1"]["Q"]
bd1 = rng.integers(0, 256, m["l1"]["dsz"], dtype=np.uint8)
u16 = lambda o: bd1[o:o + L * 2560].view(np.uint16).reshape(L, D)
q, k, v = (u16(q0 + i * MAT).copy() for i in range(3))
for a in (q, k, v): a[NV:] = 0                     # the host zeroes the pad rows before E3f (same as before pack)
for i, a in enumerate((q, k, v)): bd1[q0 + i * MAT: q0 + i * MAT + L * 2560] = a.reshape(-1).view(np.uint8)

# reference: host pack into the E3d buffers (the layout of the earlier chain, E3d_REF below)
enc = E3dHostLayout(NV, m["NH"], m["e3d_ref"])
enc.pack_attn(q, k, v)
x_ref, w_ref = enc.em[0], enc.em[1]
WT, TD = F.WT, F.TD
bad = 0
kvs, kvst = F.SHIM_KV(MAT)
for c in range(4):
    ox, ow, oy = m["e3d_ref"]["off"][c]
    for h in range(5):
        hg = c * 5 + h
        stream = bd1[shim(kvs, kvst, q0 + MAT + hg * F.HB)]                  # K tiles then V tiles of this head
        mt = np.zeros(F.KVB, np.uint8)
        nk = len(stream) // 2
        mt[addrs(F.MT_K, 0)] = stream[:nk]
        mt[addrs(F.MT_V, F.NKB * TD)] = stream[nk:]
        rep_all = mt[addrs(F.MT_REP)]                                          # one replay round
        for j in range(F.NKB):
            for kvi, cd in ((0, F.CORE_K), (1, F.CORE_V)):
                t = j * 2 + kvi
                rep = rep_all[t * TD:(t + 1) * TD]
                w = np.zeros(WT, np.uint8)
                w[addrs(cd, 64) if cd else np.arange(64, WT)] = rep
                data = w[64:].copy()
                if kvi == 0:                                                   # kernel: transpose each 4x8 bf16 block to 8x4
                    data = data.view(np.uint16).reshape(-1, 4, 8).transpose(0, 2, 1).reshape(-1).view(np.uint8)
                ref = x_ref[ox + (h * 2 * F.NKB + t) * WT + 64: ox + (h * 2 * F.NKB + t + 1) * WT]
                if not np.array_equal(data, ref):
                    bad += 1
                    if bad < 4: print("KV mismatch c h j kv", c, h, j, kvi, int((data != ref).sum()))
    # Q: one shim task per column, memtile S2MM1 Q-BDs, linear memtile -> core
    st = bd1[shim(F.SHIM_QO[0], F.SHIM_QO[1], q0 + c * 5 * F.HB)]
    nt = len(st) // F.QT
    got = np.zeros(nt * F.QT, np.uint8)
    for t in range(nt):
        tile = np.zeros(F.QT, np.uint8)
        tile[addrs(F.MT_Q)] = st[t * F.QT:(t + 1) * F.QT]
        got[t * F.QT:(t + 1) * F.QT] = tile
    ref = w_ref[ow: ow + nt * F.QT]
    if not np.array_equal(got, ref):
        bad += 1; print("Q mismatch col", c, int((got != ref).sum()))
print("KV/Q tiles checked, bad", bad)

# O: random E3d y buffer -> host unpack (reference) vs memtile O-BD + shim O write
y = rng.integers(0, 256, m["e3d_ref"]["sz"]["y"], dtype=np.uint8)
enc.set_y(y)
o_ref = np.zeros((L, D), np.uint16)
enc.unpack_attn(o_ref)
bd2 = np.zeros(L * 2560, np.uint8)
for c in range(4):
    oy = m["e3d_ref"]["off"][c][2]
    n = 5 * 48 * F.QT
    tiles = y[oy:oy + n].reshape(-1, F.QT)
    stream = np.concatenate([t[addrs(F.MT_O)] for t in tiles])
    bd2[shim(F.SHIM_QO[0], F.SHIM_QO[1], c * 5 * F.HB)] = stream
ok = np.array_equal(bd2.view(np.uint16).reshape(L, D), o_ref)
print("O row-major equal:", ok)
print("LAYOUT", "PASS" if bad == 0 and ok else "FAIL")
sys.exit(0 if bad == 0 and ok else 1)

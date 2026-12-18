#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare Qwen3-Embedding-0.6B (GGUF Q8_0, F16 or F32) for qwen3_npu.py.
Usage: prep_weights.py MODEL.gguf OUT_DIR [XCLBIN_DIR]
Writes OUT_DIR/{weights.bin, meta.json, small.npz, emb_q.npy, emb_s.npy} and copies final.xclbin + insts.bin from XCLBIN_DIR if given.
The weights are rounded to bf16 and packed in the tile order of the bf16 reuse GEMM (see qwen3_npu.py)."""
import json
import mmap
import os
import shutil
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen3_npu as Q  # noqa: E402


class Gguf:
    def __init__(self, path):
        self.f = open(path, "rb"); self.m = np.memmap(path, np.uint8, "r"); b = self.m; p = [0]

        def rd(fmt):
            v = struct.unpack_from("<" + fmt, b, p[0]); p[0] += struct.calcsize("<" + fmt); return v[0] if len(v) == 1 else v

        def st():
            n = rd("Q"); v = bytes(b[p[0]:p[0] + n]).decode("utf8", "replace"); p[0] += n; return v

        def val(t):
            if t == 8: return st()
            if t == 9:
                et = rd("I"); n = rd("Q"); [val(et) for _ in range(n)]; return None
            return rd({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t])
        assert bytes(b[:4]) == b"GGUF"; p[0] = 4; rd("I"); nt = rd("Q"); nk = rd("Q")
        for _ in range(nk): st(); val(rd("I"))
        self.t = {}
        for _ in range(nt):
            n = st(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; ty = rd("I"); off = rd("Q"); self.t[n] = (ty, tuple(dims), off)
        self.base = (p[0] + 31) // 32 * 32

    def get(self, name, raw=False):
        ty, dims, off = self.t[name]; n = int(np.prod(dims)); shp = tuple(reversed(dims)); o = self.base + off
        if ty == 0: a = np.frombuffer(self.m[o:o + 4 * n], np.float32)
        elif ty == 1: a = np.frombuffer(self.m[o:o + 2 * n], np.float16).astype(np.float32)
        elif ty == 8:                                       # Q8_0: 32 x int8 + fp16 scale per block
            r = np.asarray(self.m[o:o + n // 32 * 34]).reshape(-1, 34)
            if raw: return r[:, 2:].view(np.int8).reshape(shp), r[:, :2].copy().view(np.float16).reshape(shp[0], -1)
            a = (r[:, :2].copy().view(np.float16).astype(np.float32) * r[:, 2:].view(np.int8)).reshape(-1)
        else: raise ValueError(f"tensor type {ty}: {name}")
        return np.ascontiguousarray(a.reshape(shp), np.float32)


def main(gguf, out, xdir=None):
    os.makedirs(out, exist_ok=True); g = Gguf(gguf); G = g.get
    meta = dict(w={}, nl={}); small = {}; off = 0
    with open(os.path.join(out, "weights.bin"), "wb") as wf:
        for l in range(Q.NL):
            p = f"blk.{l}."
            small.update({f"an{l}": G(p + "attn_norm.weight"), f"fn{l}": G(p + "ffn_norm.weight"), f"qn{l}": G(p + "attn_q_norm.weight"), f"kn{l}": G(p + "attn_k_norm.weight")})
            W = dict(qkv=np.concatenate([G(p + "attn_q.weight"), G(p + "attn_k.weight"), G(p + "attn_v.weight")]), o=G(p + "attn_output.weight"),
                     gu=np.concatenate([G(p + "ffn_gate.weight"), G(p + "ffn_up.weight")]), down=G(p + "ffn_down.weight"))
            for op, w in W.items():
                assert w.shape == Q.OPS[op], (op, w.shape)
                u = Q.pack_units(w); wf.write(u.tobytes()); meta["w"][f"{l}.{op}"] = off; meta["nl"][op] = u.shape[0]; off += u.size
            print("layer", l, off >> 20, "MiB", flush=True)
    small["onorm"] = G("output_norm.weight"); np.savez(os.path.join(out, "small.npz"), **small)
    q, s = g.get("token_embd.weight", raw=True)
    np.save(os.path.join(out, "emb_q.npy"), q); np.save(os.path.join(out, "emb_s.npy"), s)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"))
    if xdir:
        for f in ("final.xclbin", "insts.bin"): shutil.copy(os.path.join(xdir, f), out)
    print("DONE", off >> 20, "MiB of weights")


if __name__ == "__main__":
    main(*sys.argv[1:4])

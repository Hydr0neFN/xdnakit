"""npu_enc_i8f.py (Phase B, C1): NpuEncoderI8 with E3f attention: Q/K/V are read by the attention DMAs straight from the LNQ/QKV output
BO (bd1) and O is written row-major into the Rest input BO (bd2). No host pack / unpack, no Q/K/V read-back, no O upload.
Artifact: a c20f copy whose manifest has "e3f": {...} and files e3b_xclbin / e3b_insts pointing at the E3f build (the base class then opens the
E3f context as self.E). Host work per layer: zero the 36 pad rows of Q/K/V (masked keys still get P ~ 2^-90, so V pad rows must be 0 for the same
bytes as the pack path) and of O (the pack path left them 0), each with a small sync.
E3F_CHECK=1 (probe only, needs files e3d_ref_xclbin / e3d_ref_insts): every layer also runs the c20f path (read-back, pack, E3d, unpack) on the same
bd1 and compares O rows < NV bytewise; the c20f O is the one used (so the chain is exactly c20f); mismatches per layer in self.check_bad.
C3 (Phase B round 2): manifest "fe": "c3" switches the CPU frontend to conv2 as 3 strided GEMMs (see frontend; not bit-identical);
"fe": "c3b" keeps the one conv2 GEMM but builds its im2col from a persistent padded buffer (bit-identical, see _frontend_c3b).
C2a (Phase B round 2): manifest "c2a": {...} runs fc2 inside the X context (t3b_x.xclbin): files c2a_fc2_insts = instruction stream that
resets the X memory-tile DMA channels, rewrites the stream switches / memory-tile BDs / locks / queues to the F_rb fc2 layout (c20f fc2 with the A re-block
in the memory tile, same core ELFs/BDs as X) and then runs fc2. The F context is not opened (one fewer context switch per layer, one hw context fewer).
Relies on the firmware reloading the X config on the next switch-in (probe c3/out/p1a: u1 after_switch_eq True)."""
import os

import numpy as np

from npu_enc_i8 import NpuEncoderI8, _Runner, bits, flt, gelu_inplace

# c5 NPU frontend: conv1 / conv2 as bf16 GEMM rounds in the X context (F_rb structure, c5/fe_build.py); layout must match fe_build.py
_FE_PARAMS = np.dtype([("flags", "<i4"), ("rq", "<i4"), ("kb", "<i4"), ("res_block", "<i4"), ("pad0", "<i4", 4), ("bias", "<i4", 64),
                       ("mult", "<i4", 64), ("res_mult", "<i2", 64), ("shift", "<i4", 8), ("pre", "<i4", 8)])
_FE_WB = 8192 + _FE_PARAMS.itemsize                       # W_BYTES 8928
_F_FIRST, _F_MAC, _F_LAST, _F_BF16, _F_GELU = 1, 2, 4, 128, 512
_FE = dict(MEL=0, MEL_ROWS=3080, MEL_ROW=160, H1=524288, H1_ROWS=3080, ROWB=2560, KS1=4, KS2=60, NT=20, OROWS=1536)


def _fe_par(flags, bias=None):
    p = np.zeros((), _FE_PARAMS)
    p["flags"], p["kb"] = flags | _F_BF16, 8
    if bias is not None:
        p["bias"] = np.asarray(bias, np.float32).view(np.int32)
    return np.frombuffer(p.tobytes(), np.uint8)


def _fe_tiles(win, bias, ks, nt):
    """win [64 ks, 64 nt] fp32 -> [nt, ks + 1, W_BYTES] bf16 W tiles (ph1a hw_layer6.tiles packing; tile ks = k2 step F_LAST|F_GELU, no residual)"""
    wt = np.ascontiguousarray(np.asarray(win, np.float32).T.reshape(nt, 64, ks, 64).transpose(0, 2, 1, 3))
    wb = np.ascontiguousarray(bits(wt).reshape(nt, ks, 4, 4, 4, 8, 8).transpose(0, 1, 2, 5, 3, 6, 4))
    o = np.zeros((nt, ks + 1, _FE_WB), np.uint8)
    o[:, :ks, :8192] = wb.view(np.uint8).reshape(nt, ks, 8192)
    for j in range(nt):
        o[j, 0, 8192:] = _fe_par(_F_FIRST | _F_MAC, bias[64 * j:64 * (j + 1)])
        o[j, 1:ks, 8192:] = _fe_par(_F_MAC)
        o[j, ks, 8192:] = _fe_par(_F_LAST | _F_GELU)
    return o


class NpuEncoderI8F(NpuEncoderI8):
    def __init__(self, adir, W, dev=None):
        super().__init__(adir, W, dev)
        if not self.m.get("e3f") or not self.c20f or not self.t3 or self.t3.get("o"):
            raise ValueError("npu_enc_i8f needs a c20f-type manifest with e3f")
        L, NV, QROW, MAT, l1, l2 = self.L, self.NV, self.QROW, self.MAT, self.l1, self.l2
        self.pad = [(l1["Q"] + i * MAT + NV * QROW, (L - NV) * QROW) for i in range(3)]       # (offset, bytes) in bd1
        self.opad = (l2["O"] + NV * QROW, (L - NV) * QROW)
        for o, n in self.pad:
            self.md1[o:o + n] = 0
        self.fe3 = self.m.get("fe") in ("c3", "c3b")
        self.xp = None
        if self.m.get("fe") == "c3":                                           # C3: conv2 taps as 3 weight blocks (rows c * 3 + j of the im2col weight)
            self.w2 = [np.ascontiguousarray(self.c2[j::3]) for j in range(3)]
            self.xp = None
        self.check = os.environ.get("E3F_CHECK") == "1"
        self.check_bad = []
        if self.check:
            f = lambda k: os.path.join(adir, self.m["files"][k])
            self.R = _Runner(self.A.dev, f("e3d_ref_xclbin"), 20000)
            self.rins = self.R.insts(f("e3d_ref_insts"))
            sz = self.e3["sz"]
            self.rb = []
            em = []
            for i, n in enumerate("xwy"):
                b, mp = self.R.bo(sz[n], i)
                self.rb.append(b)
                em.append(mp)
            em[2][:] = 85
            self.rb[2].sync(self.R.TO)
            self.em = em                                      # the base-class pack/unpack views now point at the reference E3d buffers
            self._attn_views()

        self.fenpu = False
        fi = os.environ.get("NPU_I8_FE_NPU") or (os.path.join(adir, self.m["files"]["fe_insts"]) if self.m.get("fe") == "npu" else "")
        if fi:
            self._init_fe_npu(fi)

    def _init_fe_npu(self, fi):
        """weights (bf16 W tiles, 11.8 MB) and the data BO (12.3 MB) of the NPU frontend, once; the frontend runs as one X-context program"""
        if not self.m.get("c2a"):
            raise ValueError("NPU frontend needs the c2a chain (X context with the F_rb prelude)")
        L, X, WB = _FE, self.X, _FE_WB
        w1 = np.asarray(self.fe["conv1.weight"], np.float32)                  # [1280 out, 80 in, 3 taps]
        w2 = np.asarray(self.fe["conv2.weight"], np.float32)                  # [1280 out, 1280 in, 3 taps]
        n, c1 = w1.shape[0], w1.shape[1]
        win1 = np.zeros((64 * L["KS1"], n), np.float32)
        win1[:3 * c1] = w1.transpose(2, 1, 0).reshape(3 * c1, n)              # row j * 80 + c (tap-major im2col)
        win2 = w2.transpose(2, 1, 0).reshape(3 * w2.shape[1], n)              # row j * 1280 + c
        t1 = _fe_tiles(win1, self.fe["conv1.bias"], L["KS1"], L["NT"]).reshape(-1)
        t2 = _fe_tiles(win2, self.fe["conv2.bias"], L["KS2"], L["NT"]).reshape(-1)
        self.fe_ins = X.insts(fi)
        self.fe_wb, mw = X.bo(3 * WB + t1.size + t2.size, 0)
        mw[:3 * WB] = 0                                                       # null tiles at 0 (flags 0)
        mw[3 * WB:3 * WB + t1.size] = t1
        mw[3 * WB + t1.size:] = t2
        self.fe_wb.sync(X.TO)
        self.fe_o = L["H1"] + L["H1_ROWS"] * L["ROWB"]
        self.fe_db, self.fe_dm = X.bo(self.fe_o + L["OROWS"] * L["ROWB"], 1)
        self.fe_dm[:] = 0
        self.fe_db.sync(X.TO)
        self.fe_mel = self.fe_dm[L["MEL"]:L["MEL"] + L["MEL_ROWS"] * L["MEL_ROW"]].view(np.uint16).reshape(L["MEL_ROWS"], L["MEL_ROW"] // 2)
        self.fe_out = self.fe_dm[self.fe_o:self.fe_o + L["OROWS"] * L["ROWB"]].view(np.uint16).reshape(L["OROWS"], L["ROWB"] // 2)
        self.fenpu = True
        print(f"c5 NPU frontend: {os.path.basename(fi)} ({self.fe_ins[1]} words), weights {mw.size} B, data {self.fe_dm.size} B", flush=True)

    def _frontend_npu(self, mel):
        """mel [80, 3000] -> x0 [1500, 1280] fp32: bf16 mel rows into the data BO, one X-context run (conv1 + GELU, conv2 + GELU), bf16 out + pos emb"""
        T, L, X = mel.shape[1], _FE, self.X
        if T != 3000:
            return self._frontend_c3b(mel)
        self.fe_mel[1:T + 1] = bits(mel.T)
        self.fe_db.sync(X.TO, L["MEL_ROWS"] * L["MEL_ROW"], L["MEL"])
        X.run(self.fe_ins, self.fe_wb, self.fe_db, self.fe_db)
        To = (T - 1) // 2 + 1
        self.fe_db.sync(X.FR, To * L["ROWB"], self.fe_o)
        x = flt(self.fe_out[:To])
        x += self.fe["positional_embedding"][:To]
        return x

    def _init_t3(self, adir, f, dev):
        c2a = self.m.get("c2a")
        if not c2a:
            return super()._init_t3(adir, f, dev)
        keep, self.c20f = self.c20f, None                                       # base class: X (+ A insts), no F context
        super()._init_t3(adir, f, dev)
        self.c20f = keep
        self.F, self.if2 = self.X, self.X.insts(f("c2a_fc2_insts"))           # fc2 = X.run(c2a insts): the layer loop calls self.F.run(self.if2, ...)
        print(f"c2a: fc2 in the X context ({self.m['files']['c2a_fc2_insts']})", flush=True)

    def frontend(self, mel):
        """C3 (manifest "fe": "c3"): conv1 as before (same ops, same bytes); conv2 (k 3, stride 2, pad 1) as 3 GEMMs over stride-2 row views of
        the zero-padded conv1 output (lda = 2 rows), summed in tap order: no x.T copy and no 23 MB im2col. fp32 summation order changes (not bit-identical)."""
        if self.fenpu:
            return self._frontend_npu(mel)
        if not self.fe3:
            return super().frontend(mel)
        if self.m.get("fe") == "c3b":
            return self._frontend_c3b(mel)
        import npu_whisper_encoder as E
        T = mel.shape[1]
        To = (T - 1) // 2 + 1
        C = self.c1.shape[1]
        if self.xp is None or self.xp.shape[0] != T + 2:
            self.xp = np.zeros((T + 2, C), np.float32)        # rows 0 and T + 1 stay zero (the conv2 padding)
            self.tmp = np.empty((To, self.w2[0].shape[1]), np.float32)
        xp, x1 = self.xp, self.xp[1:T + 1]
        with self.blas:
            np.matmul(E.im2col(mel, 3, 1, 1), self.c1, out=x1)
            x1 += self.fe["conv1.bias"]
            gelu_inplace(x1)
            x = np.matmul(xp[0:2 * To - 1:2], self.w2[0])
            x += np.matmul(xp[1:2 * To:2], self.w2[1], out=self.tmp)
            x += np.matmul(xp[2:2 * To + 1:2], self.w2[2], out=self.tmp)
            x += self.fe["conv2.bias"]
            gelu_inplace(x)
        x += self.fe["positional_embedding"][:x.shape[0]]
        return x

    def _frontend_c3b(self, mel):
        """C3b (manifest "fe": "c3b"), bit-identical to NpuEncoderI8.frontend: conv1 GEMM writes straight into a persistent zero-padded (T + 2, C) buffer;
        the conv2 im2col matrix (To, 3 C) (column c * 3 + j = padded row 2 t + j, channel c) is filled from stride-2 row views of that buffer into a
        persistent array: no x.T copy, no padded (C, T + 2) copy, no fresh 23 MB allocation. Same A values and layout, same GEMM call as before."""
        import npu_whisper_encoder as E
        T = mel.shape[1]
        To = (T - 1) // 2 + 1
        C = self.c1.shape[1]
        if self.xp is None or self.xp.shape[0] != T + 2:
            self.xp = np.zeros((T + 2, C), np.float32)        # rows 0 and T + 1 stay zero (the conv2 padding)
            self.cols = np.empty((To, 3 * C), np.float32)
        xp, x1, cols = self.xp, self.xp[1:T + 1], self.cols
        c3 = cols.reshape(To, C, 3)
        with self.blas:
            np.matmul(E.im2col(mel, 3, 1, 1), self.c1, out=x1)
            x1 += self.fe["conv1.bias"]
            gelu_inplace(x1)
            for j in range(3):
                c3[:, :, j] = xp[j:j + 2 * To - 1:2]
            x = cols @ self.c2
            x += self.fe["conv2.bias"]
            gelu_inplace(x)
        x += self.fe["positional_embedding"][:x.shape[0]]
        return x.astype(np.float32, copy=False)

    def attn(self):
        """Q/K/V on the device in bd1 (QKV pass) -> O on the device in bd2 (E3f). Pad rows zeroed on both sides."""
        t = self._t0()
        A = self.A
        for o, n in self.pad:                                 # md1 pad rows are kept 0 on the host; flush them over what the QKV pass wrote
            self.md1[o:o + n] = 0
            self.bd1.sync(A.TO, n, o)
        t = self._lap("pack", t)
        self.E.run(self.einsx, self.bd1, self.bd1, self.bd2)
        t = self._lap("e3b", t)
        o, n = self.opad
        if self.check:
            self._check_ref()
        else:
            self.md2[o:o + n] = 0
            self.bd2.sync(A.TO, n, o)
        self._lap("unpack", t)

    def _check_ref(self):
        """probe: read E3f's O back, run the c20f path on the same bd1, compare, keep the c20f O (uploaded as c20f does)"""
        A, NV, l1, l2, n = self.A, self.NV, self.l1, self.l2, self.n
        self.bd2.sync(A.FR, n, l2["O"])
        of = self.vo[:NV].copy()
        self.bd1.sync(A.FR, 3 * self.MAT, l1["Q"])
        for a in (self.vq, self.vk, self.vv):
            a[NV:] = 0
        self.pack_attn(self.vq, self.vk, self.vv)
        self.rb[0].sync(self.R.TO)
        self.rb[1].sync(self.R.TO)
        self.R.run(self.rins, *self.rb)
        self.rb[2].sync(self.R.FR)
        self.unpack_attn(self.vo)
        self.vo[NV:] = 0
        self.check_bad.append(int((of != self.vo[:NV]).sum()))
        self.bd2.sync(A.TO, n, l2["O"])
        for o, k in self.pad:                                 # pad rows of md1 back to 0 on the host (read-back brought the device values)
            self.md1[o:o + k] = 0

    def _compute(self, l, v3=False):
        """c20f chain (t3b qkv/fc1 on X, ln/rqo on A, fc2 on F) without the Q/K/V read-back and without the O upload"""
        A, l1, l2, n = self.A, self.l1, self.l2, self.n
        bx1, _, bx2, _ = self.slots[l & 1]
        t = self._t0()
        self.bd1.sync(A.TO, n, l1["X"])
        t = self._lap("xin", t)
        u = t
        A.run(self.ia["ln"], bx1, self.bd1, self.bd1)
        u = self._lap("t_ln", u)
        self.X.run(self.ix["qkv"], bx1, self.bd1, self.bd1)
        self._lap("t_qkv", u)
        self._lap("lnq", t)
        self.attn()
        t = self._t0()
        self.bd2.sync(A.TO, n, l2["X"])
        u = t
        A.run(self.ia["rqo"], bx2, self.bd2, self.bd2)
        u = self._lap("t_rqo", u)
        self.X.run(self.ix["fc1"], bx2, self.bd2, self.bd2)
        u = self._lap("t_fc1", u)
        self.F.run(self.if2, bx2, self.bd2, self.bd2)
        self._lap("t_fc2", u)
        self.bd2.sync(A.FR, n, l2["X2"])
        self._lap("rest", t)

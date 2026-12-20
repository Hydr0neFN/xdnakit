"""fe_patch.py CODE_DIR: add the NPU frontend (c5) to CODE_DIR/npu_enc_i8f.py.
Enabled by manifest "fe": "npu" (files fe_insts) or env NPU_I8_FE_NPU=<fe_insts.bin> (probe / A/B). Needs the c2a chain (X context)."""
import sys

p = sys.argv[1] + "/npu_enc_i8f.py"
s = open(p, newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
s = s.replace("\r\n", "\n")
assert "_frontend_npu" not in s

# 1. imports
old = "from npu_enc_i8 import NpuEncoderI8, _Runner, gelu_inplace\n"
assert s.count(old) == 1
s = s.replace(old, "from npu_enc_i8 import NpuEncoderI8, _Runner, bits, flt, gelu_inplace\n" + '''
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
''')

# 2. init hook (end of __init__, before _init_t3 definition)
old = "    def _init_t3(self, adir, f, dev):\n"
assert s.count(old) == 1
s = s.replace(old, '''        self.fenpu = False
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
''')

# 3. frontend dispatch
old = '''        if not self.fe3:
            return super().frontend(mel)
'''
assert s.count(old) == 1
s = s.replace(old, '''        if self.fenpu:
            return self._frontend_npu(mel)
''' + old)
open(p, "w", newline="").write(s.replace("\n", nl))
print("patched", p)

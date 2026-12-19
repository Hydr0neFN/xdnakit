# SPDX-License-Identifier: Apache-2.0
"""Weight packing of the Whisper encoder chain: Whisper-large encoder layer (bf16 weights) -> the two per-layer byte slabs that the NPU programs read.

pack_layer(W, l1, l2) returns (x1, x2, ...): x1 is the weight slab of the LNQ / QKV passes (layer norm 1 + int8 QKV tiles), x2 the slab of the
Rest passes (O-projection int8 + residual, layer norm 2, FC1 int8 + GELU, FC2 bf16 + residual) with the constant tiles of the attention programs
of the older chain. The host sends x1 and x2[l2.xrq:] of layer l to the device before the layer runs (whisper_encoder.py).

Int8 weights: per output channel, scale dq = bf16(max|w| / 127). Biases stay fp32. The activations are quantised on the device per token.
The tile layout is the one of design/tile.py (`pack_w`) and of the programs in programs/ (`Lay1`, `Lay2` of t0f_two_prog.py).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(os.path.dirname(HERE)), os.path.join(HERE, "programs")]
from design import tile as T                 # noqa: E402
from design.tile import W_BYTES              # noqa: E402
import cases as C                            # noqa: E402
import t0f_two_prog as TP                    # noqa: E402

L, NV, D, NH, DH, FF = 1536, 1500, 1280, 20, 64, 5120
F_DQ, F_BF16, F_SCL, F_GELU = 2048, 128, 4096, 512
# channel order inside a 64-channel output tile of the int8 passes: S channel s = 8 b + 4 e + c holds real channel 32 e + 4 b + c
PERM = np.array([32 * e + 4 * b + c for b in range(8) for e in range(2) for c in range(4)])

bits = lambda a: T.bf16_bits(a)
flt = lambda u: T.bf16_float(u)


def b16(x):
    """round to bf16 (nearest even), return float32"""
    a = np.asarray(x, np.float32)
    r = flt(bits(a.reshape(-1))).astype(np.float32).reshape(a.shape)
    return r if a.ndim else float(r)


def b16bits(x):
    return int(bits(np.float32(x)).reshape(-1)[0])


def par(fl, b=None):
    return np.frombuffer(T.w_tile_bf16(None, fl, b).tobytes(), np.uint8)[8192:]


def pk(a):
    """bf16 bits [.., 64 out, 64 in] -> packed bytes [.., 8192]"""
    n = a.ndim - 2
    return np.ascontiguousarray(a.reshape(*a.shape[:-2], 4, 4, 4, 8, 8).transpose(*range(n), n + 0, n + 3, n + 1, n + 4, n + 2)).view(np.uint8).reshape(*a.shape[:-2], 8192)


def put(buf, off, a):
    a = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
    buf[off: off + a.size] = a


def tiles(Win, bias, ks, nt, res=False):
    """bf16 tiles. Win [in, out] -> bytes [nt, ks (+1 if res), W_BYTES]: packed 64x64 weight tiles + step parameters (bias in the first step)."""
    Wt = np.ascontiguousarray(Win.T.reshape(nt, 64, ks, 64).transpose(0, 2, 1, 3))
    n = ks + (1 if res else 0)
    o = np.zeros((nt, n, W_BYTES), np.uint8)
    o[:, :ks, :8192] = pk(bits(Wt))
    for j in range(nt):
        b = bias[j * 64:(j + 1) * 64] if bias is not None else None
        o[j, 0, 8192:] = par(T.F_FIRST | T.F_MAC, b)
        if ks > 2:
            o[j, 1:ks - 1, 8192:] = par(T.F_MAC)
        o[j, ks - 1, 8192:] = par(T.F_MAC | (0 if res else T.F_LAST))
        if res:
            o[j, ks, 8192:] = par(T.F_LAST | T.F_RES)
    return o.reshape(-1)


def tiles8t(Win, bias, ks, nt, res=False, gelu=False):
    """int8 tiles. Win [128 ks in, 64 nt out] -> int8 W tiles [nt, 1 (scale step) + ks (+1 residual), W_BYTES]. Per output channel scale dq = bf16(max|w| / 127)
    (bits in res_mult); fp32 bias bits in `mult` (same PERM order). Step 0 = F_SCL (scale copy), steps 1..ks = int8 K128, last = F_LAST (+ F_GELU) or a residual step."""
    N = nt * 64
    dq = b16(np.maximum(np.abs(Win).max(0), 1e-12) / 127)
    Wq = np.clip(np.rint(Win / dq), -127, 127).astype(np.int8)
    bi = (bias if bias is not None else np.zeros(N)).astype(np.float32)
    Wt = np.ascontiguousarray(Wq.T.reshape(nt, 64, ks, 128).transpose(0, 2, 1, 3))
    dq = dq.reshape(nt, 64)
    bi = bi.reshape(nt, 64)
    Wt = Wt[:, :, PERM]
    dq = dq[:, PERM]
    bi = np.ascontiguousarray(bi[:, PERM])
    n = 1 + ks + (1 if res else 0)
    o = np.zeros((nt, n, W_BYTES), np.uint8)
    o[:, 1:1 + ks, :8192] = T.pack_w(Wt)
    P = np.zeros((nt, n), T.PARAMS)
    P["kb"] = 128 // 8
    P["res_mult"] = bits(dq)[:, None, :].view(np.int16)
    P["mult"] = bi.view(np.int32)[:, None, :]
    extra = F_DQ | F_BF16
    fl = np.full((nt, n), T.F_MAC | extra, np.int32)
    fl[:, 0] = F_SCL
    fl[:, 1] |= T.F_FIRST
    if res:
        fl[:, ks + 1] = T.F_LAST | T.F_RES | extra
    else:
        fl[:, ks] |= T.F_LAST | (F_GELU if gelu else 0)
    P["flags"] = fl
    o[:, :, 8192:] = np.frombuffer(P.tobytes(), np.uint8).reshape(nt, n, -1)
    return o.reshape(-1)


def rowq(op, inv, g=None, b=None):
    """parameter tile of a row-core step (layer norm with gamma / beta, or quantise): op = row operation id, inv = quantise factor (bf16 bits if not int)"""
    t = C.row_w(op, D, D, 3, 0, 1, g, b).copy()
    p = np.frombuffer(t[8192:].tobytes(), T.PARAMS).copy()
    p["pad0"][0, 3] = b16bits(inv) if not isinstance(inv, int) else inv
    t[8192:] = np.frombuffer(p.tobytes(), np.uint8)
    return t


def pack_layer(W, l1, l2):
    """W: dict of one layer (fp32 values of bf16 weights): attn.query/key/value/out, mlp.0, mlp.2 as [in, out]; .b biases; attn_ln.w/.b, mlp_ln.w/.b.
    Returns x1 [l1.xsz], x2 [l2.xsz] (uint8). The device reads x2 from l2.xrq on."""
    x1 = np.zeros(l1.xsz, np.uint8)
    put(x1, 0, rowq(5, 0, W["attn_ln.w"], W["attn_ln.b"]))
    put(x1, W_BYTES, np.concatenate([tiles8t(W["attn.query"], W["attn.query.b"], 10, 20), tiles8t(W["attn.key"], None, 10, 20),
                                     tiles8t(W["attn.value"], W["attn.value.b"], 10, 20)]))
    x2 = np.zeros(l2.xsz, np.uint8)
    put(x2, 0, np.tile(C.row_w(2, 2048, NV, 2, 0.125, 1), 192))
    xv = x2[TP.PARAMS_B: TP.PARAMS_B + NH * 2 * TP.WT].reshape(NH, 2, 24, W_BYTES)
    xv[:, 0, :, 8192:] = par(T.F_FIRST | T.F_MAC | T.F_LAST)
    RW = (T.F_FIRST | T.F_MAC, T.F_MAC, T.F_MAC | T.F_LAST)
    for kb in range(24):
        xv[:, 1, kb, 8192:] = par(RW[0 if kb == 0 else 2 if kb == 23 else 1])
    put(x2, l2.xrq, rowq(6, 0))
    put(x2, l2.xln, rowq(5, 0, W["mlp_ln.w"], W["mlp_ln.b"]))
    put(x2, l2.xo0, tiles8t(W["attn.out"], W["attn.out.b"], 10, 20, res=True))
    put(x2, l2.xf10, tiles8t(W["mlp.0"], W["mlp.0.b"], 10, 80, gelu=True))
    put(x2, l2.xf20, tiles(W["mlp.2"], W["mlp.2.b"], 80, 20, res=True))
    return x1, x2


# ---- Whisper encoder weights from a Hugging Face safetensors file (BF16)
class Safetensors:
    """Minimal reader (numpy only) of a safetensors file with BF16 tensors; tensors come back as float32 (exact: bf16 is the upper half of a float32)."""

    def __init__(self, path):
        import json
        import struct
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(n))
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def get(self, k):
        h = self.hdr[k]
        if h["dtype"] != "BF16":
            raise ValueError(f"{k}: dtype {h['dtype']}, expected BF16")
        a, b = h["data_offsets"]
        u = np.asarray(self.mm[self.base + a:self.base + b].view(np.uint16).reshape(h["shape"]))
        return (u.astype(np.uint32) << 16).view(np.float32)


def layer_weights(st, i):
    """encoder layer i -> the W dict of pack_layer"""
    p = f"model.encoder.layers.{i}."
    g = lambda k: st.get(p + k)
    W = {"attn.query": g("self_attn.q_proj.weight").T, "attn.key": g("self_attn.k_proj.weight").T, "attn.value": g("self_attn.v_proj.weight").T,
         "attn.out": g("self_attn.out_proj.weight").T, "mlp.0": g("fc1.weight").T, "mlp.2": g("fc2.weight").T}
    W = {k: np.ascontiguousarray(v) for k, v in W.items()}
    W["attn.query.b"], W["attn.value.b"], W["attn.out.b"] = g("self_attn.q_proj.bias"), g("self_attn.v_proj.bias"), g("self_attn.out_proj.bias")
    W["mlp.0.b"], W["mlp.2.b"] = g("fc1.bias"), g("fc2.bias")
    W["attn_ln.w"], W["attn_ln.b"] = g("self_attn_layer_norm.weight"), g("self_attn_layer_norm.bias")
    W["mlp_ln.w"], W["mlp_ln.b"] = g("final_layer_norm.weight"), g("final_layer_norm.bias")
    return W


def frontend_weights(st):
    """conv stem, positional embedding and final layer norm (run on the CPU in fp32)"""
    p = "model.encoder."
    return {"conv1.weight": st.get(p + "conv1.weight"), "conv1.bias": st.get(p + "conv1.bias"),
            "conv2.weight": st.get(p + "conv2.weight"), "conv2.bias": st.get(p + "conv2.bias"),
            "positional_embedding": st.get(p + "embed_positions.weight"),
            "ln_post.weight": st.get(p + "layer_norm.weight"), "ln_post.bias": st.get(p + "layer_norm.bias")}

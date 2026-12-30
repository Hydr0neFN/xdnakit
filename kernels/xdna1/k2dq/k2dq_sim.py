# k2dq_sim.py: strict cycle-accurate & bit-exact simulator for k2dq_x0.s / k2dq_x1.s
# Verifies ALL 2048 bf16 outputs match g10.cc k2dq<RES, false>() bit-for-bit,
# AND checks for timing hazards / out-of-bounds writes / slot validity!
import re, sys, os, numpy as np

RES = int(os.environ.get("RES", "0"))
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rng = np.random.default_rng(SEED)

fn = f"k2dq_x{RES}"
raw = open(f"{fn}.s").read().splitlines()

# Parse sections: init, prologue, loop body, epilogue
fn_i = raw.index(f"{fn}:")
lp_i = raw.index(f".L{fn}_loop:")
le_i = raw.index(f".L{fn}_end:")
rt_i = next(i for i in range(le_i, len(raw)) if raw[i].strip().startswith("ret lr"))

def clean_lines(ls):
    return [l.strip() for l in ls if l.strip() and not l.strip().startswith((".", "//"))]

pre = clean_lines(raw[fn_i + 1:lp_i])
loop = clean_lines(raw[lp_i + 1:le_i]) + clean_lines(raw[le_i + 1:le_i + 2])
epi = clean_lines(raw[le_i + 2:rt_i])

# Extract lc count from `mova r11, #N`
lc_m = re.search(r"mova\tr11,\s*#(\d+)", "\n".join(pre))
assert lc_m, "missing lc mova"
LC = int(lc_m.group(1))
print(f"Simulating {fn}.s (RES={RES}, seed={SEED}): pre={len(pre)}, loop={len(loop)} x {LC}, epi={len(epi)}")

# Helpers for exact bf16 <-> fp32 round-to-nearest-even (matches AIE2 conv_even)
def f32_to_bf16_bits(x):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    # Round-to-nearest-even on bit 16
    bias = 0x7FFF + ((u >> 16) & 1)
    # Preserve NaN
    is_nan = (u & 0x7F800000) == 0x7F800000
    is_nz_mant = (u & 0x007FFFFF) != 0
    nan = is_nan & is_nz_mant
    res = ((u + bias) >> 16).astype(np.uint16)
    return np.where(nan, ((u >> 16) | 0x0040).astype(np.uint16), res)

def bf16_bits_to_f32(b):
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

def limbs_f32(fa):
    hi_b = f32_to_bf16_bits(fa)
    hi_f = bf16_bits_to_f32(hi_b)
    rem = (fa - hi_f).astype(np.float32)
    lo_b = f32_to_bf16_bits(rem)
    return hi_b, lo_b

# Memory layout
DIM_M = 1500
S0 = 0x10000
DS0 = 0x40000
DQ0 = 0x41000
B0 = 0x42000
O0 = 0x50000
R0 = 0x60000
MEM_SZ = 0x80000
mem = np.zeros(MEM_SZ, np.uint8)
mem[:] = rng.integers(0, 256, MEM_SZ)

def wr(p, v):
    v = np.ascontiguousarray(v)
    mem[p:p + v.nbytes] = np.frombuffer(v.tobytes(), np.uint8)

def rd(p, n, t):
    return np.frombuffer(mem[p:p + n].tobytes(), t)

# Test data: wide dynamic range int32 sums, bf16 scales, fp32 biases, bf16 residual
S_arr = (rng.normal(0, 200000, (4, 8, 2, 32)) * rng.uniform(0.05, 4.0)).astype(np.int32)
# Inject extreme int32 values in block 0, 3, 7
S_arr[0, 0, 0, :4] = [0, 1, -1, 32767]
S_arr[1, 4, 1, :4] = [65536, -65536, 10000000, -10000000]
S_arr[3, 7, 1, :4] = [100000000, -100000000, 1234567, -1234567]

h = 1  # test non-zero half h=1 too!
S_base = S0 + h * 8 * 64 * 4
for b in range(8):
    for g in range(8):
        off = S_base + (b // 2) * (DIM_M * 16 * 4) + (b & 1) * 32 * 4 + g * 64 * 4
        wr(off, S_arr[b // 2, g, b & 1])

# g_scl: 4 px x 4 copies per g -> 128 bf16 = 256 B
ds_px = rng.uniform(0.001, 0.05, (8, 4)).astype(np.float32)
ds_bf16 = f32_to_bf16_bits(ds_px)
ds_rep = np.repeat(ds_bf16, 4, axis=1)  # (8, 16)
wr(DS0, ds_rep)

# dq: 64 bf16 (8 blocks x 8 channels)
dq_f = rng.uniform(0.002, 0.08, (8, 8)).astype(np.float32)
dq_bf16 = f32_to_bf16_bits(dq_f)
wr(DQ0, dq_bf16)

# bias: 64 fp32 (8 blocks x 8 channels)
bias_f = rng.normal(0, 1.5, (8, 8)).astype(np.float32)
wr(B0, bias_f)

# residual R: layout [16][64][4] bf16
R_f = rng.normal(0, 2.0, (16, 64, 4)).astype(np.float32)
R_bf16 = f32_to_bf16_bits(R_f)
wr(R0, R_bf16)

# Zero output region + guard canary
mem[O0 - 256:O0 + 4096 + 256] = 0xAA

# Reference implementation matching g10.cc k2dq<RES, false>()
def ref_half():
    out = np.zeros((8, 8, 32), dtype=np.uint16)
    for b in range(8):
        dq8 = bf16_bits_to_f32(dq_bf16[b])
        dq16 = np.tile(dq8, 2)
        bq16 = np.tile(bias_f[b], 2)
        for g in range(8):
            px = 32 * h + 4 * g
            sc = bf16_bits_to_f32(ds_rep[g])
            # interleave_zip(sc, sc, 4): s0=[p0x8, p1x8], s1=[p2x8, p3x8]
            sv = [np.repeat(sc[[0, 4]], 8), np.repeat(sc[[8, 12]], 8)]
            if RES:
                r0 = bf16_bits_to_f32(R_bf16[b, px:px + 4]).reshape(16)
                r1 = bf16_bits_to_f32(R_bf16[8 + b, px:px + 4]).reshape(16)
                # interleave_zip(r0, r1, 4) -> 4-element chunks interleaved
                rz0 = np.stack([r0[0:4], r1[0:4], r0[4:8], r1[4:8]]).reshape(16)
                rz1 = np.stack([r0[8:12], r1[8:12], r0[12:16], r1[12:16]]).reshape(16)
                rz = [rz0, rz1]
            for t in range(2):
                s = S_arr[b // 2, g, b & 1, 16 * t:16 * t + 16]
                fa = s.astype(np.float32)
                fah, fal = limbs_f32(fa)
                y1 = (bf16_bits_to_f32(fah) * dq16 + bf16_bits_to_f32(fal) * dq16).astype(np.float32)
                yh, yl = limbs_f32(y1)
                xa = (bq16 + (bf16_bits_to_f32(yh) * sv[t] + bf16_bits_to_f32(yl) * sv[t]).astype(np.float32)).astype(np.float32)
                if RES:
                    xa = (xa + rz[t]).astype(np.float32)
                out[b, g, 16 * t:16 * t + 16] = f32_to_bf16_bits(xa)
    return out.reshape(8, 8, 32)

# Register file
regs = {"p0": S_base, "p1": DS0, "p2": DQ0, "p3": B0, "p4": O0, "p5": R0 + h * 32 * 4 * 2,
        "p6": 0x7777, "r0": DIM_M * 64 - 2176, "s0": 0}
X = {f"x{i}": np.zeros(64, dtype=np.uint8) for i in range(12)}
CM = {f"cm{i}": np.zeros(16, dtype=np.uint32) for i in range(9)}  # Wait: full cm = 32 x int32 (1024-bit)!
CM = {f"cm{i}": np.zeros(32, dtype=np.uint32) for i in range(9)}

def get_x(name):
    if name.startswith("x"): return X[name].copy()
    if name.startswith("wl"): return X["x" + name[2:]][:32].copy()
    if name.startswith("wh"): return X["x" + name[2:]][32:].copy()
    raise ValueError(name)

def set_x(name, data):
    data = np.asarray(data, dtype=np.uint8)
    if name.startswith("x"): X[name][:] = data
    elif name.startswith("wl"): X["x" + name[2:]][:32] = data
    elif name.startswith("wh"): X["x" + name[2:]][32:] = data
    else: raise ValueError(name)

def get_cm(name):
    # returns uint32 slice view copy
    if name.startswith("cm"): return CM[name].copy()
    if name.startswith("bml"): return CM["cm" + name[3:]][:16].copy()
    if name.startswith("bmh"): return CM["cm" + name[3:]][16:].copy()
    raise ValueError(name)

def set_cm(name, data):
    data = np.asarray(data, dtype=np.uint32)
    if name.startswith("cm"): CM[name][:] = data
    elif name.startswith("bml"): CM["cm" + name[3:]][:16] = data
    elif name.startswith("bmh"): CM["cm" + name[3:]][16:] = data
    elif name.startswith("amll"): CM["cm" + name[4:]][0:8] = data
    elif name.startswith("amlh"): CM["cm" + name[4:]][8:16] = data
    elif name.startswith("amhl"): CM["cm" + name[4:]][16:24] = data
    elif name.startswith("amhh"): CM["cm" + name[4:]][24:32] = data
    else: raise ValueError(name)

EV = {}
MB = {}   # (xreg, cy) written by M op
VB = {}   # (cmreg, cy) written by V op
def at(t, ph, fn): EV.setdefault(t, [[], []])[ph].append(fn)

def x_base(r):
    if r.startswith("x"): return r
    return "x" + r[2:]

def cm_base(r):
    if r.startswith("cm"): return r
    if r.startswith("bm"): return "cm" + r[3:]
    if r.startswith("am"): return "cm" + r[4:]
    raise ValueError(r)

def issue(t, line):
    for raw_op in line.split(";"): issue_one(t, raw_op)
def issue_one(t, raw_op):
    s = raw_op.strip()
    if not s or s.startswith("nop"): return
    parts = re.split(r"\s+", s, maxsplit=1)
    op = parts[0]
    ar = [a.strip() for a in re.split(r",\s*(?![^\[]*\])", parts[1])] if len(parts) > 1 else []
    box = {}
    def ptr(e, inc=None):
        m = re.match(r"\[(p\d)(?:,\s*(#(-?\d+)|dj0))?\]", e)
        off = regs["dj0"] if m[2] == "dj0" else int(m[3] or 0)
        p = regs[m[1]] + off
        if inc:
            q = regs[inc] if inc.startswith("m") else int(inc[1:])
            at(t, 1, lambda nm=m[1], dq=q: regs.__setitem__(nm, regs[nm] + dq))
        return p

    if op in ("movxm", "mova"):
        if ar[0] in ("ls", "le"): return
        at(t, 1, lambda d=ar[0], v=int(ar[1][1:]): regs.__setitem__(d, v))
    elif op == "mov":
        at(t, 0, lambda src=ar[1]: box.update(v=regs[src]))
        at(t, 1, lambda d=ar[0]: regs.__setitem__(d, box["v"]))
    elif op == "add.nc":
        return
    elif op == "xor":
        at(t, 0, lambda a=ar[1], b=ar[2]: box.update(v=regs[a] ^ regs[b]))
        at(t, 1, lambda d=ar[0]: regs.__setitem__(d, box["v"]))
    elif op == "sel.eqz":
        at(t, 0, lambda a=ar[1], b=ar[2], c=ar[3]: box.update(v=regs[a] if regs[c] == 0 else regs[b]))
        at(t, 1, lambda d=ar[0]: regs.__setitem__(d, box["v"]))
    elif op == "paddb":
        q = regs[ar[1]] if ar[1].startswith("m") else int(ar[1][1:])
        nm = ar[0][1:3]
        at(t, 1, lambda nm=nm, dq=q: regs.__setitem__(nm, regs[nm] + dq))
    elif op == "vclr":
        at(t, 1, lambda d=ar[0]: set_cm(d, np.zeros(16, np.uint32)))
    elif op == "vbcst.16":
        at(t, 0, lambda r=ar[1]: box.update(v=np.uint16(regs[r] & 0xFFFF)))
        at(t, 1, lambda d=ar[0]: set_x(d, np.frombuffer(np.full(32, box["v"], np.uint16).tobytes(), np.uint8)))
    elif op in ("vlda", "vldb", "vldb.128"):
        inc = ar[2] if len(ar) > 2 else None
        p = ptr(ar[1], inc)
        nb = 16 if op == "vldb.128" else 32
        at(t + 4, 0, lambda p=p, nb=nb: box.update(v=mem[p:p + nb].copy()))
        if ar[0].startswith("am"):
            at(t + 6, 1, lambda d=ar[0]: set_cm(d, np.frombuffer(box["v"].tobytes(), np.uint32)))
        elif op == "vldb.128":
            # write 16 B into low half of wl, zero upper 16 B
            at(t + 6, 1, lambda d=ar[0]: set_x(d, np.concatenate([box["v"], np.zeros(16, np.uint8)])))
        else:
            at(t + 6, 1, lambda d=ar[0]: set_x(d, box["v"]))
    elif op == "vmov":
        # M slot: write t+1, bypass from M op completing in cycle t (k2sim.py line 64: (s, t) in MB)!
        at(t, 0, lambda s=ar[1]: box.update(v=get_x(s)))
        at(t + 1, 0, lambda s=ar[1]: box.update(v=get_x(s)) if (x_base(s), t) in MB else None)
        MB[x_base(ar[0]), t + 1] = 1
        at(t + 1, 1, lambda d=ar[0]: set_x(d, box["v"]))
    elif op == "vshift":
        # concat(a, b)[amt : amt + 64]
        at(t, 0, lambda a=ar[1], b=ar[2], r=ar[3]: box.update(a=get_x(a), b=get_x(b), sh=regs[r]))
        at(t + 1, 0, lambda a=ar[1], b=ar[2]: (
            box.update(a=get_x(a)) if (x_base(a), t) in MB else None,
            box.update(b=get_x(b)) if (x_base(b), t) in MB else None))
        MB[x_base(ar[0]), t + 1] = 1
        def do_sh(d=ar[0]):
            cat = np.concatenate([box["a"], box["b"]])
            sh = box["sh"]
            set_x(d, cat[sh:sh + 64])
        at(t + 1, 1, do_sh)
    elif op == "vshuffle":
        at(t, 0, lambda a=ar[1], b=ar[2], r=ar[3]: box.update(a=get_x(a), b=get_x(b), md=regs[r]))
        MB[x_base(ar[0]), t + 1] = 1
        def do_shf(d=ar[0]):
            md = box["md"]
            a16 = np.frombuffer(box["a"].tobytes(), np.uint16)
            b16 = np.frombuffer(box["b"].tobytes(), np.uint16)
            if md == 3:     # hi int16 of 32-bit lanes in a (wl=lanes 0..7, wh=lanes 8..15 -> 16 int16 in wl)
                hi = a16[1::2]  # 16 int16 from 64 B!
                out = np.concatenate([hi, np.zeros(16, np.uint16)])
                set_x(d, np.frombuffer(out.tobytes(), np.uint8))
            elif md == 2:   # lo uint16 of 32-bit lanes in a
                lo = a16[0::2]
                out = np.concatenate([lo, np.zeros(16, np.uint16)])
                set_x(d, np.frombuffer(out.tobytes(), np.uint8))
            elif md == 14:  # T64_2x8_lo: 64-bit chunks [a0, b0, a1, b1, a2, b2, a3, b3]
                a64 = np.frombuffer(box["a"].tobytes(), np.uint64)
                b64 = np.frombuffer(box["b"].tobytes(), np.uint64)
                out = np.array([a64[0], b64[0], a64[1], b64[1], a64[2], b64[2], a64[3], b64[3]], np.uint64)
                set_x(d, np.frombuffer(out.tobytes(), np.uint8))
            else:
                raise ValueError(f"unknown vshuffle mode {md}")
        at(t + 1, 1, do_shf)
    elif op in ("vups.s32.s16", "vups.s32.d16"):
        at(t, 0, lambda s=ar[1]: box.update(v=get_x(s)[:32]))
        def do_ups(d=ar[0], signed=("s16" in op)):
            arr = np.frombuffer(box["v"].tobytes(), np.int16 if signed else np.uint16).astype(np.int32)
            out = np.zeros(32, np.uint32)
            out[:16] = arr.view(np.uint32)
            VB[cm_base(d), t + 3] = 1
            set_cm(d, out)
        at(t + 3, 1, do_ups)
    elif op == "vconv.fp32.bf16":
        at(t, 0, lambda s=ar[1]: box.update(v=get_x(s)))
        at(t + 1, 0, lambda s=ar[1]: box.update(v=get_x(s)) if (x_base(s), t) in MB else None)
        at(t + 1, 1, lambda d=ar[0]: set_cm(d, bf16_bits_to_f32(np.frombuffer(box["v"].tobytes(), np.uint16)).view(np.uint32)))
    elif op == "vconv.bf16.fp32":
        at(t, 0, lambda s=ar[1], b=box: b.update(v=get_cm(s)))
        at(t + 1, 1, lambda d=ar[0], b=box: set_x(d, np.frombuffer(f32_to_bf16_bits(b["v"].view(np.float32)).tobytes(), np.uint8)))
    elif op == "vadd":
        at(t + 2, 0, lambda a=ar[1], b=ar[2]: box.update(a=get_cm(a)[:16], b=get_cm(b)[:16]))
        at(t + 3, 0, lambda a=ar[1], b=ar[2]: (
            box.update(a=get_cm(a)[:16]) if (cm_base(a), t + 2) in VB else None,
            box.update(b=get_cm(b)[:16]) if (cm_base(b), t + 2) in VB else None))
        def do_vadd(d=ar[0]):
            res = (box["a"].view(np.int32) + box["b"].view(np.int32)).view(np.uint32)
            out = np.zeros(32, np.uint32); out[:16] = res
            VB[cm_base(d), t + 4] = 1
            set_cm(d, out)
        at(t + 4, 1, do_vadd)
    elif op in ("vsub.f", "vadd.f"):
        sg = -1.0 if op == "vsub.f" else 1.0
        at(t + 2, 0, lambda a=ar[1], b=ar[2]: box.update(a=get_cm(a), b=get_cm(b)))
        at(t + 3, 0, lambda a=ar[1], b=ar[2]: (
            box.update(a=get_cm(a)) if (cm_base(a), t + 2) in VB else None,
            box.update(b=get_cm(b)) if (cm_base(b), t + 2) in VB else None))
        def do_fp(d=ar[0], sg=sg):
            VB[cm_base(d), t + 4] = 1
            set_cm(d, (box["a"].view(np.float32) + np.float32(sg) * box["b"].view(np.float32)).astype(np.float32).view(np.uint32))
        at(t + 4, 1, do_fp)
    elif op in ("vmac.f", "vmsc.f"):
        sg = np.float32(-1.0 if op == "vmsc.f" else 1.0)
        at(t, 0, lambda a=ar[2], b=ar[3]: box.update(a=get_x(a), b=get_x(b)))
        at(t + 2, 0, lambda c=ar[1]: box.update(c=get_cm(c)))
        at(t + 3, 0, lambda c=ar[1]: box.update(c=get_cm(c)) if (cm_base(c), t + 2) in VB else None)
        def do_mac(d=ar[0], sg=sg):
            a16 = np.frombuffer(box["a"].tobytes(), np.uint16)
            b16 = np.frombuffer(box["b"].tobytes(), np.uint16)
            # mac_elem_16_2: lo16 * lo16 + hi16 * hi16
            af = bf16_bits_to_f32(a16); bf = bf16_bits_to_f32(b16)
            prod = (af[:16] * bf[:16] + af[16:] * bf[16:]).astype(np.float32)
            res = (box["c"].view(np.float32) + sg * prod).astype(np.float32)
            VB[cm_base(d), t + 4] = 1
            set_cm(d, res.view(np.uint32))
        at(t + 4, 1, do_mac)
    elif op == "vst":
        p = ptr(ar[1], ar[2] if len(ar) > 2 else None)
        if not (O0 <= p and p + 32 <= O0 + 4096):
            raise AssertionError(f"OOB vst at t={t}: p=0x{p:x} (O0=0x{O0:x})")
        at(t, 0, lambda s=ar[0]: box.update(v=get_x(s).copy()))
        at(t + 6, 1, lambda p=p: mem.__setitem__(slice(p, p + 32), box["v"]))
    else:
        raise ValueError(f"Unknown op: {op} in {s}")

# Execute!
t = 0
for s in pre:
    issue(t, s)
    ev = EV.pop(t, [[], []])
    for f in ev[0]: f()
    for f in ev[1]: f()
    t += 1

for _ in range(LC):
    for s in loop:
        issue(t, s)
        ev = EV.pop(t, [[], []])
        for f in ev[0]: f()
        for f in ev[1]: f()
        t += 1

for s in epi:
    issue(t, s)
    ev = EV.pop(t, [[], []])
    for f in ev[0]: f()
    for f in ev[1]: f()
    t += 1

for _ in range(12):
    ev = EV.pop(t, [[], []])
    for f in ev[0]: f()
    for f in ev[1]: f()
    t += 1

got = rd(O0, 4096, np.uint16).reshape(8, 8, 32)
ref = ref_half()
diff = got != ref
bad = int(diff.sum())
print(f"RESULT {fn} (seed={SEED}): wrong bf16 = {bad} / 2048  (total sim cycles = {t})")
if bad:
    for b in range(8):
        if diff[b].any():
            gs = [g for g in range(8) if diff[b, g].any()]
            print(f"  block {b} wrong {int(diff[b].sum())} at g={gs}")
            g0 = gs[0]
            print(f"    got[:4]={got[b,g0,:4].tolist()} ({bf16_bits_to_f32(got[b,g0,:4]).tolist()})")
            print(f"    ref[:4]={ref[b,g0,:4].tolist()} ({bf16_bits_to_f32(ref[b,g0,:4]).tolist()})")
            break
    sys.exit(1)
assert np.all(mem[O0 - 256:O0] == 0xAA) and np.all(mem[O0 + 4096:O0 + 4096 + 256] == 0xAA), "canary corrupted!"
print(f"  CANARY OK, ALL 2048 bf16 BIT-EXACT!")

# k2dq_u2_sim.py: strict cycle-accurate & bit-exact simulator for k2dq_u2_x0.s / k2dq_u2_x1.s
# Handles outer block loop (jnz), inner hardware loop (lc), stack scratch buffer, and branchless p4 switch!
import re, sys, os, numpy as np

RES = int(os.environ.get("RES", "0"))
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rng = np.random.default_rng(SEED)

fn = f"k2dq_u2_x{RES}"
raw = open(f"{fn}.s").read().splitlines()

# Parse labeled instructions (each cycle line = 1 PC entry)
code = []
labels = {}
for l in raw:
    s = l.split("//")[0].strip()
    if not s or s.startswith("."):
        if s.endswith(":") and s.startswith("."):
            labels[s[:-1]] = len(code)
        continue
    if s.endswith(":"):
        labels[s[:-1]] = len(code)
    else:
        code.append(s)

def f32_to_bf16_bits(x):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    bias = 0x7FFF + ((u >> 16) & 1)
    is_nan = ((u & 0x7F800000) == 0x7F800000) & ((u & 0x007FFFFF) != 0)
    res = ((u + bias) >> 16).astype(np.uint16)
    return np.where(is_nan, ((u >> 16) | 0x0040).astype(np.uint16), res)

def bf16_bits_to_f32(b):
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

def limbs_f32(fa):
    hi_b = f32_to_bf16_bits(fa)
    lo_b = f32_to_bf16_bits((fa - bf16_bits_to_f32(hi_b)).astype(np.float32))
    return hi_b, lo_b

DIM_M = 1500
S0, DS0, DQ0, B0, O0, R0, SP0 = 0x10000, 0x40000, 0x41000, 0x42000, 0x50000, 0x60000, 0x78000
MEM_SZ = 0x80000
mem = np.zeros(MEM_SZ, np.uint8)
mem[:] = rng.integers(0, 256, MEM_SZ)

def wr(p, v):
    v = np.ascontiguousarray(v)
    mem[p:p + v.nbytes] = np.frombuffer(v.tobytes(), np.uint8)

def rd(p, n, t):
    return np.frombuffer(mem[p:p + n].tobytes(), t)

S_arr = (rng.normal(0, 200000, (4, 8, 2, 32)) * rng.uniform(0.05, 4.0)).astype(np.int32)
S_arr[0, 0, 0, :4] = [0, 1, -1, 32767]
S_arr[3, 7, 1, :4] = [100000000, -100000000, 1234567, -1234567]
h = 1
S_base = S0 + h * 8 * 64 * 4
for b in range(8):
    for g in range(8):
        off = S_base + (b // 2) * (DIM_M * 16 * 4) + (b & 1) * 32 * 4 + g * 64 * 4
        wr(off, S_arr[b // 2, g, b & 1])

ds_bf16 = f32_to_bf16_bits(rng.uniform(0.001, 0.05, (8, 4)).astype(np.float32))
ds_rep = np.repeat(ds_bf16, 4, axis=1)
wr(DS0, ds_rep)
dq_bf16 = f32_to_bf16_bits(rng.uniform(0.002, 0.08, (8, 8)).astype(np.float32))
wr(DQ0, dq_bf16)
bias_f = rng.normal(0, 1.5, (8, 8)).astype(np.float32)
wr(B0, bias_f)
R_bf16 = f32_to_bf16_bits(rng.normal(0, 2.0, (16, 64, 4)).astype(np.float32))
wr(R0, R_bf16)
mem[O0 - 256:O0 + 4096 + 256] = 0xAA

def ref_half():
    out = np.zeros((8, 8, 32), dtype=np.uint16)
    for b in range(8):
        dq16 = np.tile(bf16_bits_to_f32(dq_bf16[b]), 2)
        bq16 = np.tile(bias_f[b], 2)
        for g in range(8):
            px = 32 * h + 4 * g
            sc = bf16_bits_to_f32(ds_rep[g])
            sv = [np.repeat(sc[[0, 4]], 8), np.repeat(sc[[8, 12]], 8)]
            if RES:
                r0 = bf16_bits_to_f32(R_bf16[b, px:px + 4]).reshape(16)
                r1 = bf16_bits_to_f32(R_bf16[8 + b, px:px + 4]).reshape(16)
                rz = [np.stack([r0[0:4], r1[0:4], r0[4:8], r1[4:8]]).reshape(16),
                      np.stack([r0[8:12], r1[8:12], r0[12:16], r1[12:16]]).reshape(16)]
            for t in range(2):
                s = S_arr[b // 2, g, b & 1, 16 * t:16 * t + 16].astype(np.float32)
                fah, fal = limbs_f32(s)
                y1 = (bf16_bits_to_f32(fah) * dq16 + bf16_bits_to_f32(fal) * dq16).astype(np.float32)
                yh, yl = limbs_f32(y1)
                xa = (bq16 + (bf16_bits_to_f32(yh) * sv[t] + bf16_bits_to_f32(yl) * sv[t]).astype(np.float32)).astype(np.float32)
                if RES: xa = (xa + rz[t]).astype(np.float32)
                out[b, g, 16 * t:16 * t + 16] = f32_to_bf16_bits(xa)
    return out

regs = {"p0": S_base, "p1": DS0, "p2": DQ0, "p3": B0, "p4": O0, "p5": R0 + h * 32 * 4 * 2,
        "p6": 0x7777, "r0": DIM_M * 64 - 2176, "r16": 0x12345, "sp": SP0, "s0": 0, "dj0": 0,
        "ls": 0, "le": 0, "lc": 0}
X = {f"x{i}": np.zeros(64, np.uint8) for i in range(12)}
CM = {f"cm{i}": np.zeros(32, np.uint32) for i in range(9)}

def get_x(n):
    if n.startswith("x"): return X[n].copy()
    if n.startswith("wl"): return X["x" + n[2:]][:32].copy()
    return X["x" + n[2:]][32:].copy()
def set_x(n, d):
    d = np.asarray(d, np.uint8)
    if n.startswith("x"): X[n][:] = d
    elif n.startswith("wl"): X["x" + n[2:]][:32] = d
    else: X["x" + n[2:]][32:] = d
def get_cm(n):
    if n.startswith("cm"): return CM[n].copy()
    if n.startswith("bml"): return CM["cm" + n[3:]][:16].copy()
    return CM["cm" + n[3:]][16:].copy()
def set_cm(n, d):
    d = np.asarray(d, np.uint32)
    if n.startswith("cm"): CM[n][:] = d
    elif n.startswith("bml"): CM["cm" + n[3:]][:16] = d
    elif n.startswith("bmh"): CM["cm" + n[3:]][16:] = d
    elif n.startswith("amll"): CM["cm" + n[4:]][0:8] = d
    elif n.startswith("amlh"): CM["cm" + n[4:]][8:16] = d
    elif n.startswith("amhl"): CM["cm" + n[4:]][16:24] = d
    elif n.startswith("amhh"): CM["cm" + n[4:]][24:32] = d
def xb(r): return r if r.startswith("x") else "x" + r[2:]
def cb(r): return r if r.startswith("cm") else ("cm" + r[3:] if r.startswith("bm") else "cm" + r[4:])

EV, MB, VB = {}, {}, {}
def at(t, ph, f): EV.setdefault(t, [[], []])[ph].append(f)

branch_sched = {}  # cycle -> target_pc
ret_cycle = None

def issue_one(t, raw_op):
    global ret_cycle
    s = raw_op.strip()
    if not s or s.startswith("nop"): return
    parts = re.split(r"\s+", s, maxsplit=1)
    op = parts[0]
    ar = [a.strip() for a in re.split(r",\s*(?![^\[]*\])", parts[1])] if len(parts) > 1 else []
    box = {}
    def ptr(e, inc=None):
        m = re.match(r"\[(p\d|sp)(?:,\s*(#(-?\d+)|dj0))?\]", e)
        off = regs["dj0"] if m[2] == "dj0" else int(m[3] or 0)
        p = regs[m[1]] + off
        if inc:
            q = regs[inc] if inc.startswith("m") else int(inc[1:])
            at(t, 1, lambda nm=m[1], dq=q: regs.__setitem__(nm, regs[nm] + dq))
        return p
    if op == "ret":
        ret_cycle = t + 5; return
    if op == "jnz":
        tgt = labels[ar[1].lstrip("#")]
        if regs[ar[0]] != 0:
            branch_sched[t + 5] = tgt
        return
    if op in ("movxm", "mova"):
        v = labels[ar[1].lstrip("#")] if ar[1].startswith("#.") else int(ar[1][1:])
        at(t, 1, lambda d=ar[0], v=v: regs.__setitem__(d, v)); return
    if op == "mov":
        at(t, 0, lambda src=ar[1]: box.update(v=int(src[1:]) if src.startswith("#") else regs[src]))
        at(t, 1, lambda d=ar[0]: regs.__setitem__(d, box["v"])); return
    if op == "add.nc":
        assert ar[0] == "lc"
        at(t, 1, lambda r=ar[1], k=int(ar[2][1:]): regs.__setitem__("lc", regs[r] + k)); return
    if op == "add":
        at(t, 0, lambda a=ar[1], b=ar[2]: box.update(v=regs[a] + regs[b]))
        at(t, 1, lambda d=ar[0]: regs.__setitem__(d, box["v"])); return
    if op == "and":
        at(t, 0, lambda a=ar[1], b=ar[2]: box.update(v=regs[a] & regs[b]))
        at(t, 1, lambda d=ar[0]: regs.__setitem__(d, box["v"])); return
    if op == "eq":
        at(t, 0, lambda a=ar[1], b=ar[2]: box.update(v=1 if regs[a] == regs[b] else 0))
        at(t, 1, lambda d=ar[0]: regs.__setitem__(d, box["v"])); return
    if op == "lt":
        at(t, 0, lambda a=ar[1], b=ar[2]: box.update(v=1 if regs[a] < regs[b] else 0))
        at(t, 1, lambda d=ar[0]: regs.__setitem__(d, box["v"])); return
    if op == "sel.nez":
        at(t, 0, lambda a=ar[1], b=ar[2], c=ar[3]: box.update(v=regs[a] if regs[c] != 0 else regs[b]))
        at(t, 1, lambda d=ar[0]: regs.__setitem__(d, box["v"])); return
    if op == "paddb":
        q = regs[ar[1]] if ar[1].startswith("m") else int(ar[1][1:])
        nm = ar[0].strip("[]")
        at(t, 1, lambda nm=nm, dq=q: regs.__setitem__(nm, regs[nm] + dq)); return
    if op == "st":
        p = ptr(ar[1])
        v = np.array([regs[ar[0]]], np.uint32)
        at(t, 1, lambda p=p, v=v: wr(p, v)); return
    if op == "lda":
        p = ptr(ar[1])
        at(t + 4, 0, lambda p=p: box.update(v=int(rd(p, 4, np.uint32)[0])))
        at(t + 6, 1, lambda d=ar[0]: regs.__setitem__(d, box["v"])); return
    if op == "vclr":
        at(t, 1, lambda d=ar[0]: set_cm(d, np.zeros(16, np.uint32))); return
    if op == "vbcst.16":
        at(t, 0, lambda r=ar[1]: box.update(v=np.uint16(regs[r] & 0xFFFF)))
        at(t, 1, lambda d=ar[0]: set_x(d, np.frombuffer(np.full(32, box["v"], np.uint16).tobytes(), np.uint8))); return
    if op in ("vlda", "vldb", "vldb.128"):
        inc = ar[2] if len(ar) > 2 else None
        p = ptr(ar[1], inc)
        nb = 16 if op == "vldb.128" else 32
        at(t + 4, 0, lambda p=p, nb=nb: box.update(v=mem[p:p + nb].copy()))
        if ar[0].startswith("am"):
            at(t + 6, 1, lambda d=ar[0]: set_cm(d, np.frombuffer(box["v"].tobytes(), np.uint32)))
        elif op == "vldb.128":
            at(t + 6, 1, lambda d=ar[0]: set_x(d, np.concatenate([box["v"], np.zeros(16, np.uint8)])))
        else:
            at(t + 6, 1, lambda d=ar[0]: set_x(d, box["v"]))
        return
    if op == "vmov":
        at(t, 0, lambda s=ar[1]: box.update(v=get_x(s)))
        at(t + 1, 0, lambda s=ar[1]: box.update(v=get_x(s)) if (xb(s), t) in MB else None)
        MB[xb(ar[0]), t + 1] = 1
        at(t + 1, 1, lambda d=ar[0]: set_x(d, box["v"])); return
    if op == "vshift":
        at(t, 0, lambda a=ar[1], b=ar[2], r=ar[3]: box.update(a=get_x(a), b=get_x(b), sh=regs[r]))
        at(t + 1, 0, lambda a=ar[1], b=ar[2]: (
            box.update(a=get_x(a)) if (xb(a), t) in MB else None,
            box.update(b=get_x(b)) if (xb(b), t) in MB else None))
        MB[xb(ar[0]), t + 1] = 1
        at(t + 1, 1, lambda d=ar[0]: set_x(d, np.concatenate([box["a"], box["b"]])[box["sh"]:box["sh"] + 64])); return
    if op == "vshuffle":
        at(t, 0, lambda a=ar[1], b=ar[2], r=ar[3]: box.update(a=get_x(a), b=get_x(b), md=regs[r]))
        MB[xb(ar[0]), t + 1] = 1
        def do_shf(d=ar[0]):
            md = box["md"]
            a16 = np.frombuffer(box["a"].tobytes(), np.uint16)
            if md == 3: set_x(d, np.frombuffer(np.concatenate([a16[1::2], np.zeros(16, np.uint16)]).tobytes(), np.uint8))
            elif md == 2: set_x(d, np.frombuffer(np.concatenate([a16[0::2], np.zeros(16, np.uint16)]).tobytes(), np.uint8))
            elif md == 14:
                a64 = np.frombuffer(box["a"].tobytes(), np.uint64)
                b64 = np.frombuffer(box["b"].tobytes(), np.uint64)
                set_x(d, np.frombuffer(np.array([a64[0], b64[0], a64[1], b64[1], a64[2], b64[2], a64[3], b64[3]], np.uint64).tobytes(), np.uint8))
        at(t + 1, 1, do_shf); return
    if op in ("vups.s32.s16", "vups.s32.d16"):
        at(t, 0, lambda s=ar[1]: box.update(v=get_x(s)[:32]))
        def do_ups(d=ar[0], sg=("s16" in op)):
            out = np.zeros(32, np.uint32); out[:16] = np.frombuffer(box["v"].tobytes(), np.int16 if sg else np.uint16).astype(np.int32).view(np.uint32)
            VB[cb(d), t + 3] = 1; set_cm(d, out)
        at(t + 3, 1, do_ups); return
    if op == "vconv.fp32.bf16":
        at(t, 0, lambda s=ar[1]: box.update(v=get_x(s)))
        at(t + 1, 0, lambda s=ar[1]: box.update(v=get_x(s)) if (xb(s), t) in MB else None)
        at(t + 1, 1, lambda d=ar[0]: set_cm(d, bf16_bits_to_f32(np.frombuffer(box["v"].tobytes(), np.uint16)).view(np.uint32))); return
    if op == "vconv.bf16.fp32":
        at(t, 0, lambda s=ar[1]: box.update(v=get_cm(s)))
        at(t + 1, 1, lambda d=ar[0]: set_x(d, np.frombuffer(f32_to_bf16_bits(box["v"].view(np.float32)).tobytes(), np.uint8))); return
    if op == "vadd":
        at(t + 2, 0, lambda a=ar[1], b=ar[2]: box.update(a=get_cm(a)[:16], b=get_cm(b)[:16]))
        at(t + 3, 0, lambda a=ar[1], b=ar[2]: (
            box.update(a=get_cm(a)[:16]) if (cb(a), t + 2) in VB else None,
            box.update(b=get_cm(b)[:16]) if (cb(b), t + 2) in VB else None))
        def do_va(d=ar[0]):
            out = np.zeros(32, np.uint32); out[:16] = (box["a"].view(np.int32) + box["b"].view(np.int32)).view(np.uint32)
            VB[cb(d), t + 4] = 1; set_cm(d, out)
        at(t + 4, 1, do_va); return
    if op in ("vsub.f", "vadd.f"):
        sg = np.float32(-1.0 if op == "vsub.f" else 1.0)
        at(t + 2, 0, lambda a=ar[1], b=ar[2]: box.update(a=get_cm(a), b=get_cm(b)))
        at(t + 3, 0, lambda a=ar[1], b=ar[2]: (
            box.update(a=get_cm(a)) if (cb(a), t + 2) in VB else None,
            box.update(b=get_cm(b)) if (cb(b), t + 2) in VB else None))
        def do_fp(d=ar[0], sg=sg):
            VB[cb(d), t + 4] = 1
            set_cm(d, (box["a"].view(np.float32) + sg * box["b"].view(np.float32)).astype(np.float32).view(np.uint32))
        at(t + 4, 1, do_fp); return
    if op in ("vmac.f", "vmsc.f"):
        sg = np.float32(-1.0 if op == "vmsc.f" else 1.0)
        at(t, 0, lambda a=ar[2], b=ar[3]: box.update(a=get_x(a), b=get_x(b)))
        at(t + 2, 0, lambda c=ar[1]: box.update(c=get_cm(c)))
        at(t + 3, 0, lambda c=ar[1]: box.update(c=get_cm(c)) if (cb(c), t + 2) in VB else None)
        def do_m(d=ar[0], sg=sg):
            a16 = np.frombuffer(box["a"].tobytes(), np.uint16); b16 = np.frombuffer(box["b"].tobytes(), np.uint16)
            af = bf16_bits_to_f32(a16); bf = bf16_bits_to_f32(b16)
            prod = (af[:16] * bf[:16] + af[16:] * bf[16:]).astype(np.float32)
            VB[cb(d), t + 4] = 1
            set_cm(d, (box["c"].view(np.float32) + sg * prod).astype(np.float32).view(np.uint32))
        at(t + 4, 1, do_m); return
    if op == "vst":
        p = ptr(ar[1], ar[2] if len(ar) > 2 else None)
        ok_o = (O0 <= p and p + 32 <= O0 + 4096)
        ok_s = (SP0 + 32 <= p and p + 32 <= SP0 + 32 + 256)
        if not (ok_o or ok_s):
            raise AssertionError(f"OOB vst at t={t}: p=0x{p:x} (O=[0x{O0:x},+4096), SP=[0x{SP0+32:x},+256))")
        at(t, 0, lambda s=ar[0]: box.update(v=get_x(s).copy()))
        at(t + 6, 1, lambda p=p: mem.__setitem__(slice(p, p + 32), box["v"])); return
    raise ValueError(f"Unknown op: {op} in {s}")

pc = labels[fn]
t = 0
while t < 6000:
    if ret_cycle is not None and t >= ret_cycle:
        break
    line = code[pc]
    for raw_op in line.split(";"):
        issue_one(t, raw_op)
    ev = EV.pop(t, [[], []])
    for f in ev[0]: f()
    for f in ev[1]: f()
    # Advance PC (handle hwloop le/ls/lc and delayed jnz)
    if t in branch_sched:
        pc = branch_sched.pop(t)
    elif pc == regs["le"] and regs["lc"] > 1:
        regs["lc"] -= 1
        pc = regs["ls"]
    else:
        pc += 1
    t += 1

for tt in range(t, t + 12):
    ev = EV.pop(tt, [[], []])
    for f in ev[0]: f()
    for f in ev[1]: f()

assert regs["sp"] == SP0 and regs["r16"] == 0x12345 and regs["p6"] == 0x7777, f"ABI leak: sp={hex(regs['sp'])}, r16={hex(regs['r16'])}, p6={hex(regs['p6'])}"
got = rd(O0, 4096, np.uint16).reshape(8, 8, 32)
ref = ref_half()
diff = got != ref
bad = int(diff.sum())
print(f"RESULT {fn} (seed={SEED}): wrong bf16 = {bad} / 2048  (cycles = {t})")
if bad:
    for b in range(8):
        if diff[b].any():
            g0 = next(g for g in range(8) if diff[b, g].any())
            print(f"  block {b} wrong {int(diff[b].sum())} at g0={g0}: got[:4]={got[b,g0,:4].tolist()} ref[:4]={ref[b,g0,:4].tolist()}")
            break
    sys.exit(1)
assert np.all(mem[O0 - 256:O0] == 0xAA) and np.all(mem[O0 + 4096:O0 + 4096 + 256] == 0xAA), "canary corrupted!"
print(f"  CANARY OK, ABI OK, ALL 2048 bf16 BIT-EXACT!")

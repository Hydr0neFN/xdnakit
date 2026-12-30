# k2dq_asmgen.py: emit k2dq_x0.s / k2dq_x1.s from k2dq_x0.json / k2dq_x1.json
# Clean general-purpose single-loop AIE2 kernels (work for ANY DIM_M, standard 4-col npu1 compatible):
#   k2dq_x0(p0=S, p1=ds, p2=dq, p3=bias, p4=O, r0=m_odd)
#   k2dq_x1(p0=S, p1=ds, p2=dq, p3=bias, p4=O, p5=R0, p6=R1, r0=m_odd)
# Wait: AIE2 calling convention passes pointers in p0..p5, ints in r0..r3;
#   so for k2dq_x1 we pass p0=S, p1=ds, p2=dq, p3=bias, p4=O, p5=R0, r0=m_odd and derive p6 = p5 + 4096!
#   Even better: save callee-saved r12..r15/p6 if clobbered!
import json, sys, os
from expsched import NOP
def bundle(d, full):
    if not full: return "\t" + ("\t;\t".join(d[s] for s in "BASXMV" if s in d) or "nop")
    if "M" not in d and "X" not in d:
        return "\t" + "\t;\t".join([d.get("B", "nopb"), d.get("A", "nopa"), d.get("S", "nops"), "nopxm", d.get("V", "nopv")])
    return "\t" + "\t;\t".join(d.get(s, NOP[s]) for s in "BASXMV")

RES = int(os.environ.get("RES", "0"))
D = json.load(open(f"k2dq_x{RES}.json"))
II, U, P = D["ii"], D["U"], D["P"]
T, SL = D["T"], D["SL"]
X = {tuple(k.split("|")): v for k, v in D["X"].items()}
X = {(v, int(u)): g for (v, u), g in X.items()}
CM = {tuple(k.split("|")): v for k, v in D["CM"].items()}
CM = {(v, int(u)): g for (v, u), g in CM.items()}
UX, UCM = D["UX"], D["UCM"]
assert not D["half_mode"], "Expected full CM mode"

def xr(v, g): return f"x{X[v, g % UX]}"
def wl(v, g): return f"wl{X[v, g % UX]}"
def wh(v, g): return f"wh{X[v, g % UX]}"
def cm(v, g): return f"cm{CM[v, g % UCM]}"
def bml(v, g): return f"bml{CM[v, g % UCM]}"

def op_text(n, g):
    u = g % U
    if n == "lds":
        return f"vldb\t{wl('ds', g)}, [p1], " + ("#-224" if u == 7 else "#32")
    if n == "shds":
        return f"vshuffle\t{xr('dsv', g)}, {xr('ds', g)}, {xr('ds', g)}, r6"
    if n == "lr0":
        return f"vldb\t{wl('r0', g)}, [p5], " + ("m2" if u == 7 else "#32")
    if n == "lr1":
        return f"vldb\t{wl('r1', g)}, [p6], " + ("m2" if u == 7 else "#32")
    if n == "shr":
        return f"vshuffle\t{xr('rz', g)}, {xr('r0', g)}, {xr('r1', g)}, r6"
    if n in ("mvr0", "mvr1"):
        t = int(n[-1])
        src = wl("rz", g) if t == 0 else wh("rz", g)
        return f"vconv.fp32.bf16\t{bml(f't{t}_rzb', g)}, {src}"
    t = int(n[1]); p = f"t{t}_"; k = n[3:]
    if k == "ls0":
        return f"vldb\t{wl(p + 's', g)}, [p0], #32"
    if k == "ls1":
        return f"vldb\t{wh(p + 's', g)}, [p0], " + ("#160" if t == 1 else "#32")
    if k == "shhi":
        return f"vshuffle\t{xr(p + 'sh', g)}, {xr(p + 's', g)}, {xr(p + 's', g)}, r3"
    if k == "shlo":
        return f"vshuffle\t{xr(p + 'sl', g)}, {xr(p + 's', g)}, {xr(p + 's', g)}, r7"
    if k == "uhi":
        return f"vups.s32.s16\t{cm(p + 'ch', g)}, {xr(p + 'sh', g)}, s0"
    if k == "ulo":
        return f"vups.s32.d16\t{cm(p + 'cl', g)}, {xr(p + 'sl', g)}, s0"
    if k == "ahi":
        return f"vadd\t{cm(p + 'ah', g)}, {cm(p + 'ch', g)}, cm0, r1"
    if k == "alo":
        return f"vadd\t{cm(p + 'al', g)}, {cm(p + 'cl', g)}, cm1, r1"
    if k == "fhi":
        return f"vsub.f\t{bml(p + 'fh', g)}, {bml(p + 'ah', g)}, bml0, r8"
    if k == "flo":
        return f"vsub.f\t{bml(p + 'fl', g)}, {bml(p + 'al', g)}, bml1, r8"
    if k == "fa":
        return f"vadd.f\t{bml(p + 'fa', g)}, {bml(p + 'fh', g)}, {bml(p + 'fl', g)}, r8"
    if k == "cfah":
        return f"vconv.bf16.fp32\t{wl(p + 'fat', g)}, {bml(p + 'fa', g)}"
    if k == "mvfah":
        return f"vmov\t{wl(p + 'fap', g)}, {wl(p + 'fat', g)}"
    if k == "rfal":
        # vmsc.f: bm_rf = bm_fa - (wl_fat * 1.0 + wh_fat * 0.0) using x0=[1.0, 0.0]
        return f"vmsc.f\t{bml(p + 'rf', g)}, {bml(p + 'fa', g)}, {xr(p + 'fat', g)}, x0, r9"
    if k == "cfal":
        return f"vconv.bf16.fp32\t{wh(p + 'fap', g)}, {bml(p + 'rf', g)}"
    if k == "my1":
        # y1 = mac_elem_16_2(limbs(fa), bf16_pair(dq, dq), 0)
        return f"vmac.f\t{bml(p + 'y1', g)}, bmh0, {xr(p + 'fap', g)}, x1, r9"
    if k == "cy1h":
        return f"vconv.bf16.fp32\t{wl(p + 'y1t', g)}, {bml(p + 'y1', g)}"
    if k == "mvy1h":
        return f"vmov\t{wl(p + 'y1p', g)}, {wl(p + 'y1t', g)}"
    if k == "ry1l":
        return f"vmsc.f\t{bml(p + 'ry', g)}, {bml(p + 'y1', g)}, {xr(p + 'y1t', g)}, x0, r9"
    if k == "cy1l":
        return f"vconv.bf16.fp32\t{wh(p + 'y1p', g)}, {bml(p + 'ry', g)}"
    if k == "svl":
        src = wl("dsv", g) if t == 0 else wh("dsv", g)
        return f"vmov\t{wl(p + 'sv', g)}, {src}"
    if k == "svh":
        src = wl("dsv", g) if t == 0 else wh("dsv", g)
        return f"vmov\t{wh(p + 'sv', g)}, {src}"
    if k == "mxa":
        return f"vmac.f\t{bml(p + 'xa', g)}, bmh1, {xr(p + 'y1p', g)}, {xr(p + 'sv', g)}, r9"
    if k == "mres":
        # exact fp32 residual add: xa + float(rz[t])
        return f"vadd.f\t{bml(p + 'x2', g)}, {bml(p + 'xa', g)}, {bml(p + 'rzb', g)}, r8"
    if k == "cout":
        src = bml(p + "x2", g) if RES else bml(p + "xa", g)
        return f"vconv.bf16.fp32\t{wl(p + 'out', g)}, {src}"
    if k == "st":
        return f"vst\t{wl(p + 'out', g)}, [p4], #32"
    raise ValueError(n)

# Build exact unrolled timeline of 64 iterations (g = 0..63), plus block updates at end of each block b = 0..6 (and dummy safe at b=7)
N = 64
span_end = (N - 1) * II + max(T.values()) + 1
# Steady-state window for lc=7 blocks (g=8..55 wait: let's find first P-aligned steady cycle!)
# First cycle where ALL ops from g-8..g are present = ceil(max(T.values()) / P) * P
# Wait: since max(T) < P (70 < 144, 77 < 160), steady state starts at Ks = P!
# Then blocks 1..6 (6 * P cycles) are 100% identical steady state? Wait: b=0..7 has 8 blocks -> 7 full P-periods inside hardware loop!
# Check exact total time: Ks = P (prologue), 7 * P (loop: 6 blocks? No, 8*P total iterations + tail!).
Ks = P
TOTAL_LOOP_ITERS = 7   # cycles [P, 8*P)
# Total timeline covers [0, 8*P + span_tail]
tail_end = (N - 1) * II + max(T.values()) + 1
TL = max(tail_end, (TOTAL_LOOP_ITERS + 1) * P)
tl = [{} for _ in range(TL)]

for g in range(N):
    for n, t0 in T.items():
        c = g * II + t0
        sl = SL[n]
        assert sl not in tl[c], f"slot collision c={c} sl={sl} n={n}"
        tl[c][sl] = op_text(n, g)

def place(c_lo, c_hi, slot, instr, desc):
    for c in range(c_lo, c_hi + 1):
        if 0 <= c < TL and slot not in tl[c]:
            tl[c][slot] = instr
            return c
    raise RuntimeError(f"Cannot place {desc} ({slot}) in [{c_lo}, {c_hi}]")

# Place phase-2 block updates inside EACH block boundary b = 0..6 (between block b's u=7 and block b+1's u=0!)
# Also place safe harmless copy in loop period so every period [k*P, (k+1)*P) is IDENTICAL!
# Compute exact offsets relative to block boundary B = (b + 1) * P:
#   Wait: in period [k*P, (k+1)*P) for k=1..7:
#     The u=7 op `n` of block b=k-1 is at c = (8*k - 1)*II + T[n] = k*P - II + T[n].
#     The u=0 op `n` of block b=k   is at c = (8*k)*II + T[n]     = k*P + T[n].
#   Pick ONE fixed relative offset `d` in [0, P-1] that is free in slot `sl` across ALL k=1..7 (and prologue if applicable)!
def place_periodic(d_lo, d_hi, slot, instr, desc, include_b0=False):
    ks = list(range(1, 8))
    for d in range(d_lo, d_hi + 1):
        # d is relative to block start k*P, may be negative (meaning end of previous period!)
        ok = True
        for k in ks:
            c = k * P + d
            if c < 0 or c >= TL or slot in tl[c]:
                ok = False; break
        if ok:
            for k in ks:
                tl[k * P + d][slot] = instr
            # Note: for k=8 (after last block b=7), we don't need to reload; if k=8 is outside loop, fine!
            return d
    raise RuntimeError(f"Cannot place periodic {desc} ({slot}) in d=[{d_lo}, {d_hi}]")

# Note: check mod-P equivalence! We want [P, 2*P) == [2*P, 3*P) == ... == [7*P, 8*P)!
# 1) S pointer update (p0): between u=7 t1_ls1 (d = -II + T["t1_ls1"]) and u=8 t0_ls0 (d = T["t0_ls0"])
#    Careful! Remember t1_ls1 is at d = -II + T["t1_ls1"], t0_ls0 is at d = T["t0_ls0"].
d_ls1 = -II + T["t1_ls1"]
d_ls0 = T["t0_ls0"]
print(f"RES={RES} P={P}: S ptr dead gap d=[{d_ls1 + 1}, {d_ls0 - 1}] (len={d_ls0 - d_ls1 - 1})")
# xor r10, r10, #1 -> sel.eqz r11, r12, r13, r10 -> mov m0, r11 -> paddb [p0], m0
# Note: r12 = m_even (-1920), r13 = m_odd (DIM_M*64 - 2176). Wait: at block 0->1 (b=0 even), r10 starts 0 -> xor->1 -> sel.eqz picks r13?!
# Let's make r10 start 1 -> first xor makes 0 -> sel.eqz picks r12 (-1920) for b=0->1, next xor makes 1 -> sel.eqz picks r13 for b=1->2!
# Use r27 for sel.eqz predicate (AIE2 sel.eqz requires predicate reg r27!)
d1 = place_periodic(d_ls1 - 30, d_ls0 - 5, "X", "xor\tr10, r10, r14", "xor r10")
d1b = place_periodic(d1 + 1, d_ls0 - 4, "M", "mov\tr27, r10", "mov r27")
d2 = place_periodic(d1b + 1, d_ls0 - 3, "X", "sel.eqz\tr11, r12, r13, r27", "sel m0")
d3 = place_periodic(d2 + 1, d_ls0 - 2, "M", "mov\tm0, r11", "mov m0")
d4 = place_periodic(max(d3 + 1, d_ls1 + 1), d_ls0 - 1, "B", "paddb\t[p0], m0", "paddb p0")
# Also need same S-ptr update at k=0->1? Wait: k=1 IS b=0->1! Because:
#   b=0 has g=0..7 -> b=0's t1_ls1 is at 7*II + T["t1_ls1"] = P + d_ls1!
#   b=1 has g=8..15 -> b=1's t0_ls0 is at P + T["t0_ls0"] = P + d_ls0!
#   Wait: k=1..7 covers b=0->1, b=1->2, ..., b=6->7! (7 transitions = ALL 7 block boundaries!!)
print(f"  S-ptr placed at d={[d1, d2, d3, d4]}")

# 2) bias16 (bmh1) update: after u=7 t1_mxa read (d = -II + T["t1_mxa"] + 2) and write completes >= 1 cy before u=8 t0_mxa read (d = T["t0_mxa"] + 2)
#    vlda writes at t+6, so issue <= T["t0_mxa"] + 2 - 7 = T["t0_mxa"] - 5
d_b_lo = -II + T["t1_mxa"] + 3
d_b_hi = T["t0_mxa"] - 5
print(f"  bias16 dead gap issue d=[{d_b_lo}, {d_b_hi}] (len={d_b_hi - d_b_lo + 1})")
db1 = place_periodic(d_b_lo, d_b_hi - 1, "A", "vlda\tamhl1, [p3, #0]", "bias lo")
db2 = place_periodic(db1 + 1, d_b_hi, "A", "vlda\tamhh1, [p3], #32", "bias hi")
print(f"  bias placed at d={[db1, db2]}")

# 3) dq (x1) update: after u=7 t1_my1 read (d = -II + T["t1_my1"]) and completes before u=8 t0_my1 read (d = T["t0_my1"])
d_q_lo = -II + T["t1_my1"] + 1
d_q_hi = T["t0_my1"] - 1
print(f"  dq dead gap d=[{d_q_lo}, {d_q_hi}] (len={d_q_hi - d_q_lo + 1})")
# Stage 16 B dq[0..7] into x2[0..15] well before the dead gap; inside dead gap of x1 use LLVM's exact 3-op dup:
#   vshift x1, x0, x2, r4 (r4=16) -> x1[48..63] = dq
#   vshift x1, x1, x2, r5 (r5=48) -> wl1 = [dq, dq]
#   vmov   wh1, wl1               -> x1  = [dq, dq, dq, dq]
# Note: AIE2 vldb.128 requires [p2, dj0] (no imm post-inc!) -> keep dj0=0 in init, paddb [p2], #16 right after!
dq_st = place_periodic(d_q_lo - 25, d_q_lo - 7, "B", "vldb.128\twl2, [p2, dj0]", "dq stage")
dq_inc = place_periodic(dq_st + 1, d_q_lo - 1, "B", "paddb\t[p2], #16", "dq ptr inc")
dq1 = place_periodic(d_q_lo, d_q_hi - 3, "M", "vshift\tx1, x0, x2, r4", "dq sh16")
dq2 = place_periodic(dq1 + 1, d_q_hi - 2, "M", "vshift\tx1, x1, x2, r5", "dq sh48")
dq3 = place_periodic(dq2 + 1, d_q_hi - 1, "M", "vmov\twh1, wl1", "dq dup wh")
print(f"  dq staged at d={dq_st} (inc {dq_inc}), duped at d={[dq1, dq2, dq3]}")

# Note: Make sure periodic slots sit inside ONE hardware loop period [L0, L0 + P)!
# Pick L0 = P + min(0, d_lo_min) so ALL negative d offsets (from k=1..7) belong inside loop [L0, L0+P),
# WAIT: check! If k=1's negative d is at P + d (which is inside [P, 2*P)?? NO, P + (-5) < P!),
# so set L0 = P - 32 (shifted back so [L0, L0+P) contains every transition k*P + d for k=1..7!).
# Let's pick exact L0 = max(max(T.values()) + 1, ...) shifted so loop contains d_min .. d_min + P - 1!
d_used = [d1, d1b, d2, d3, d4, db1, db2, dq_st, dq_inc, dq1, dq2, dq3]
d_min = min(d_used)
d_max = max(d_used)
assert d_max - d_min < P, f"periodic span {d_max - d_min} >= P={P}"
L0 = P + d_min
# Make sure prologue [0, L0) has NO missing steady-state ops from g >= 8!
# Actually even simpler: compare tl[L0 + c] == tl[L0 + c + P] for all c in [0, P) and all k in 0..5!
# Note: in [L0, L0+P), k=1 transition occurs at P + d (which IS inside [L0, L0+P) because d >= d_min!).
# So loops run for k=1..7 -> 7 iterations = [L0, L0 + 7*P)!
# Double check k=7 transition: 7*P + d <= 7*P + d_min + P - 1 = L0 + 7*P - 1! ALL 7 TRANSITIONS INSIDE LOOP!
# Check equality!
diffs = []
for c in range(P):
    for j in range(1, 7):
        if tl[L0 + c] != tl[L0 + j * P + c]:
            diffs.append((c, j, tl[L0 + c], tl[L0 + j * P + c]))
if diffs:
    print(f"  WARN: {len(diffs)} loop period diffs! first 3:")
    for d in diffs[:3]: print("   ", d)
    # Wait: check which ops differ (usually g=63 boundary if L0+7*P overlaps tail!)
    # If L0+7*P > 64*II, just run 6 loop iterations (k=1..6) and put b=7 tail in epilogue!
    N_LOOP = 6
    diffs6 = [(c, j) for c in range(P) for j in range(1, N_LOOP) if tl[L0 + c] != tl[L0 + j * P + c]]
    assert not diffs6, f"Still diffs with N_LOOP=6: {diffs6[:5]}"
    print(f"  Using N_LOOP={N_LOOP} (0 diffs across all {N_LOOP} periods!)")
else:
    N_LOOP = 7
    print(f"  PERFECT! 0 diffs across all {N_LOOP} periods! L0={L0}, loop=[{L0}, {L0 + N_LOOP*P})")

# Also check if we have a single harmless extra transition? No!
# Emit assembly!
fn = f"k2dq_x{RES}"
if RES == 0:
    # args: p0=S, p1=ds, p2=dq, p3=bias, p4=O, r0=m_odd
    init = [
        "mov\tr12, r16",            # save callee-saved? We don't use r16! Save r12..r15? Wait: we use r10..r14, save r12-r15?
        # Even cleaner: use caller-saved r0..r15, save r12..r15 onto stack OR check AIE2 ABI (r12..r15 callee-saved? In k2x.s only r16 and p6 are saved!)
        # Note in k2x.s: ONLY r16 and p6 were saved! Let's save r12..r15 just in case? Actually in AIE2 ABI r0..r15 are caller-saved? Let's save nothing unnecessary except p6 (RES=1).
    ]
init = []
if RES == 1:
    init.append("mov\tr15, p6")
init += [
    "mov\tr13, r0",              # m_odd = DIM_M * 64 - 2176
    "movxm\tr12, #-1920",         # m_even = -1920
    "mova\tr10, #1",              # odd toggle (starts 1 -> first xor makes 0 -> picks r12!)
    "mova\tr14, #1",              # xor mask 1
    "mova\tr1, #0",               # vadd mode 0
    "mov\ts0, r1",                # vups shift 0
    "mov\tdj0, r1",               # dj0 = 0 for vldb.128 [p2, dj0]
    "mova\tr3, #3",               # vshuffle hi
    "mova\tr7, #2",               # vshuffle lo
    "mova\tr6, #14",              # vshuffle ds/R zip
    "mova\tr8, #28",              # vadd.f/vsub.f mode
    "mova\tr9, #60",              # vmac.f/vmsc.f mode
    "mova\tr4, #16",              # vshift dq 16
    "mova\tr5, #48",              # vshift dq 48
    "movxm\tr11, #21249",         # bf16 0x5301 -> fp32 2^39+2^32
    "vbcst.16\tx0, r11",          # wl0 = 0x5301
    "movxm\tr11, #19201",         # bf16 0x4B01 -> fp32 2^23+2^16
    "vbcst.16\tx2, r11",          # wl2 = 0x4B01
    "movxm\tr11, #16256",         # bf16 1.0
    "nop",
    "vconv.fp32.bf16\tbml0, wl0",
    "vconv.fp32.bf16\tbml1, wl2",
    "vbcst.16\tx0, r11",          # x0 = [1.0, 1.0]
    "vbcst.16\tx2, r1",           # x2 = [0.0, 0.0]
    "vclr\tbmh0",                 # bmh0 = 0.0
    "nop",
    "vmov\twh0, wl2",             # x0 = [1.0 x16, 0.0 x16]!
] + [f"vmov\twh{r}, wl2" for r in D.get("zero_wh_regs", [])] + [
    "vldb.128\twl2, [p2, dj0]",   # load block 0 dq[0..7] into x2[0..15]
    "paddb\t[p2], #16",           # advance dq ptr to block 1
    "vlda\tamhl1, [p3, #0]",      # load block 0 bias lo
    "vlda\tamhh1, [p3], #32",     # load block 0 bias hi
]
if RES == 1:
    init += [
        "mov\tp6, p5",
        "movxm\tm1, #4096",
        "movxm\tm2, #288",
        "paddb\t[p6], m1",        # p6 = R1 = R0 + 8 * 512
    ]
init += [
    "nop", "nop", "nop", "nop", "nop", "nop",
    "vshift\tx1, x0, x2, r4",     # x1[48..63] = dq0
    "vshift\tx1, x1, x2, r5",     # wl1 = [dq0, dq0]
    "nop",
    "vmov\twh1, wl1",             # x1 = [dq0, dq0, dq0, dq0]
]
if RES == 0:
    # Ensure r16 not touched; nothing to restore
    pass

# Wait: make sure `mov r15, p6` doesn't collide with `r15`? Nothing uses `r15`!
# Wait: `r12`..`r14` are NOT modified by `k2dq`, and check AIE2 ABI for `k2dq_x0`: r12..r15?
# Actually in AIE2 LLVM ABI (`k2x.s` saved `r16` and `p6` only), r0..r15 are ALL scratch!
# Wait: save `mov crRnd, #12` / `mov crSat, #1`? Caller (`conv_k2`) already sets conv_even & saturate!

# Emit asm file
out = [
    f'\t.section\t.text.{fn},"ax",@progbits',
    f"\t.globl\t{fn}",
    "\t.p2align\t4",
    f"\t.type\t{fn},@function",
    f"{fn}:",
    f"\tmovxm\tls, #.L{fn}_loop",
    f"\tmovxm\tle, #.L{fn}_end",
    f"\tmova\tr11, #{N_LOOP}",
]
out += ["\t" + s for s in init]
out += ["\tadd.nc\tlc, r11, #0"] + ["\tnop"] * 7

# Prologue [0, L0)
for c in range(L0):
    out.append(bundle(tl[c], False))
out += ["\t.p2align\t4", f".L{fn}_loop:"]
# Loop [L0, L0 + P)
for c in range(P):
    if c == P - 1:
        out.append(f".L{fn}_end:")
    out.append(bundle(tl[L0 + c], True))
# Epilogue [L0 + N_LOOP * P, tail_end)
epi_start = L0 + N_LOOP * P
for c in range(epi_start, tail_end):
    out.append(bundle(tl[c], False))

# Wait for last vst to drain? (6 cycles) + restore p6
out += ["\tnop"] * 6
if RES == 1:
    out.append("\tmov\tp6, r15")
out += ["\tret lr"] + ["\tnop"] * 5 + [f".Lfunc_end_{fn}:", f"\t.size\t{fn}, .Lfunc_end_{fn}-{fn}"]

# Check `r11` clobber: `add.nc lc, r11, #0` happens BEFORE `mov r11, ...` inside the loop — safe!
# Check `init` line `vmov wh0, wl2` happens after `vbcst.16 x2, r1` (t+1) — wait, put 1 nop between `vbcst x2` and `vmov wh0, wl2`? There are 6 nops! SAFE!
# Check `vconv.fp32.bf16 bml0, wl0` happens after `vbcst x0, r4` — let's add 1 nop after `vbcst x2, r5` just to be 100% safe against read-write latency!
# Wait for last vmov wh1, wl1 (1 nop) before loop prologue reads x1, and check vbcst x2 -> vconv!
for idx, line in enumerate(out):
    if line == "\tvbcst.16\tx2, r11":
        out.insert(idx + 1, "\tnop")
        break

path = f"{fn}.s"
open(path, "w", newline="\n").write("\n".join(out) + "\n")
print(f"Wrote {path}: {len(out)} lines, L0={L0}, P={P}, N_LOOP={N_LOOP}, epi={tail_end - epi_start}, total_cycles={L0 + N_LOOP * P + (tail_end - epi_start) + len(init) + 22}")

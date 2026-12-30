# k2dq_u2_gen.py: ultra-compact U=2 single-block hardware-loop generator for k2dq<RES, false>
# Fits BOTH k2dq_u2_x0 (RES=0) and k2dq_u2_x1 (RES=1) INSIDE the shared 16 KB core PM (< k2d 1,840 B combined!).
#
# Structure per function:
#   outer block loop b = 0..7 (jnz):
#     - loads block b's dq (16 B + vshift 16/48 + vmov wh, wl) and bias16 (amhl1 + amhh1)
#     - runs ONE U=2 hardware loop (lc = 6, 2*II bundles = ~600 B!):
#         iters k=0,1: pipeline fill (writes harmless garbage to 256 B stack scratch)
#         iter  k=2  : branchless sel.nez jumps p4 -> O + 512*b!
#         iters k=2..5: exact g=0..7 (8 stores = 512 B) to O + 512*b!
#     - updates S pointer p0 (even/odd stride), R pointers p5/p6 (+288 B), O pointer r_o (+512 B).
#
# Run: RES=0 II=18 python3 k2dq_u2_gen.py
#      RES=1 II=21 python3 k2dq_u2_gen.py
import os, sys, json
from ortools.sat.python import cp_model
import expsched
from expsched import modsched, color, NOP

RES = int(os.environ.get("RES", "0"))
II = int(os.environ.get("II", "21" if RES else "18"))
expsched.TL = int(os.environ.get("TL", "60"))

def bundle(d, full):
    if not full: return "\t" + ("\t;\t".join(d[s] for s in "BASXMV" if s in d) or "nop")
    if "M" not in d and "X" not in d:
        return "\t" + "\t;\t".join([d.get("B", "nopb"), d.get("A", "nopa"), d.get("S", "nops"), "nopxm", d.get("V", "nopv")])
    return "\t" + "\t;\t".join(d.get(s, NOP[s]) for s in "BASXMV")

# Build IR with exact llvm-aie slots (vconv.bf16=S, vups=M, vconv.fp32=M)
ops, deps, seq = {}, [], []
ops["lds"] = "B"; ops["shds"] = "M"; deps.append(("lds", "shds", 7))
for t in (0, 1):
    p = f"t{t}_"
    ops[p + "ls0"] = "B"; ops[p + "ls1"] = "B"
    ops[p + "shhi"] = "M"; ops[p + "shlo"] = "M"
    deps += [(p + "ls0", p + "shhi", 7), (p + "ls1", p + "shhi", 7),
             (p + "ls0", p + "shlo", 7), (p + "ls1", p + "shlo", 7)]
    ops[p + "uhi"] = "M"; ops[p + "ulo"] = "M"
    deps += [(p + "shhi", p + "uhi", 2), (p + "shlo", p + "ulo", 2)]
    ops[p + "ahi"] = "V"; ops[p + "alo"] = "V"
    deps += [(p + "uhi", p + "ahi", 1), (p + "ulo", p + "alo", 1)]
    ops[p + "fhi"] = "V"; ops[p + "flo"] = "V"; ops[p + "fa"] = "V"
    deps += [(p + "ahi", p + "fhi", 3), (p + "alo", p + "flo", 3),
             (p + "fhi", p + "fa", 3), (p + "flo", p + "fa", 3)]
    ops[p + "cfah"] = "S"; ops[p + "mvfah"] = "M"; ops[p + "rfal"] = "V"; ops[p + "cfal"] = "S"
    deps += [(p + "fa", p + "cfah", 6), (p + "cfah", p + "mvfah", 2), (p + "cfah", p + "rfal", 2),
             (p + "fa", p + "rfal", 3), (p + "rfal", p + "cfal", 6), (p + "mvfah", p + "cfal", 0)]
    ops[p + "my1"] = "V"
    deps += [(p + "mvfah", p + "my1", 2), (p + "cfal", p + "my1", 2)]
    ops[p + "cy1h"] = "S"; ops[p + "mvy1h"] = "M"; ops[p + "ry1l"] = "V"; ops[p + "cy1l"] = "S"
    deps += [(p + "my1", p + "cy1h", 6), (p + "cy1h", p + "mvy1h", 2), (p + "cy1h", p + "ry1l", 2),
             (p + "my1", p + "ry1l", 3), (p + "ry1l", p + "cy1l", 6), (p + "mvy1h", p + "cy1l", 0)]
    ops[p + "svl"] = "M"; ops[p + "svh"] = "M"
    deps += [("shds", p + "svl", 1), ("shds", p + "svh", 1)]
    ops[p + "mxa"] = "V"
    deps += [(p + "mvy1h", p + "mxa", 2), (p + "cy1l", p + "mxa", 2),
             (p + "svl", p + "mxa", 2), (p + "svh", p + "mxa", 2)]
    last_acc = p + "mxa"
    if RES:
        ops[p + "mres"] = "V"
        deps += [(last_acc, p + "mres", 3), (f"mvr{t}", p + "mres", 3)]
        last_acc = p + "mres"
    ops[p + "cout"] = "S"; ops[p + "st"] = "S"
    deps += [(last_acc, p + "cout", 6), (p + "cout", p + "st", 2)]

seq.append(("t0_ls0", "t0_ls1", "t1_ls0", "t1_ls1"))
seq.append(("t0_st", "t1_st"))
if RES:
    ops["lr0"] = "B"; ops["lr1"] = "B"; ops["shr"] = "M"
    ops["mvr0"] = "M"; ops["mvr1"] = "M"
    seq.append(("lr0", "lr1"))
    deps += [("lr0", "shr", 7), ("lr1", "shr", 7), ("shr", "mvr0", 1), ("shr", "mvr1", 1)]

# Keep schedule compact so fill = EXACTLY 2 U=2 iters (t_st >= 2*2*II? Wait: t0_st >= 0 -> shift so t0_st in [2*P, 3*P)!)
# Even easier: reserve 0 blockers for dq/bias (they load OUTSIDE the loop in outer block loop!).
# Reserve ONLY 1 tiny M slot + 2 X slots per U=2 loop for the branchless p4 switch (once per U=2 loop!):
#   add r10, r10, r14 (X)
#   eq  r27, r10, r15 (X)
#   mov r11, p4       (M)
#   sel.nez r11, r12, r11, r27 (X)
#   mov p4, r11       (M)
# Wait: we can put p4-switch at the END of the U=2 loop (wait: 2*II has >= 2 free M slots even at II=18 (2*18 - 2*17 = 2) and II=21 (2*21 - 2*20 = 2)!).
# Reserve 2 guaranteed free M slots in the store gap [t1_st - II + 1, t0_st - 1] for branchless p4 switch!
ops["_sw1"] = "M"; ops["_sw2"] = "M"
deps += [("t0_st", "t1_st", 1), ("t1_st", "_sw1", 1), ("_sw1", "_sw2", 2), ("_sw2", "t0_st", 1 - II)]
r = modsched(ops, deps, II, H=4 * II + 16, seq=seq, minimize=lambda t: sum(t[b] - t[a] - l for a, b, l in deps if not a.startswith("_sw") and not b.startswith("_sw")))
assert r, "NO schedule found!"
T, SL, st, objv = r
sw_m = (T.pop("_sw1") - II, T.pop("_sw2") - II)
SL.pop("_sw1"); SL.pop("_sw2"); ops.pop("_sw1"); ops.pop("_sw2")
t0 = min(T.values())
T = {n: t - t0 for n, t in T.items()}
span = max(T.values()) + 1
print(f"RES={RES} II={II} {st}: span={span}, t0_st={T['t0_st']}, t1_st={T['t1_st']}, sw_m={(sw_m[0]-t0, sw_m[1]-t0)}")

first = lambda *a: min(T[x] for x in a)
last = lambda *a: max(T[x] for x in a)

# Inclusive register intervals (+1)
xv = {
    "ds": (T["lds"] + 6, T["shds"] + 2),
    "dsv": (T["shds"] + 1, last("t0_svl", "t0_svh", "t1_svl", "t1_svh") + 2),
}
if RES:
    xv["r0"] = (T["lr0"] + 6, T["shr"] + 2)
    xv["r1"] = (T["lr1"] + 6, T["shr"] + 2)
    xv["rz"] = (T["shr"] + 1, last("mvr0", "mvr1") + 2)
for t in (0, 1):
    p = f"t{t}_"
    xv[p + "s"] = (T[p + "ls0"] + 6, last(p + "shhi", p + "shlo") + 2)
    xv[p + "sh"] = (T[p + "shhi"] + 1, T[p + "uhi"] + 1)
    xv[p + "sl"] = (T[p + "shlo"] + 1, T[p + "ulo"] + 1)
    xv[p + "fap"] = (first(p + "mvfah", p + "cfal") + 1, T[p + "my1"] + 1)
    xv[p + "y1p"] = (first(p + "mvy1h", p + "cy1l") + 1, T[p + "mxa"] + 1)
    xv[p + "sv"] = (first(p + "svl", p + "svh") + 1, T[p + "mxa"] + 1)
    xv[p + "out"] = (T[p + "cout"] + 1, T[p + "st"] + 1)
tmp_xv = {f"t{t}_{k}": (T[f"t{t}_c{'fa' if k=='fat' else 'y1'}h"] + 1,
                        last(f"t{t}_mv{'fa' if k=='fat' else 'y1'}h", f"t{t}_r{'fa' if k=='fat' else 'y1'}l") + 1)
          for t in (0, 1) for k in ("fat", "y1t")}

cmv = {}
for t in (0, 1):
    p = f"t{t}_"
    cmv[p + "ch"] = (T[p + "uhi"] + 3, T[p + "ahi"] + 3)
    cmv[p + "cl"] = (T[p + "ulo"] + 3, T[p + "alo"] + 3)
    cmv[p + "ah"] = (T[p + "ahi"] + 4, T[p + "fhi"] + 3)
    cmv[p + "al"] = (T[p + "alo"] + 4, T[p + "flo"] + 3)
    cmv[p + "fh"] = (T[p + "fhi"] + 4, T[p + "fa"] + 3)
    cmv[p + "fl"] = (T[p + "flo"] + 4, T[p + "fa"] + 3)
    cmv[p + "fa"] = (T[p + "fa"] + 4, max(T[p + "cfah"], T[p + "rfal"] + 2) + 1)
    cmv[p + "rf"] = (T[p + "rfal"] + 4, T[p + "cfal"] + 1)
    cmv[p + "y1"] = (T[p + "my1"] + 4, max(T[p + "cy1h"], T[p + "ry1l"] + 2) + 1)
    cmv[p + "ry"] = (T[p + "ry1l"] + 4, T[p + "cy1l"] + 1)
    if RES:
        cmv[p + "rzb"] = (T[f"mvr{t}"] + 1, T[p + "mres"] + 3)
        cmv[p + "xa"] = (T[p + "mxa"] + 4, T[p + "mres"] + 3)
        cmv[p + "x2"] = (T[p + "mres"] + 4, T[p + "cout"] + 1)
    else:
        cmv[p + "xa"] = (T[p + "mxa"] + 4, T[p + "cout"] + 1)

# Color with x3..x4 reserved for wh=0 temps, x2 unused (or free inside loop for dq staging outside!)
for nt in (1, 2, 3):
    XT = color(tmp_xv, 2, II, list(range(3, 3 + nt)))
    if XT:
        rem_x = list(range(3 + nt, 12))
        break
assert XT, "tmp_xv coloring failed"
X = color(xv, 2, II, rem_x)
assert X, f"X coloring failed (rem_x={len(rem_x)})"
X.update(XT)
zero_wh_regs = sorted(set(XT.values()))
CM = color(cmv, 2, II, list(range(2, 9)))
assert CM, "CM coloring failed"
print(f"  Colored OK! zero_wh={zero_wh_regs}, rem_x={len(rem_x)}")

P = 2 * II
# Kernel-only steady-state modulo loop of length P = 2*II!
# For a block of 8 iterations (g = 0..7):
#   fill_g = ceil(max(T.values()) / P) * 2   (number of warm-up g's before g=0's t0_st is valid!)
# Wait: compute exact first iteration k_real where ALL ops of g=0..7 have valid inputs!
# We run K_FILL + 4 iterations of the P-cycle loop!
# Specifically, cycle c in [0, P) emits op n from iteration g such that (c - T[n]) % II == 0 (u = (c - T[n]) // II mod 2).
# Wait: for p4 switching cleanly!
#   Notice `t0_st` and `t1_st` of g=0 fire at global cycle T["t0_st"] and T["t1_st"]!
#   If we shift the loop start Ks so that:
#     Ks = k_shift * P where Ks > T["t0_st"]
#   Then the loop runs iterations of P cycles:
#     - Real g=0..7 start issuing their t0_ls0 at global cycle g_off*II + T["t0_ls0"],
#       and emit their stores t0_st at global cycle g_off*II + T["t0_st"]!
#   To make p4 switch with ZERO branches inside the loop:
#     Put the p4-switch right BEFORE the first store of each loop iteration (cycle c_sw = (T["t0_st"] - 1) % P)!
#     Wait: if t0_st % P != 0, we just pick loop phase c_start = T["t0_st"] % P!
#     Then in EVERY iteration j = 0, 1, 2, ... of the loop:
#       - Iteration j contains EXACTLY 2 pairs of stores: (g_j, t0_st), (g_j, t1_st), (g_j+1, t0_st), (g_j+1, t1_st)!
#       - The FIRST store of iteration j happens at offset 0 of iteration j!
#       - Let g_first = (j * 2) - g_pad! For j < j_real (fill): garbage writes to 256 B stack scratch!
#       - At j == j_real: p4 switches from scratch to O + 512 * b (EXACTLY 1 cycle before g=0's t0_st)!
#       - Wait: the easiest way to avoid ANY wraparound between t0_st and p4-switch is to simply run:
#           PROLOGUE = fill cycles [0, Ks) (no p4 switch, p4 writes to scratch!) -> NO, that adds code size!
#           Instead, run the SINGLE P-cycle loop for (j_real + 4) iterations with:
#             - p4 initialized to scratch (256 B on stack, valid for 2*2=4 garbage pairs = 256 B!)
#             - Wait: if t0_st and t1_st fall in the same loop iteration j, AND g=0's t0_st is at offset c_st0 = (T["t0_st"] - c_start) % P = 0:
#               g=0..7 emit ALL 8 pairs (512 B) cleanly in j = j_real, j_real+1, j_real+2, j_real+3!
#     Let's compute the EXACT (c_start, j_real, j_tot) in Python and assert g=0..7 map 1:1 to [O, O+512)!

def xr(v, u): return f"x{X[v, u % 2]}"
def wl(v, u): return f"wl{X[v, u % 2]}"
def wh(v, u): return f"wh{X[v, u % 2]}"
def cm(v, u): return f"cm{CM[v, u % 2]}"
def bml(v, u): return f"bml{CM[v, u % 2]}"

def op_text(n, u):
    if n == "lds":   return f"vldb\t{wl('ds', u)}, [p1], #32"
    if n == "shds":  return f"vshuffle\t{xr('dsv', u)}, {xr('ds', u)}, {xr('ds', u)}, r6"
    if n == "lr0":   return f"vldb\t{wl('r0', u)}, [p5], #32"
    if n == "lr1":   return f"vldb\t{wl('r1', u)}, [p6], #32"
    if n == "shr":   return f"vshuffle\t{xr('rz', u)}, {xr('r0', u)}, {xr('r1', u)}, r6"
    if n in ("mvr0", "mvr1"):
        t = int(n[-1])
        return f"vconv.fp32.bf16\t{bml(f't{t}_rzb', u)}, {wl('rz', u) if t == 0 else wh('rz', u)}"
    t = int(n[1]); p = f"t{t}_"; k = n[3:]
    if k == "ls0":   return f"vldb\t{wl(p + 's', u)}, [p0], #32"
    if k == "ls1":   return f"vldb\t{wh(p + 's', u)}, [p0], #160" if t == 1 else f"vldb\t{wh(p + 's', u)}, [p0], #32"
    if k == "shhi":  return f"vshuffle\t{xr(p + 'sh', u)}, {xr(p + 's', u)}, {xr(p + 's', u)}, r3"
    if k == "shlo":  return f"vshuffle\t{xr(p + 'sl', u)}, {xr(p + 's', u)}, {xr(p + 's', u)}, r7"
    if k == "uhi":   return f"vups.s32.s16\t{cm(p + 'ch', u)}, {xr(p + 'sh', u)}, s0"
    if k == "ulo":   return f"vups.s32.d16\t{cm(p + 'cl', u)}, {xr(p + 'sl', u)}, s0"
    if k == "ahi":   return f"vadd\t{cm(p + 'ah', u)}, {cm(p + 'ch', u)}, cm0, r1"
    if k == "alo":   return f"vadd\t{cm(p + 'al', u)}, {cm(p + 'cl', u)}, cm1, r1"
    if k == "fhi":   return f"vsub.f\t{bml(p + 'fh', u)}, {bml(p + 'ah', u)}, bml0, r8"
    if k == "flo":   return f"vsub.f\t{bml(p + 'fl', u)}, {bml(p + 'al', u)}, bml1, r8"
    if k == "fa":    return f"vadd.f\t{bml(p + 'fa', u)}, {bml(p + 'fh', u)}, {bml(p + 'fl', u)}, r8"
    if k == "cfah":  return f"vconv.bf16.fp32\t{wl(p + 'fat', u)}, {bml(p + 'fa', u)}"
    if k == "mvfah": return f"vmov\t{wl(p + 'fap', u)}, {wl(p + 'fat', u)}"
    if k == "rfal":  return f"vmsc.f\t{bml(p + 'rf', u)}, {bml(p + 'fa', u)}, {xr(p + 'fat', u)}, x0, r9"
    if k == "cfal":  return f"vconv.bf16.fp32\t{wh(p + 'fap', u)}, {bml(p + 'rf', u)}"
    if k == "my1":   return f"vmac.f\t{bml(p + 'y1', u)}, bmh0, {xr(p + 'fap', u)}, x1, r9"
    if k == "cy1h":  return f"vconv.bf16.fp32\t{wl(p + 'y1t', u)}, {bml(p + 'y1', u)}"
    if k == "mvy1h": return f"vmov\t{wl(p + 'y1p', u)}, {wl(p + 'y1t', u)}"
    if k == "ry1l":  return f"vmsc.f\t{bml(p + 'ry', u)}, {bml(p + 'y1', u)}, {xr(p + 'y1t', u)}, x0, r9"
    if k == "cy1l":  return f"vconv.bf16.fp32\t{wh(p + 'y1p', u)}, {bml(p + 'ry', u)}"
    if k == "svl":   return f"vmov\t{wl(p + 'sv', u)}, {wl('dsv', u) if t == 0 else wh('dsv', u)}"
    if k == "svh":   return f"vmov\t{wh(p + 'sv', u)}, {wl('dsv', u) if t == 0 else wh('dsv', u)}"
    if k == "mxa":   return f"vmac.f\t{bml(p + 'xa', u)}, bmh1, {xr(p + 'y1p', u)}, {xr(p + 'sv', u)}, r9"
    if k == "mres":  return f"vadd.f\t{bml(p + 'x2', u)}, {bml(p + 'xa', u)}, {bml(p + 'rzb', u)}, r8"
    if k == "cout":  return f"vconv.bf16.fp32\t{wl(p + 'out', u)}, {bml(p + 'x2' if RES else p + 'xa', u)}"
    if k == "st":    return f"vst\t{wl(p + 'out', u)}, [p4], #32"
    raise ValueError(n)

# Align the start of the P-cycle loop so `t0_st` of u=0 is at offset `P - 1`?
# Even simpler: emit loop body at global phases [0, P) shifted by `c0` so that:
#   - `t0_st` of g=0 happens at cycle `c_st0 = (T["t0_st"] - c0) % P`
#   - Choose `c0 = (T["t0_st"] - 1) % P` -> NO! Choose `c0 = T["t0_st"] % P`,
#     then t0_st(u=0) is at offset 0 of loop, t1_st(u=0) is at offset T["t1_st"] - T["t0_st"] > 0!
#   - Wait: we want the `p4` switch at `offset 0` and ALL stores at `offset >= 1` -> just pick `c0 = (T["t0_st"] - 5) % P`!
#     Wait: verify `t0_st(u=0)` and `t1_st(u=0)` and `t0_st(u=1)` and `t1_st(u=1)` ALL fall inside [5, P-1]!
c0 = (T["t0_st"] - 0) % P
# Find exact first `g0_start`: wait, make loop cover ONE exact block of `u=0..1`!
# Better: emit TWO tiny pieces:
#   1. A tiny 1-line `p0/p1/p5/p6` rewind? No!
#   2. Actually: keep `S_b` pointer, `ds_b` pointer, `R0_b`, `R1_b` in outer loop!
#      Every block b runs `N_IT` iterations of the `P`-cycle loop (`2 * N_IT` g's)!
#      During the `g_fill = ceil(T["t0_st"] / II)` warmup g's, `p0/p1/p5/p6` read SAFE readable memory (start `S` at `S_b` and only read `g=0..7`? Wait: if `p0` reads past `S_b + 7*256`, it's harmless read from L1!).
#      NO — to guarantee `g=0` is at the exact right `S_b` offset without rewinding:
#        Start the loop at `g_start` where `g_ls0` for `g=0` occurs at loop step `0`,
#        so `p0 = S_b`, `p1 = ds_base`, `p5 = R0_b`, `p6 = R1_b`,
#        and run `lc = 4 + K_DRAIN` iterations (4 real + K_DRAIN tail iterations)!
#      In that order (`g=0` starts at `k=0`!), there is **NO** warmup garbage for `p0/p1/p5/p6`!
#      Instead, `g=0`..`g=7` write their stores at global cycles `T["t0_st"] .. T["t1_st"] + 7*II`!
#      The FIRST `k_skip = T["t0_st"] // P` iterations write garbage (to `scratch` on stack),
#      and iteration `k_skip` switches `p4` to `O + 512*b` right before `g=0`'s `t0_st`!
#
# Trace exact c0 for `g=0` issuing its FIRST op (`t0_ls0` / `lds` / `lr0`) at cycle `0`:
#   min(T) == 0, so `g=0` issues its earliest op at `0`!
#   Wait: `p4` switch happens strictly before `T["t0_st"]`!
#   At `T["t0_st"] = 76`, `P = 36`:
#     - `k = 0` (`[0, 36)`): 2 garbage store-pairs (`128 B` into scratch!)
#     - `k = 1` (`[36, 72)`): 2 garbage store-pairs (`128 B` into scratch!)
#     - `k = 2` (`[72, 108)`): **AT `72 + off` (< `76`), switch `p4` to `O + 512*b`!**
#       Then `76` (`g=0 t0_st`), `...` write to `O + 512*b`!
#   WAIT A SECOND! Check where `g=0`'s `t0_st` and `g=-1`'s `t1_st` fall!
#   Let's pick `c_shift` (adding `c_shift` nop cycles to `T`, i.e., `T[n] += c_shift`) so that:
#     `t0_st % P == 6` AND `t1_st % P > 6` AND `t1_st + II < (k_skip + 1) * P`!
#   Then the `p4` switch at `offset 0..5` runs STRICTLY AFTER `g=-1`'s `t1_st` AND STRICTLY BEFORE `g=0`'s `t0_st`!
#   Wait: check that `t0_st(u=0)` and `t1_st(u=0)` satisfy `(t1_st - t0_st) < P - 6` -> always true (~2..10 cycles)!
#   AND wait: `g=-1`'s `t1_st` is at `T["t1_st"] - II` — just ensure `t0_st` of `g=0` is right after `k_skip * P + 5`!

# Wait: shifting ALL T[n] by `s` simply moves the loop window! Find `s` in [0, P-1] where:
#   - `g=0` `t0_st` lands at `(k * P + off_st0)` with `6 <= off_st0 < P`
#   - `g=0` `t1_st` lands inside the same `u=0` (or after `off_st0`)
#   - `g=-1` `t1_st` lands BEFORE `k * P` (i.e., `T["t1_st"] - II < k * P`, NOT inside `[k*P, k*P + off_st0)`)!
# Try ALL valid phase shifts `s` and pick the first one that fits BOTH the p4-switch (1 X, 1 X, 1 M, 1 X, 1 M) AND clean store separation!
def find_slot(body_cur, lo, hi, sl):
    for c in range(lo, hi + 1):
        if sl not in body_cur[c]:
            return c
    return None

picked = None
for s in range(P):
    ts0 = T["t0_st"] + s
    ts1 = T["t1_st"] + s
    k_sw = ts0 // P
    sw_hi = ts0 - k_sw * P - 1
    if sw_hi < 4 or (ts1 - II) >= k_sw * P:
        continue
    # Build candidate body shifted by s
    bcur = [{} for _ in range(P)]
    for n, t in T.items():
        for u in range(2):
            c = (t + s + u * II) % P
            bcur[c][SL[n]] = op_text(n, u)
    # Search for c1(X) < c2(X), c3(M), max(c2,c3) < c4(X) < c5(M) <= sw_hi
    # Place p4-switch: check exact gap size (needs 5 cycles between prev_t1 and ts0!)
    # Search c3(M) < c5(M) inside [0, sw_hi], and c1(X) < c2(X) < c4(X) < c5
    c3 = find_slot(bcur, 0, sw_hi - 2, "M")
    if c3 is None: continue
    c5 = find_slot(bcur, c3 + 2, sw_hi, "M")
    if c5 is None: continue
    c1 = find_slot(bcur, 0, c5 - 2, "X")
    if c1 is None: continue
    c2 = find_slot(bcur, c1 + 1, c5 - 1, "X")
    if c2 is None: continue
    c4 = find_slot(bcur, max(c2, c3) + 1, c5 - 1, "X")
    if c4 is None: continue
    picked = (s, k_sw, ts0, ts1, sw_hi, bcur, (c1, c2, c3, c4, c5))
    break

assert picked is not None, f"Could not place p4-switch for II={II} (t0_st={T['t0_st']}, t1_st={T['t1_st']})"
s_shift, k_sw, ts0, ts1, sw_hi, body, (c1, c2, c3, c4, c5) = picked
T = {n: t + s_shift for n, t in T.items()}
last_store = max(T["t0_st"], T["t1_st"]) + 7 * II
N_IT = (last_store // P) + 1
body[c1]["X"] = "add\tr10, r10, r14"
body[c2]["X"] = "eq\tr27, r10, r15"
body[c3]["M"] = "mov\tr11, p4"
body[c4]["X"] = "sel.nez\tr11, r12, r11, r27"
body[c5]["M"] = "mov\tp4, r11"
print(f"  s_shift={s_shift}, k_sw={k_sw}, N_IT={N_IT}, last_store={last_store} < {N_IT * P}, p4-switch={[c1, c2, c3, c4, c5]} (sw_hi={sw_hi})")

fn = f"k2dq_u2_x{RES}"
# Args:
#   x0: (p0=S, p1=ds, p2=dq, p3=bias, p4=O, r0=m_odd)
#   x1: (p0=S, p1=ds, p2=dq, p3=bias, p4=O, p5=R0, r0=m_odd)
# Outer block loop b = 0..7!
# Stack layout: reserve 256 B scratch buffer at [sp, sp+256) (AIE2 sp grows UP, 32 B aligned!).
# Saved regs: p6 (in r16? No, save p6/p7 on stack? Actually save p6 in r16 and r16? Wait: keep it super clean with stack save!).
init = [
    "st\tr16, [sp, #0]",            # save r16 (if callee-saved)
    "st\tp6, [sp, #4]",             # save p6
    "paddb\t[sp], #32",             # sp -> scratch[0..256) (aligned to 32 B!)
    "mov\tr16, sp",                 # r16 = scratch base (256 B!)
    "paddb\t[sp], #256",            # allocate 256 B scratch on stack!
    "mov\tr13, r0",                 # m_odd = DIM_M * 64 - 2176
    "movxm\tr12, #-1920",           # wait: r12 holds current O_b! Use p7? No, keep O_b in r12 and m_even in r13? Save m_even/m_odd via stack!
]
# Wait: cleanest scalar register allocation (100% conflict-free!):
#   r10 = inner loop counter k (0..N_IT)
#   r11 = tmp
#   r12 = current O_b pointer (O + 512*b)
#   r13 = saved S_b base? Even easier: keep S_even_base in [sp_save+8], or just use p0!
#   r14 = 1 (inc)
#   r15 = k_sw + 1
#   r16 = scratch base (sp_orig + 32)
#   m0  = 512 (O/R stride), m1 = 4096 (R1 offset), m2 = 288 (R block stride), m3 = 0 (dj0)
#   r0  = m_odd (saved in [sp_save+8]), r_b = saved in [sp_save+12] (outer block counter 0..7)
#   r1=0, r3=3, r4=16, r5=48, r6=14, r7=2, r8=28, r9=60, s0=0, dj0=0
init = [
    "st\tr16, [sp, #0]",
    "st\tp6, [sp, #4]",
    "st\tr0, [sp, #8]",             # m_odd
    "movxm\tr1, #0",
    "st\tr1, [sp, #12]",            # b = 0
    "paddb\t[sp], #32",             # sp -> 256 B scratch
    "mov\tr16, sp",                 # r16 = scratch base (32 B aligned!)
    "paddb\t[sp], #256",            # allocate 256 B scratch
    "mov\tr12, p4",                 # r12 = O_b (starts at O)
    "mov\tr14, #1",
    f"mova\tr15, #{k_sw + 1}",
    "mov\ts0, r1",
    "mov\tdj0, r1",
    "mova\tr3, #3",
    "mova\tr7, #2",
    "mova\tr6, #14",
    "mova\tr8, #28",
    "mova\tr9, #60",
    "mova\tr4, #16",
    "mova\tr5, #48",
    "movxm\tr11, #21249",           # bf16 0x5301
    "vbcst.16\tx0, r11",
    "movxm\tr11, #19201",           # bf16 0x4B01
    "vbcst.16\tx2, r11",
    "movxm\tr11, #16256",           # bf16 1.0
    "nop",
    "vconv.fp32.bf16\tbml0, wl0",
    "vconv.fp32.bf16\tbml1, wl2",
    "vbcst.16\tx0, r11",
    "vbcst.16\tx2, r1",
    "vclr\tbmh0",
    "nop",
    "vmov\twh0, wl2",
] + [f"vmov\twh{r}, wl2" for r in zero_wh_regs] + [
    "movxm\tm0, #512",
]
if RES == 1:
    init += [
        "mov\tp6, p5",
        "movxm\tm1, #4096",
        "paddb\t[p6], m1",
    ]
init += [
    f"movxm\tls, #.L{fn}_loop",
    f"movxm\tle, #.L{fn}_end",
    "mov\tm3, p0",                 # save S_0 base? Wait: m3 is mod reg (20-bit)! Use [sp-272] stack slot instead!
]
# Count how many times each pointer (p0, p1, p5/p6) is post-incremented in loop[0 .. T[load] - 1]
# BEFORE g=0's own load executes! Compensate initial pointer offset in blk header so g=0 hits exact base!
# Wait: easier & 100% exact — simulate which g's loads fire in c < T[load]:
pre_p0 = sum(32 if n in ("t0_ls0", "t0_ls1", "t1_ls0") else 160
             for n in ("t0_ls0", "t0_ls1", "t1_ls0", "t1_ls1")
             for c in range(T[n]) if (c - T[n]) % II == 0)
pre_p1 = sum(32 for c in range(T["lds"]) if (c - T["lds"]) % II == 0)
pre_pr = sum(32 for c in range(T["lr0"]) if (c - T["lr0"]) % II == 0) if RES else 0
print(f"  pre-g0 ptr compensation: p0-={pre_p0}, p1-={pre_p1}, p5/p6-={pre_pr}")

# Wait: make sure negative offset fits in paddb [-256, 255] (use movxm m1 if >255!)
# Save p1 (ds base) and p0 (current S_b) cleanly on stack ([sp - 288] = original sp!):
init[-1] = "nop"
init += [
    "st\tp0, [sp, #-272]",          # save S_b base!
    "st\tp1, [sp, #-268]",          # save ds base!
]
if RES == 1:
    init += [
        "st\tp5, [sp, #-264]",      # save R0_b base!
        "st\tp6, [sp, #-260]",      # save R1_b base!
    ]

# Per-block header (.L{fn}_blk):
blk = [
    f".L{fn}_blk:",
    "\tlda\tp0, [sp, #-272]",       # reload S_b
    "\tlda\tp1, [sp, #-268]",       # reload ds_base
    "\tvldb.128\twl2, [p2, dj0]",   # load dq_b (16 B)
    "\tpaddb\t[p2], #16",
    "\tvlda\tamhl1, [p3, #0]",      # load bias_b lo
    "\tvlda\tamhh1, [p3], #32",     # load bias_b hi
]
if pre_p0:
    blk += [f"\tmovxm\tm1, #{-pre_p0}", "\tpaddb\t[p0], m1"]
if pre_p1:
    blk += [f"\tmovxm\tm1, #{-pre_p1}", "\tpaddb\t[p1], m1"]
if RES == 1:
    blk += [
        "\tlda\tp5, [sp, #-264]",   # reload R0_b
        "\tlda\tp6, [sp, #-260]",   # reload R1_b
    ]
blk += [
    "\tmov\tp4, r16",               # p4 = 256 B scratch buffer!
    "\tmova\tr10, #0",              # k = 0
    f"\tmova\tr11, #{N_IT}",
    "\tadd.nc\tlc, r11, #0",
    "\tnop", "\tnop", "\tnop", "\tnop",
]
if RES == 1 and pre_pr:
    blk += [f"\tmovxm\tm1, #{-pre_pr}", "\tpaddb\t[p5], m1", "\tpaddb\t[p6], m1"]
blk += [
    "\tvshift\tx1, x0, x2, r4",     # x1[48..63] = dq_b (loads already landed after 7 cycles!)
    "\tvshift\tx1, x1, x2, r5",     # wl1 = [dq_b, dq_b]
    "\tnop",
    "\tvmov\twh1, wl1",             # x1 = [dq_b, dq_b, dq_b, dq_b]
    "\t.p2align\t4",
    f".L{fn}_loop:",
]

for c in range(P):
    if c == P - 1:
        blk.append(f".L{fn}_end:")
    blk.append(bundle(body[c], True))

# Per-block tail: advance O_b (+512), S_b (+128 if b even, else +DIM_M*64 - 128), R0_b/R1_b (+512), loop b=0..7!
blk += [
    "\tnop", "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",   # drain last vst
    "\tlda\tr11, [sp, #-276]",      # b (original sp+12 = sp-288+12 = sp-276!)
    "\tlda\tr10, [sp, #-280]",      # m_odd (sp-288+8 = sp-280!)
    "\tlda\tp0, [sp, #-272]",       # S_b
    "\tmovxm\tr27, #512",
    "\tadd\tr12, r12, r27",         # O_b += 512
    "\tnop", "\tnop", "\tnop", "\tnop",  # wait for lda (6 cy total after lda r11!)
    "\tadd\tr11, r11, r14",         # b += 1
    "\tst\tr11, [sp, #-276]",       # save b
    "\tand\tr27, r11, r14",         # b & 1 (1 if just finished even block -> +128; 0 if finished odd -> m_odd+2048)
    "\tmovxm\tr14, #2048",
    "\tadd\tr10, r10, r14",         # r10 = DIM_M*64 - 128
    "\tmovxm\tr14, #128",
    "\tsel.nez\tr10, r14, r10, r27",# if b&1: +128 else +DIM_M*64-128
    "\tmov\tm1, r10",
    "\tpaddb\t[p0], m1",
    "\tst\tp0, [sp, #-272]",
    "\tmova\tr14, #1",              # restore r14 = 1!
]
if RES == 1:
    blk += [
        "\tlda\tp5, [sp, #-264]",
        "\tlda\tp6, [sp, #-260]",
        "\tnop", "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
        "\tpaddb\t[p5], m0",        # R0_b += 512
        "\tpaddb\t[p6], m0",        # R1_b += 512
        "\tst\tp5, [sp, #-264]",
        "\tst\tp6, [sp, #-260]",
    ]
blk += [
    "\tmova\tr27, #8",
    "\tlt\tr27, r11, r27",          # b < 8?
    f"\tjnz\tr27, #.L{fn}_blk",
    "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
    # Epilogue: free stack & restore r16, p6
    "\tpaddb\t[sp], #-256",
    "\tpaddb\t[sp], #-32",
    "\tlda\tr16, [sp, #0]",
    "\tlda\tp6, [sp, #4]",
    "\tnop", "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
    "\tret lr",
    "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
    f".Lfunc_end_{fn}:",
    f"\t.size\t{fn}, .Lfunc_end_{fn}-{fn}",
]

out = [
    f'\t.section\t.text.{fn},"ax",@progbits',
    f"\t.globl\t{fn}",
    "\t.p2align\t4",
    f"\t.type\t{fn},@function",
    f"{fn}:",
] + ["\t" + s for s in init] + blk

path = f"{fn}.s"
open(path, "w", newline="\n").write("\n".join(out) + "\n")
print(f"Wrote {path}: {len(out)} lines, P={P}, N_IT={N_IT}, est_cycles={8 * (N_IT * P + 38) + len(init)}")

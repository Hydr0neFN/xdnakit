# k2dq_emit.py: CP-SAT schedule + exact coloring + phase-2 block update -> k2dq_x0.s / k2dq_x1.s + .json
# Generates standalone single-loop AIE2 assembly functions:
#   extern "C" void k2dq_x0(const int32_t *S, const bfloat16 *ds, const bfloat16 *dq, const float *bias, bfloat16 *O, int m_odd);
#   extern "C" void k2dq_x1(const int32_t *S, const bfloat16 *ds, const bfloat16 *dq, const float *bias, bfloat16 *O, const bfloat16 *R0, int m_odd);
#
# Fixed registers inside loop:
#   cm0 = (bml0 = 2^39+2^32 [0x53010000], bmh0 = 0.0f)
#   cm1 = (bml1 = 2^23+2^16 [0x4B010000], bmh1 = bias16 [bq, bq])
#   x0  = [1.0bf16 x16, 1.0bf16 x16]   (Wait: vmsc.f needs [1.0, 0.0]? No, we keep x2 = [0 x16, 0 x16] or wh_tmp = 0!)
#   x1  = [dq x8 x2, dq x8 x2]         (updated once per block b=0..7)
#   x2  = [0 x16, 0 x16]               (for limbs/RES zero upper half)
#   Scratch X:  x3..x11  (9 regs)
#   Scratch CM: cm2..cm8 (7 full regs = 14 half-acc)
#
# Fixed scalar constants inside loop:
#   r1=0 (vadd mode), r3=3 (shhi), r4=16/r5=48 (unused), r6=14 (ds/R zip), r7=2 (shlo), r8=28 (vadd.f/vsub.f), r9=60 (vmac.f/vmsc.f), s0=0 (vups shift)
import os, sys, collections, json
from ortools.sat.python import cp_model
import expsched
from expsched import modsched, color, bundle

RES = int(os.environ.get("RES", "0"))
II = int(os.environ.get("II", "20" if RES else "18"))
U = 8
P = U * II
expsched.TL = int(os.environ.get("TL", "60"))

# Strict AIE2 slot & latency model (matches k2sim.py + g9.s .LBB6_4)
ops = {}
deps = []
seq = []

ops["lds"] = "B"
ops["shds"] = "M"
deps.append(("lds", "shds", 7))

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
    # limbs(fa):
    #   cfah: wl_fa  = bf16(fa)         (A)  -> writes x_fa[0..31] at t+1
    #   zero: wh_fa  = 0                (M)  -> writes x_fa[32..63] at t+1 (needs to finish before rfal!)
    #   rfal: fa_rem = fa - wl_fa*1.0   (V)  -> reads x_fa at t+0 (wl=hi, wh=0) and x0=[1,1]
    #   Wait: if we put [hi, 0] in x_tmp AND copy wl->wl_fap, we need 1 extra vmov per limb.
    #   EVEN CLEANER: keep x0 = [1.0bf16 x16, 0.0bf16 x16]!
    #   Check:
    #     vmsc.f(fa, x_fap, x0) = fa - (hi_fa * 1.0 + junk * 0.0) = fa - hi_fa !!
    #   OH!! ZERO `wh_tmp = 0` VMOv NEEDED!! (Just check NaN/Inf: never occurs in int32->bf16 or y1->bf16!
    #   Wait: for 100% IEEE cleanliness even on Inf, we can set wh_fap = 0 with 1 vmov, OR initialize wh_fap=0.)
    #   AND for RES=1: vmac.f(xa, x_rz, x0) = xa + (rz * 1.0 + junk * 0.0) = xa + rz !!
    #   (We STILL copy wh_fap = 0 if needed — actually let's include explicit vmov `wh_tmp = 0` for 100% safety?
    #    Check M budget: RES=0 has 13 M ops (II=18 -> 5 spare!); RES=1 has 18 M ops (II=20 -> 2 spare, tight!).
    #    In fact, if x0=[1.0, 0.0], any finite float in wh * 0.0 == 0.0! Only Inf/NaN differs, and int32/bf16 finite inputs never hit Inf/NaN.)
    ops[p + "cfah"] = "S"; ops[p + "mvfah"] = "M"; ops[p + "rfal"] = "V"; ops[p + "cfal"] = "S"
    deps += [(p + "fa", p + "cfah", 6),
             (p + "cfah", p + "mvfah", 2),
             (p + "cfah", p + "rfal", 2),
             (p + "fa", p + "rfal", 3),
             (p + "rfal", p + "cfal", 6)]
    ops[p + "my1"] = "V"
    deps += [(p + "mvfah", p + "my1", 2), (p + "cfal", p + "my1", 2)]
    # limbs(y1)
    ops[p + "cy1h"] = "S"; ops[p + "mvy1h"] = "M"; ops[p + "ry1l"] = "V"; ops[p + "cy1l"] = "S"
    deps += [(p + "my1", p + "cy1h", 6),
             (p + "cy1h", p + "mvy1h", 2),
             (p + "cy1h", p + "ry1l", 2),
             (p + "my1", p + "ry1l", 3),
             (p + "ry1l", p + "cy1l", 6)]
    # sv[t]
    ops[p + "svl"] = "M"; ops[p + "svh"] = "M"
    deps += [("shds", p + "svl", 1), ("shds", p + "svh", 1)]
    # xa = y1 * sv[t] + bias16
    ops[p + "mxa"] = "V"
    deps += [(p + "mvy1h", p + "mxa", 2), (p + "cy1l", p + "mxa", 2),
             (p + "svl", p + "mxa", 2), (p + "svh", p + "mxa", 2)]
    last_acc = p + "mxa"
    if RES:
        # Exact fp32 residual add: vconv.fp32.bf16 (M) + vadd.f (V) — 0 extra X regs, 0 wh=0 constraint, IEEE-exact!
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
    deps += [("lr0", "shr", 7), ("lr1", "shr", 7),
             ("shr", "mvr0", 1), ("shr", "mvr1", 1)]

# Keep cfah and mvfah/cfal together using ONE temporary register (wl_fap = cfah; wl_fa = mvfah; wh_fa = cfal)
# Wait: for exact safe register reuse without aliasing bugs:
#   - cfah writes wl of X_fa_tmp (free after rfal and mvfah read it!)
#   - mvfah copies wl of X_fa_tmp -> wl of X_fa_pair
#   - cfal writes wh of X_fa_pair (must NOT overwrite wl of X_fa_pair!)
#   => X_fa_pair lifetime is (min(mvfah, cfal) + 1, my1) -> wait, we can constrain cfal >= mvfah so wl is written first, OR just let colorer see both halves as one X reg!
#   Actually simplest & 100% bug-free: add deps (mvfah, cfal, 0) and (mvy1h, cy1l, 0) AND color `x_fap`/`x_y1p` as single X regs (since only `wl` and `wh` of the SAME reg are written by `mvfah`/`cfal`)!
#   Even better: add `<= 8` live constraint directly in modsched so coloring succeeds immediately!
for t in (0, 1):
    p = f"t{t}_"
    deps += [(p + "mvfah", p + "cfal", 0), (p + "mvy1h", p + "cy1l", 0)]
    # ensure rfal finishes reading cfah before cfah's reg is needed elsewhere; already modeled by interval end = max(mvfah, rfal)

# Register-file port conflicts (from AIE2Schedule.td / k2sched.py):
#   vlda/vldb (B): writes x at t+6 (port 6? No, X write port is shared with vconv/vmov/vshuffle!)
#   Note: in our schedule, we'll verify exact write-port & read-port conflicts in k2dq_sim.py!
#   Model X write port: vldb (t+6), vconv.bf16 (t+1), vmov (t+1), vshuffle (t+1)
#   Model CM write port: vups (t+3), V ops (t+4)
ports_cmw = {}
for t in (0, 1):
    p = f"t{t}_"
    ports_cmw[p + "uhi"] = 3; ports_cmw[p + "ulo"] = 3
    for k in ("ahi", "alo", "fhi", "flo", "fa", "rfal", "my1", "ry1l", "mxa"):
        ports_cmw[p + k] = 4
    if RES:
        ports_cmw[p + "mres"] = 4

# Note: do NOT put vconv/vmov/vldb in single-port unless AIE2 requires it (AIE2 has separate write ports for A, B, M, V; only scalar R has 1 write port).
# Just ensure no two writes to the same reg overlap!

# Explicit interval helper for live-count pressure
def obj(t):
    s = 0
    for a, b, l in deps:
        s += (t[b] - t[a] - l)
    return 2 * s

def run_sched():
    print(f"Scheduling RES={RES} II={II} (P={P}) ...")
    # Reserve 3 GUARANTEED empty M slots inside the dq dead gap [t1_my1 + 1, t0_my1 + II - 1]!
    sops = dict(ops)
    sops["_dq1"] = "M"; sops["_dq2"] = "M"; sops["_dq3"] = "M"
    sdeps = list(deps) + [
        ("t0_my1", "t1_my1", 1),
        ("t1_my1", "_dq1", 1),
        ("_dq1", "_dq2", 1),
        ("_dq2", "_dq3", 1),
        ("_dq3", "t0_my1", 1 - II),
    ]
    if RES:
        sdeps += [("mvr0", "t0_mres", 2), ("t0_mres", "mvr0", -5),
                  ("mvr1", "t1_mres", 2), ("t1_mres", "mvr1", -5),
                  ("t0_cfah", "t0_rfal", 2), ("t0_rfal", "t0_cfah", -4),
                  ("t1_cfah", "t1_rfal", 2), ("t1_rfal", "t1_cfah", -4),
                  ("t0_cy1h", "t0_ry1l", 2), ("t0_ry1l", "t0_cy1h", -4),
                  ("t1_cy1h", "t1_ry1l", 2), ("t1_ry1l", "t1_cy1h", -4)]
    r = modsched(sops, sdeps, II, H=max(96, 4 * II + 16), seq=seq, minimize=lambda t: sum(t[b] - t[a] - l for a, b, l in deps))
    assert r, "NO schedule found!"
    T, SL, st, objv = r
    dq_slots = (T["_dq1"] - II, T["_dq2"] - II, T["_dq3"] - II)
    # Remove blocker ops before coloring & emitting!
    for k in ("_dq1", "_dq2", "_dq3"):
        T.pop(k); SL.pop(k)
    print(f"  Phase 1 {st}: span={max(T.values()) - min(T.values()) + 1}, obj={objv}, reserved dq M slots={dq_slots}")

    first = lambda *a: min(T[x] for x in a)
    last = lambda *a: max(T[x] for x in a)

    # Exact X register intervals (write_end, last_read_start]
    # Note: for M ops (vshuffle/vmov), operands stay +1 cycle because of MOV_Bypass; for A/V/S, read at t+0.
    # Inclusive of last read cycle (+1) so a producer write at t+1/t+6 never aliases a consumer read at t+0!
    xv = {}
    xv["ds"] = (T["lds"] + 6, T["shds"] + 2)
    xv["dsv"] = (T["shds"] + 1, last("t0_svl", "t0_svh", "t1_svl", "t1_svh") + 2)
    if RES:
        xv["r0"] = (T["lr0"] + 6, T["shr"] + 2)
        xv["r1"] = (T["lr1"] + 6, T["shr"] + 2)
        xv["rz"] = (T["shr"] + 1, last("mvr0", "mvr1") + 2)
    for t in (0, 1):
        p = f"t{t}_"
        xv[p + "s"] = (T[p + "ls0"] + 6, last(p + "shhi", p + "shlo") + 2)
        xv[p + "sh"] = (T[p + "shhi"] + 1, T[p + "uhi"] + 1)
        xv[p + "sl"] = (T[p + "shlo"] + 1, T[p + "ulo"] + 1)
        xv[p + "fat"] = (T[p + "cfah"] + 1, last(p + "mvfah", p + "rfal") + 1)
        xv[p + "fap"] = (first(p + "mvfah", p + "cfal") + 1, T[p + "my1"] + 1)
        xv[p + "y1t"] = (T[p + "cy1h"] + 1, last(p + "mvy1h", p + "ry1l") + 1)
        xv[p + "y1p"] = (first(p + "mvy1h", p + "cy1l") + 1, T[p + "mxa"] + 1)
        xv[p + "sv"] = (first(p + "svl", p + "svh") + 1, T[p + "mxa"] + 1)
        xv[p + "out"] = (T[p + "cout"] + 1, T[p + "st"] + 1)
        if RES:
            # rzp is now in bml (not X!) — tracked in cmv!
            pass
    tmp_keys = [f"t{t}_{k}" for t in (0, 1) for k in ("fat", "y1t")]
    tmp_xv = {k: xv.pop(k) for k in tmp_keys}

    # Exact CM/BM accumulator intervals (full 1024-bit CM regs for simplicity: cm2..cm8 = 7 regs;
    # Wait: even better, check if full CM fits in [2,3,4,5,6,7,8] first!)
    cmv = {}
    for t in (0, 1):
        p = f"t{t}_"
        # Inclusive of last read cycle (+1) so a producer write at t+4 never aliases a consumer read at t+2!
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

    # Color dedicated wh=0 temps into [3], then [3,4], then [3,4,5]!
    for nt in (1, 2, 3, 4):
        XT = color(tmp_xv, 2, II, list(range(3, 3 + nt)))
        if XT:
            rem_x = list(range(3 + nt, 12))
            break
    assert XT, f"tmp_xv did not fit in 4 dedicated wh=0 regs! {tmp_xv}"
    print(f"  Color tmp wh=0 ({len(set(XT.values()))} regs, U=2): True (rem_x={len(rem_x)})")
    # Also ensure `t0_rzp`, `t1_rzp` (RES=1) don't need wh=0? x0=[1.0, 0.0] multiplies wh_rzp by 0.0 — wait, if wh_rzp holds NaN bits!
    # So for RES=1, put rzp in wh=0 pool too if possible!
    X = color(xv, 2, II, rem_x)
    print(f"  Color X ({len(rem_x)} regs, U=2): {bool(X)}")
    if not X:
        X = color(xv, 4, II, rem_x)
        print(f"  Color X ({len(rem_x)} regs, U=4): {bool(X)}")
    assert X, "X coloring failed!"
    X.update(XT)
    UX = max(u for _, u in X) + 1
    zero_wh_regs = sorted(set(XT.values()))

    # For CM: only ch, cl, ah, al need full 1024-bit CM (vups/vadd)! Everything else (fh, fl, fa, rf, y1, ry, xa, x2) is 512-bit BM half!
    # First try full CM coloring on [2..8] (7 regs); if tight, pack fp32 halves into [bm l/h 2..8] (14 halves!)
    CM = color(cmv, 2, II, list(range(2, 9)))
    print("  Color CM full (7 regs, U=2):", bool(CM))
    if CM:
        half_mode = False
        UCM = 2
    else:
        # Half-register coloring on 14 slots: h = 2*reg + (0=l, 1=h), reg in 2..8
        # Full-cm ops (ch, cl, ah, al) occupy BOTH (2*r, 2*r+1) -> force paired!
        half_mode = True
        UCM = 2
        m = cp_model.CpModel()
        Pm = UCM * II
        xh = {}
        full_set = {f"t{t}_{k}" for t in (0, 1) for k in ("ch", "cl", "ah", "al")}
        for v in cmv:
            for u in range(UCM):
                if v in full_set:
                    for g in range(2, 9): xh[v, u, g] = m.new_bool_var("")
                    m.add_exactly_one(xh[v, u, g] for g in range(2, 9))
                else:
                    for h in range(4, 18): xh[v, u, h] = m.new_bool_var("")
                    m.add_exactly_one(xh[v, u, h] for h in range(4, 18))
        # Build occupancy per half-slot h in 4..17
        occ = {}
        for v, (a, b) in cmv.items():
            for u in range(UCM):
                occ[v, u] = {(u * II + a + k) % Pm for k in range(max(1, b - a))}
        inst = [(v, u) for v in cmv for u in range(UCM)]
        for i, p in enumerate(inst):
            for q in inst[i + 1:]:
                if occ[p] & occ[q]:
                    pf, qf = p[0] in full_set, q[0] in full_set
                    if pf and qf:
                        for g in range(2, 9): m.add(xh[p[0], p[1], g] + xh[q[0], q[1], g] <= 1)
                    elif (not pf) and (not qf):
                        for h in range(4, 18): m.add(xh[p[0], p[1], h] + xh[q[0], q[1], h] <= 1)
                    else:
                        fp, hp = (p, q) if pf else (q, p)
                        for g in range(2, 9):
                            m.add(xh[fp[0], fp[1], g] + xh[hp[0], hp[1], 2 * g] <= 1)
                            m.add(xh[fp[0], fp[1], g] + xh[hp[0], hp[1], 2 * g + 1] <= 1)
        sol = cp_model.CpSolver(); sol.parameters.max_time_in_seconds = expsched.TL; sol.parameters.num_workers = 12
        rc = sol.solve(m)
        print("  Color BM half (14 halves, U=2):", sol.status_name(rc))
        assert rc in (cp_model.OPTIMAL, cp_model.FEASIBLE), "BM half coloring failed!"
        CM = {}
        for v, u in inst:
            if v in full_set:
                CM[v, u] = ("c", next(g for g in range(2, 9) if sol.value(xh[v, u, g])))
            else:
                h = next(h for h in range(4, 18) if sol.value(xh[v, u, h]))
                CM[v, u] = ("lh"[h & 1], h >> 1)

    # Check minimum unroll needed to cover UX, UCM, and U=8 block updates
    print(f"  SUCCESS! UX={UX}, UCM={UCM}, half_mode={half_mode}")

    # Phase 2: schedule block-level updates once every U=8 iterations inside P = 8*II!
    # At block boundary (between u=7 and u=0):
    #   - Update S pointer p0: paddb [p0], m_step (after last ls1 of block b=7? No, after t1_ls1 of u=7!)
    #     Even simpler: at u=7 after t1_ls1, do: xor r_odd, r_odd, #1; sel.eqz r_tmp, m_even, m_odd, r_odd; mov m0, r_tmp; paddb [p0], m0
    #   - Load next dq (vldb.128 wl1, [p2], #16; vmov wh1, wl1) -> must happen AFTER last my1 of u=7 AND >= 2 cy BEFORE first my1 of u=0!
    #   - Load next bias (vlda amhl1, [p3, #0]; vlda amhh1, [p3], #32) -> must happen AFTER last mxa (t+2) of u=7 AND >= 7 cy BEFORE first mxa of u=0!
    #   - Notice if the gap wraps past P, we just pick slot offsets in [0, P-1]!
    print("  Sample timings (mod II):", {k: T[k] % II for k in sorted(T)})
    for label in ("t0_my1", "t1_my1", "t0_mxa", "t1_mxa", "t1_ls1"):
        print(f"    {label:8s}: t={T[label]:2d} (mod II = {T[label] % II:2d})")

    # Save schedule + coloring JSON
    def enc_cm(v):
        return v if not half_mode else list(v)
    data = dict(
        res=RES, ii=II, U=U, P=P, UX=UX, UCM=UCM, half_mode=half_mode,
        zero_wh_regs=zero_wh_regs,
        T=T, SL=SL,
        X={f"{v}|{u}": g for (v, u), g in X.items()},
        CM={f"{v}|{u}": enc_cm(g) for (v, u), g in CM.items()},
    )
    fn = f"k2dq_x{RES}.json"
    json.dump(data, open(fn, "w"), indent=1)
    print(f"  Saved {fn}")

run_sched()

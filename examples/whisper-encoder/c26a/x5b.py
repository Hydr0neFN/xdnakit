#!/usr/bin/env python3
"""x5b.py XWORKCDO F5CDODIR OUTDIR (Phase F, host python3, stdlib):
X5 CDO set = the X context source CDOs (ph1a build150 tfm_t3b_x_qkv work/cdo_main, width 4) shifted +1 column (as c25a)
plus the F5_rb commands of col 0 rows 2-5 (core tiles: ELF, BDs, locks, switches, enable), appended per file (elfs/init/enable).
Writes OUTDIR/{xs,x5}/main_aie_cdo_{elfs,init,enable}.bin, OUTDIR/{xs,x5}.bif (container path /c7/x5/...), OUTDIR/x5b.json.
Checks: X(shifted) and F5 elfs/enable state equal on cols 1-4; init differs only in ss/mux/mt_bd/mt_lock/mt_dmactl and core_bd/core_dmactl."""
import collections, json, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w5shift as W
import x5make as M
import cdo
KS = ("elfs", "init", "enable")


def shifted(path):
    buf = bytearray(open(path, "rb").read())
    st, ops = collections.Counter(), collections.Counter()
    e = W.shift_cdo(buf, 0, st, ops); assert e == len(buf), (e, len(buf))
    return bytes(buf), dict(st)


def st_of(b, cols=None):
    s = M.state_of([b])
    return {a: v for a, v in s.items() if cols is None or M.loc(a)[0] in cols}


def main(xd, fd, od):
    rep = {}
    xs = {k: shifted(f"{xd}/main_aie_cdo_{k}.bin") for k in KS}
    rep["x_cols_in"] = {k: v[1] for k, v in xs.items()}
    fb = {k: open(f"{fd}/main_aie_cdo_{k}.bin", "rb").read() for k in KS}
    for k in KS:
        a, b = st_of(xs[k][0], (1, 2, 3, 4)), st_of(fb[k], (1, 2, 3, 4))
        d = collections.Counter(cdo.region(x) for x in set(a) | set(b) if a.get(x) != b.get(x))
        rep[f"diff_{k}_c1_4"] = dict(d)
        print(k, "X vs F5 cols1-4 differing addrs by region", dict(d), "nX", len(a), "nF", len(b))
    assert not rep["diff_elfs_c1_4"] and not rep["diff_enable_c1_4"], "elfs/enable differ"
    assert set(rep["diff_init_c1_4"]) <= {"core_ss", "shim_ss", "shim_mux", "mt_ss", "mt_bd", "mt_lock", "mt_dmactl"}, rep["diff_init_c1_4"]
    for sub in ("xs", "x5"):
        os.makedirs(f"{od}/{sub}", exist_ok=True)
    rep["col0_cmds"] = {}
    for k in KS:
        xc = M.cdo_cmds(xs[k][0])
        c0 = [c for c in M.cdo_cmds(fb[k]) if c[1] is not None and M.loc(c[1])[0] == 0 and M.loc(c[1])[1] in M.CORE_ROWS]
        rep["col0_cmds"][k] = len(c0)
        open(f"{od}/xs/main_aie_cdo_{k}.bin", "wb").write(xs[k][0])
        open(f"{od}/x5/main_aie_cdo_{k}.bin", "wb").write(M.cdo_file(xc + c0))
        # col 0 of X5 must equal F5 col 0 rows 2-5, cols 1-4 equal X
        s5 = st_of(open(f"{od}/x5/main_aie_cdo_{k}.bin", "rb").read())
        sf0 = {a: v for a, v in st_of(fb[k], (0,)).items() if M.loc(a)[1] in M.CORE_ROWS}
        sx = st_of(xs[k][0])
        assert {a: v for a, v in s5.items() if M.loc(a)[0] == 0} == sf0, k
        assert {a: v for a, v in s5.items() if M.loc(a)[0] != 0} == sx, k
    for sub in ("xs", "x5"):
        files = "\n".join(f'      file="/c7/x5/{sub}/main_aie_cdo_{k}.bin"' for k in KS)
        open(f"{od}/{sub}.bif", "w").write("all:\n{\n  id_code = 0x14ca8093\n  extended_id_code = 0x01\n  metaheader\n  {\n    revoke_id = 0\n  }\n"
                                         "  image\n  {\n    name=aie_image, id=0x1c000000\n    { type=cdo\n" + files + "\n    }\n  }\n}\n")
    json.dump(rep, open(f"{od}/x5b.json", "w"), indent=1)
    print(json.dumps(rep["col0_cmds"]))


if __name__ == "__main__":
    main(*sys.argv[1:4])

#!/usr/bin/env python3
"""x5make.py (Phase F): X5 = the c25a X context (t3b_x.xclbin, width 5, compute in cols 1-4) plus the
col-0 core tiles (rows 2-5) of the F5_rb build, so fc2 can run on 20 cores inside the X context.
  x5make.py pdi XCLBIN OUTPDI                    dump the (single) AIE_PARTITION PDI of an xclbin
  x5make.py cdo PDI OUTCDO                       cut the single CDO block out of a PDI
  x5make.py ana XCDO F5CDODIR                    per region/column: X vs F5 state diff counts, F5 col-0 op histogram
  x5make.py col0 F5CDODIR OUTCDO                 F5 commands on col 0 rows 2-5 (elfs, init, enable order) as one CDO v2 file
  x5make.py check X5CDO XCDO F5CDODIR            X5 state == X state on cols 1-4 and == F5 state on col 0 rows 2-5
  x5make.py xclbin INXCLBIN NEWPDI OUTXCLBIN     replace the PDI (new PDI uuid + new xclbin uuid), keep everything else
stdlib only; xclbin modes need xclbinutil."""
import collections, json, os, shutil, struct, subprocess, sys, tempfile, uuid
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MAGIC = struct.pack("<II", 4, 0x004F4443)
CORE_ROWS = (2, 3, 4, 5)


def cdo_cmds(b):
    """CDO v2 file/block bytes -> list of (api, addr or None, raw bytes of the command)"""
    hdr = struct.unpack_from("<5I", b, 0)
    assert hdr[0] == 4 and hdr[1] == 0x004F4443 and hdr[2] == 0x200, [hex(x) for x in hdr]
    p, end, out = 20, 20 + hdr[3] * 4, []
    while p < end:
        s = p
        h = struct.unpack_from("<I", b, p)[0]; p += 4
        ln, api = (h >> 16) & 0xFF, h & 0xFFFF
        if ln == 255:
            ln = struct.unpack_from("<I", b, p)[0]; p += 4
        a = None
        if api in (0x101, 0x102, 0x103):
            a = struct.unpack_from("<I", b, p)[0]
        elif api in (0x105, 0x106, 0x107, 0x108):
            hi, a = struct.unpack_from("<2I", b, p); assert hi == 0
        elif api not in (0x104, 0x111):
            raise ValueError(f"api {api:#x} at {p}")
        p += ln * 4
        out.append((api, a, bytes(b[s:p])))
    assert p == end, (p, end)
    return out


def cdo_file(cmds):
    body = b"".join(c[2] for c in cmds)
    w = [4, 0x004F4443, 0x200, len(body) // 4]
    return struct.pack("<5I", *w, (~sum(w)) & 0xFFFFFFFF) + body


def loc(a):
    return (a >> 25) & 0x7F, (a >> 20) & 0x1F


def f5_files(d):
    return [os.path.join(d, f"main_aie_cdo_{k}.bin") for k in ("elfs", "init", "enable")]


def state_of(paths_or_bytes):
    import cdo
    s = {}
    for x in paths_or_bytes:
        tmp = None
        if isinstance(x, bytes):
            tmp = tempfile.NamedTemporaryFile(delete=False); tmp.write(x); tmp.close(); x = tmp.name
        for op in cdo.parse(x):
            if op[0] in ("w", "mw"):
                _, a, v, m = op; s[a] = (s.get(a, 0) & ~m) | (v & m)
        if tmp:
            os.unlink(tmp.name)
    return s


def pdi_cdo(p):
    b = open(p, "rb").read()
    i = b.find(MAGIC); assert i >= 0 and b.find(MAGIC, i + 1) < 0, "need exactly one CDO block"
    n = struct.unpack_from("<5I", b, i)[3]
    return b[i:i + 20 + 4 * n]


def xb_dump(xclbin, td):
    xb = shutil.which("xclbinutil") or "/usr/bin/xclbinutil"
    pj = os.path.join(td, "part.json")
    subprocess.run([xb, "--input", os.path.abspath(xclbin), "--dump-section", f"AIE_PARTITION:JSON:{pj}", "--force", "--quiet"], cwd=td, check=True, capture_output=True)
    return xb, pj, json.load(open(pj))


def main(a):
    import cdo
    if a[0] == "pdi":
        with tempfile.TemporaryDirectory() as td:
            _, _, m = xb_dump(a[1], td)
            pds = m["aie_partition"]["PDIs"]; assert len(pds) == 1
            shutil.copy(os.path.join(td, pds[0]["file_name"]), a[2])
            print(json.dumps({"partition": m["aie_partition"]["partition"], "pdi": pds[0]["uuid"]}))
    elif a[0] == "cdo":
        open(a[2], "wb").write(pdi_cdo(a[1])); print(a[2], os.path.getsize(a[2]))
    elif a[0] == "ana":
        sx = state_of([a[1]]); sf = state_of(f5_files(a[2]))
        diff = collections.Counter()
        for k in set(sx) | set(sf):
            if sx.get(k) != sf.get(k):
                c, r = loc(k); diff[(c, "core" if r >= 2 else ("mt" if r == 1 else "shim"), cdo.region(k), "onlyX" if k not in sf else ("onlyF" if k not in sx else "val"))] += 1
        for k in sorted(diff): print("DIFF", k, diff[k])
        h = collections.Counter()
        for f in f5_files(a[2]):
            for api, ad, raw in cdo_cmds(open(f, "rb").read()):
                if ad is not None and loc(ad)[0] == 0:
                    h[(os.path.basename(f)[13:-4], loc(ad)[1], cdo.region(ad), hex(api))] += 1
        for k in sorted(h): print("F5COL0", k, h[k])
    elif a[0] == "col0":
        sel = []
        for f in f5_files(a[1]):
            for api, ad, raw in cdo_cmds(open(f, "rb").read()):
                if ad is not None and loc(ad)[0] == 0 and loc(ad)[1] in CORE_ROWS:
                    sel.append((api, ad, raw))
        open(a[2], "wb").write(cdo_file(sel)); print("col0 cmds", len(sel), "bytes", os.path.getsize(a[2]))
    elif a[0] == "check":
        s5, sx, sf = state_of([a[1]]), state_of([a[2]]), state_of(f5_files(a[3]))
        bad = collections.Counter()
        for k in set(s5) | set(sx) | set(sf):
            c, r = loc(k)
            if c == 0 and r in CORE_ROWS:
                if s5.get(k) != sf.get(k): bad[("col0", cdo.region(k))] += 1
            elif s5.get(k) != sx.get(k):
                bad[(f"c{c}r{r}", cdo.region(k))] += 1
        n0 = sum(1 for k in s5 if loc(k)[0] == 0)
        print("CHECK", "OK" if not bad else "BAD", dict(bad), "col0 addrs", n0)
        sys.exit(1 if bad else 0)
    elif a[0] == "xclbin":
        with tempfile.TemporaryDirectory() as td:
            xb, pj, m = xb_dump(a[1], td)
            ap = m["aie_partition"]; pd = ap["PDIs"][0]
            assert ap["partition"]["column_width"] == "5" and ap["partition"]["start_columns"] == ["0"], ap["partition"]
            nu = str(uuid.uuid5(uuid.NAMESPACE_OID, "flm-c7-x5:" + open(a[2], "rb").read().hex()[:4096] + str(os.path.getsize(a[2]))))
            shutil.copy(a[2], os.path.join(td, nu + ".pdi"))
            old_pdi = pd["uuid"]; pd["uuid"], pd["file_name"] = nu, nu + ".pdi"
            json.dump(m, open(pj, "w"), indent=4)
            tmp = os.path.join(td, "out.xclbin")
            r = subprocess.run([xb, "--input", os.path.abspath(a[1]), "--add-replace-section", f"AIE_PARTITION:JSON:{pj}", "--output", tmp, "--force", "--quiet"], cwd=td, capture_output=True, text=True)
            if r.returncode: raise RuntimeError(r.stdout + r.stderr)
            OFF = 416
            b = bytearray(open(tmp, "rb").read())
            old = uuid.UUID(bytes=open(a[1], "rb").read()[OFF:OFF + 16])
            new = uuid.uuid5(uuid.NAMESPACE_OID, f"flm-c7-x5:{old}:{nu}")
            b[OFF:OFF + 16] = new.bytes
            open(a[3], "wb").write(b)
            print(json.dumps({"pdi": [old_pdi, nu], "xclbin_uuid": [str(old), str(new)], "size": len(b)}))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

#!/usr/bin/env python3
"""w5shift.py: move an npu1 (XDNA1 Phoenix) design from a width-4 partition (rel cols 0-3 = phys cols 1-4) to a width-5 partition
starting at phys col 0, without touching the compute: every tile address gets column + DC (default 1), so the design keeps its
physical columns 1-4 and column 0 stays unused.

  w5shift.py insts IN OUT [--hdr-cols N]       shift a TXN instruction stream (insts.bin)
  w5shift.py xclbin IN OUT                     shift the PDI CDO inside AIE_PARTITION, column_width 4 -> 5, new xclbin/PDI uuid
  w5shift.py dump-insts IN                     opcode histogram + column histogram
  w5shift.py dump-xclbin IN                    CDO opcode + column histogram

TXN format: mlir-aie include/aie/Runtime/TxnEncoding.h. CDO: PLM CDO v2 (module 1 commands, col << 25 | row << 20 | reg).
stdlib only; xclbin mode needs /usr/bin/xclbinutil."""
import collections, json, os, shutil, struct, subprocess, sys, tempfile, uuid

DC = int(os.environ.get("W5_DC", "1"))
COLSH = 25
MAXCOL_IN = int(os.environ.get("W5_MAXCOL_IN", "3"))


def _shaddr(a, st, what):
    c = (a >> COLSH) & 0x7F
    if c > MAXCOL_IN:
        raise ValueError(f"{what}: address {a:#010x} col {c} > {MAXCOL_IN}")
    st[c] += 1
    return a + (DC << COLSH)


def shift_txn(b, hdr_cols=None):
    """Return (shifted bytes, stats). Raises on an unknown opcode or a size mismatch."""
    w = list(struct.unpack(f"<{len(b) // 4}I", b))
    if len(b) % 4:
        raise ValueError("size not a multiple of 4")
    nops, size = w[2], w[3]
    if size != len(b):
        raise ValueError(f"header size {size} != file {len(b)}")
    ops, cols = collections.Counter(), collections.Counter()
    p = 4
    for _ in range(nops):
        op = w[p] & 0xFF
        if op in (0,):              # WRITE: op, 0, addr, 0, val, 24
            n = w[p + 5] // 4; assert n == 6, (p, n)
            w[p + 2] = _shaddr(w[p + 2], cols, f"write@{p}")
        elif op in (3, 4):          # MASKWRITE / MASKPOLL: op, 0, addr, 0, val, mask, 28
            n = w[p + 6] // 4; assert n == 7, (p, n)
            w[p + 2] = _shaddr(w[p + 2], cols, f"mask@{p}")
        elif op == 1:               # BLOCKWRITE: op, col|row<<8, addr, bytes, data...
            n = w[p + 3] // 4; assert n >= 4, (p, n)
            w[p + 2] = _shaddr(w[p + 2], cols, f"blockwrite@{p}")
            cr = w[p + 1]
            if cr & 0xFF or (cr >> 8) & 0xFF:
                c = cr & 0xFF
                if c > MAXCOL_IN: raise ValueError(f"blockwrite@{p} col field {c}")
                w[p + 1] = (cr & ~0xFF) | (c + DC)
                ops["blockwrite_cr"] += 1
        elif op == 0x80:            # TCT sync: op, 16, dir|row<<8|col<<16, nrow<<8|ncol<<16|chan<<24
            n = w[p + 1] // 4; assert n == 4, (p, n)
            c = (w[p + 2] >> 16) & 0xFF
            if c > MAXCOL_IN: raise ValueError(f"sync@{p} col {c}")
            cols[c] += 1
            w[p + 2] = (w[p + 2] & ~(0xFF << 16)) | ((c + DC) << 16)
        elif op == 0x81:            # DDR_PATCH: op, 48, 0,0,0, action, regaddr, 0, argidx, 0, plus lo, plus hi
            n = w[p + 1] // 4; assert n == 12, (p, n)
            w[p + 6] = _shaddr(w[p + 6], cols, f"ddr_patch@{p}")
        else:
            raise ValueError(f"unknown TXN opcode {op:#x} at word {p}")
        ops[op] += 1
        p += n
    if p != len(w):
        raise ValueError(f"parsed {p} words of {len(w)}")
    if hdr_cols is not None:
        w[1] = (w[1] & ~0xFF) | hdr_cols
    return struct.pack(f"<{len(w)}I", *w), {"ops": {hex(k) if isinstance(k, int) else k: v for k, v in sorted(ops.items(), key=str)}, "cols_in": dict(sorted(cols.items())), "hdr": [hex(w[0]), hex(w[1])]}


CDO_MAGIC = struct.pack("<II", 4, 0x004F4443)


def shift_cdo(buf, o, st, ops):
    """Shift one CDO v2 block in place at offset o of bytearray buf. Returns end offset."""
    hdr = struct.unpack_from("<5I", buf, o)
    if hdr[2] != 0x200:
        raise ValueError(f"CDO version {hdr[2]:#x}")
    p, end = o + 20, o + 20 + hdr[3] * 4
    while p < end:
        h = struct.unpack_from("<I", buf, p)[0]; p += 4
        ln, api = (h >> 16) & 0xFF, h & 0xFFFF
        if ln == 255:
            ln = struct.unpack_from("<I", buf, p)[0]; p += 4
        if api in (0x101, 0x102, 0x103):            # MASK_POLL / MASK_WRITE / WRITE: addr first
            a = struct.unpack_from("<I", buf, p)[0]
            struct.pack_into("<I", buf, p, _shaddr(a, st, f"cdo {api:#x}@{p}"))
        elif api in (0x105, 0x106, 0x107, 0x108):   # DMA_WRITE / MASK_POLL64 / MASK_WRITE64 / WRITE64: addr hi, lo
            hi, a = struct.unpack_from("<2I", buf, p)
            if hi:
                raise ValueError(f"cdo {api:#x}@{p} addr hi {hi:#x}")
            struct.pack_into("<I", buf, p + 4, _shaddr(a, st, f"cdo {api:#x}@{p}"))
        elif api in (0x104, 0x111):                 # DELAY / NOP
            pass
        else:
            raise ValueError(f"unknown CDO api {api:#x} at {p}")
        ops[hex(api)] += 1
        p += ln * 4
    if p != end:
        raise ValueError(f"CDO parse ended at {p}, expected {end}")
    return end


def shift_pdi(b):
    buf = bytearray(b)
    st, ops, blocks, i = collections.Counter(), collections.Counter(), [], 0
    while True:
        i = bytes(buf).find(CDO_MAGIC, i)
        if i < 0:
            break
        e = shift_cdo(buf, i, st, ops); blocks.append((i, e)); i = e
    if not blocks:
        raise ValueError("no CDO in PDI")
    return bytes(buf), {"cdo_blocks": blocks, "ops": dict(ops), "cols_in": dict(sorted(st.items()))}


def _u5(s):
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"w5shift-dc{DC}:{s}"))


XCLBIN_UUID_OFF = 416   # axlf: 304 (header) + 8*3 + 2+1+1+2+2 + 16 + 64 = 416 -> m_header.uuid[16]


def shift_xclbin(src, dst):
    xb = shutil.which("xclbinutil") or "/usr/bin/xclbinutil"
    src, dst = os.path.abspath(src), os.path.abspath(dst)
    with tempfile.TemporaryDirectory() as td:
        pj = os.path.join(td, "part.json")
        subprocess.run([xb, "--input", src, "--dump-section", f"AIE_PARTITION:JSON:{pj}", "--force", "--quiet"], cwd=td, check=True, capture_output=True)
        m = json.load(open(pj))
        ap = m["aie_partition"]
        if ap["partition"]["column_width"] != "4" or ap["partition"]["start_columns"] != ["0"]:
            raise ValueError(f"partition {ap['partition']}")
        ap["partition"]["column_width"] = str(4 + DC)
        info = {"pdis": []}
        for pd in ap["PDIs"]:
            raw = open(os.path.join(td, pd["file_name"]), "rb").read()
            new, st = shift_pdi(raw)
            nu = _u5(pd["uuid"])
            nf = nu + ".pdi"
            open(os.path.join(td, nf), "wb").write(new)
            info["pdis"].append({"old": pd["uuid"], "new": nu, **st})
            pd["uuid"], pd["file_name"] = nu, nf
        json.dump(m, open(pj, "w"), indent=4)
        tmp = os.path.join(td, "out.xclbin")
        r = subprocess.run([xb, "--input", src, "--add-replace-section", f"AIE_PARTITION:JSON:{pj}", "--output", tmp, "--force", "--quiet"], cwd=td, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        b = bytearray(open(tmp, "rb").read())
        old = uuid.UUID(bytes=open(src, "rb").read()[XCLBIN_UUID_OFF:XCLBIN_UUID_OFF + 16])
        new = uuid.UUID(_u5(str(old)))
        b[XCLBIN_UUID_OFF:XCLBIN_UUID_OFF + 16] = new.bytes
        open(dst, "wb").write(b)
        info["xclbin_uuid"] = [str(old), str(new)]
        return info


def main(a):
    if a[0] == "insts":
        hc = int(a[a.index("--hdr-cols") + 1]) if "--hdr-cols" in a else None
        out, st = shift_txn(open(a[1], "rb").read(), hc)
        open(a[2], "wb").write(out); print(json.dumps({"file": a[1], **st}))
    elif a[0] == "xclbin":
        print(json.dumps({"file": a[1], **shift_xclbin(a[1], a[2])}))
    elif a[0] == "dump-insts":
        global MAXCOL_IN; MAXCOL_IN = 127
        _, st = shift_txn(open(a[1], "rb").read()); print(json.dumps({"file": a[1], **st}))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

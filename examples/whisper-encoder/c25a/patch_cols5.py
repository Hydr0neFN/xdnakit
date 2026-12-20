#!/usr/bin/env python3
"""patch_cols5.py IN OUT : make the mlir-aie `npu1` device (static VirtualizedNPU1TargetModel NPUmodel4col(4)) report columns() == 5.
The static initializer loads the qword 0x4_00000000 (field +0x18 = 0, cols at +0x1c) from .rodata into a register and stores it to NPUmodel4col+0x18.
We re-point that one 7-byte rip-relative load (mov disp32(%rip),%reg) at another read-only qword that already holds 0x5_00000000. No size change."""
import re, struct, subprocess, sys

src, dst = sys.argv[1], sys.argv[2]
b = bytearray(open(src, "rb").read())
sh = lambda *a: subprocess.run(a, capture_output=True, text=True, check=True).stdout
segs = []   # (va, off, filesz, flags)
for ln in sh("readelf", "-lW", src).splitlines():
    p = ln.split()
    if p and p[0] == "LOAD": segs.append((int(p[2], 16), int(p[1], 16), int(p[4], 16), "".join(p[7:-1])))
def v2o(va):
    for v, o, sz, fl in segs:
        if v <= va < v + sz: return o + va - v
    raise ValueError(hex(va))
nm = sh("nm", "-C", src)
init = int(re.search(r"^([0-9a-f]+) t _GLOBAL__sub_I_AIEDialect\.cpp$", nm, re.M).group(1), 16)
m4 = int(re.search(r"^([0-9a-f]+) \w NPUmodel4col$", nm, re.M).group(1), 16)
dis = sh("objdump", "-d", "-C", "--no-show-raw-insn", f"--start-address={init:#x}", f"--stop-address={init + 0x900:#x}", src).splitlines()
ins = []
for ln in dis:
    mm = re.match(r"\s*([0-9a-f]+):\s+(\S+)\s+(.*)", ln)
    if mm: ins.append((int(mm.group(1), 16), mm.group(2), mm.group(3)))
si = next(i for i, (a, op, ar) in enumerate(ins) if op == "mov" and re.search(rf"# {m4 + 0x18:x} <NPUmodel4col\+0x18>", ar))
reg = re.match(r"%(\w+),", ins[si][2]).group(1)
li = max(i for i in range(si) if ins[i][1] == "mov" and re.search(rf",%{reg}\s+#", ins[i][2]) and "(%rip)" in ins[i][2])
la = ins[li][0]; o = v2o(la)
assert b[o + 1] == 0x8b and (b[o + 2] & 0xc7) == 0x05 and (b[o] & 0xf0) == 0x40 and ins[li + 1][0] - la == 7, (b[o:o + 8].hex(), ins[li])
disp, = struct.unpack_from("<i", b, o + 3); cur = la + 7 + disp
assert struct.unpack_from("<Q", b, v2o(cur))[0] == 4 << 32, hex(struct.unpack_from("<Q", b, v2o(cur))[0])
tgt = None
for v, off, sz, fl in segs:
    if "W" in fl: continue
    i = off
    while True:
        i = bytes(b).find(struct.pack("<Q", 5 << 32), i, off + sz)
        if i < 0: break
        if (v + i - off) % 8 == 0: tgt = v + i - off; break
        i += 1
    if tgt: break
assert tgt, "no 5<<32 qword"
struct.pack_into("<i", b, o + 3, tgt - (la + 7))
print(f"{src}: init {init:#x} model4col {m4:#x} load @{la:#x} reg {reg} old const {cur:#x} -> new const {tgt:#x}")
open(dst, "wb").write(b)

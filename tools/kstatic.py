#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Static cycle estimate of K1 / K2 from the compiler schedule (.s of tools/k2static.cc). No stalls are modelled.

Each function has one hardware loop (body = the block before .L_LEnd plus its first bundle, II cycles, u source
iterations per pass, p passes peeled into prologue/epilogue). Outer loops are counted from the source:
K1: 4 channel groups x 4 pixel groups around a loop of kb = 16 steps; K2: 8 channel blocks around 16 pixel rows.
"""
import json, re, sys

M, K, N = 64, 128, 64
fns, cur = {}, None
for line in open(sys.argv[1]):
    s = line.split("//")[0].rstrip(); t = s.strip()
    m = re.match(r"^([\w.$]+):", t)
    if m:
        if not m[1].startswith(".L"): fns[m[1]] = []
        cur = [m[1], []]; fns[list(fns)[-1]].append(cur) if fns else None
    elif cur and t and not t.startswith("."):
        cur[1].append(t)
out = {}
for f, blocks in fns.items():
    if not re.match(r"k[12]_", f): continue
    i = next(j for j, (n, _) in enumerate(blocks) if n.startswith(".L_LEnd")) - 1
    body = blocks[i][1] + blocks[i + 1][1][:1]; ii = len(body)
    p = int(re.search(r"add\.nc\s+lc, r\d+, #-(\d+)", "\n".join(sum((b for _, b in blocks), []))).group(1))
    if f.startswith("k1"):
        u = sum(len(re.findall(r"\bvmac\b", b)) for b in body) // 8; it = K // 8 // u - p
        inner = sum(len(b) for _, b in blocks[i - 1:i + 2]) + (it - 1) * ii       # prologue, body, epilogue
        jl = sum(len(b) for _, b in blocks[1:i - 1])
        cyc = len(blocks[0][1]) + 4 * jl + 16 * inner + sum(len(b) for _, b in blocks[i + 2:])
        out[f] = dict(II=ii, unroll=u, peeled=p, cycles=cyc, mac_per_cycle=round(M * K * N / cyc, 1))
    else:
        u = sum(len(re.findall(r"\bvst\b", b)) for b in body); it = M // 4 // u - p
        per = sum(len(b) for _, b in blocks[1:]) + (it - 1) * ii
        cyc = len(blocks[0][1]) + N // 8 * per
        out[f] = dict(II=ii, unroll=u, peeled=p, cycles=cyc, cycles_per_output=round(cyc / (M * N), 3))
print(json.dumps(out, indent=1))

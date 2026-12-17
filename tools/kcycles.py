#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Static view of the compiler schedule: bundles (cycles without stalls) and operations of every basic block of a .s file."""
import re, sys
cur, fn, rows = None, "", []
for line in open(sys.argv[1]):
    s = line.strip(); m = re.match(r"^([\w.$]+):", s)
    if m:
        if not m[1].startswith(".L"): fn = m[1]
        cur = [fn, m[1], 0, 0, 0, 0]; rows.append(cur)
    elif cur and s and not s.startswith(("//", ".")):
        cur[2] += 1; cur[3] += len(re.findall(r"\bv(?:neg)?(?:mac|mul|addmac|msc)\w*", s)); cur[4] += s.count("vst"); cur[5] += len(re.findall(r"\bvld", s))
for r in rows:
    if r[2] > 3: print(f"{r[0][:34]:34} {r[1]:12} bundles {r[2]:3}  mul {r[3]:2}  store {r[4]:2}  load {r[5]:2}")

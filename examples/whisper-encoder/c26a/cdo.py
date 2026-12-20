#!/usr/bin/env python3
"""CDO v2 parser for AIE init CDOs: list register writes in order, and diff two CDOs by region."""
import struct, sys, collections

def parse(path):
    b = open(path, "rb").read(); w = struct.unpack("<%dI" % (len(b) // 4), b)
    hdr = w[0] + 1                       # word0 = number of remaining header words
    i = hdr; out = []
    while i < len(w):
        h = w[i]; cmd = h & 0xFF; mod = (h >> 8) & 0xFF; ln = (h >> 16) & 0xFF; i += 1
        if ln == 0xFF: ln = w[i]; i += 1
        p = w[i:i + ln]; i += ln
        if mod != 1: out.append(("?", h, p)); continue
        if cmd == 0x07:   out.append(("mw", (p[0] << 32) | p[1], p[3], p[2]))          # mask_write64: hi lo mask val
        elif cmd == 0x08: out.append(("w", (p[0] << 32) | p[1], p[2], 0xFFFFFFFF))
        elif cmd in (0x05, 0x09):                                                             # dma_write64: hi lo data...
            a = (p[0] << 32) | p[1]
            for k, v in enumerate(p[2:]): out.append(("w", a + 4 * k, v, 0xFFFFFFFF))
        elif cmd == 0x06: out.append(("poll", (p[0] << 32) | p[1], p[3], p[2]))
        elif cmd == 0x04: out.append(("delay", 0, p[0] if p else 0, 0))
        elif cmd == 0x11: pass
        else: out.append(("?", h, p))
    return out

def loc(a):
    return (a >> 25) & 0x7F, (a >> 20) & 0x1F, a & 0xFFFFF

def region(a):
    c, r, o = loc(a)
    if r == 0:
        if 0x1D000 <= o < 0x1D200: return "shim_bd"
        if 0x1D200 <= o < 0x1D300: return "shim_dmactl"
        if 0x14000 <= o < 0x14400: return "shim_lock"
        if 0x3F000 <= o < 0x3F400: return "shim_ss"
        if 0x1F000 <= o < 0x1F020: return "shim_mux"
        return "shim_%x" % o
    if r == 1:
        if 0xA0000 <= o < 0xA0600: return "mt_bd"
        if 0xA0600 <= o < 0xA0700: return "mt_dmactl"
        if 0xC0000 <= o < 0xC0400: return "mt_lock"
        if 0xB0000 <= o < 0xB0400: return "mt_ss"
        return "mt_%x" % o
    if 0x1D000 <= o < 0x1D200: return "core_bd"
    if 0x1DE00 <= o < 0x1DF00: return "core_dmactl"
    if 0x1F000 <= o < 0x1F400: return "core_lock"
    if 0x3F000 <= o < 0x3F400: return "core_ss"
    if 0x32000 <= o < 0x32100: return "core_ctl"
    if o < 0x10000: return "core_dm"
    return "core_%x" % o

def state(ops):
    s = {}
    for op in ops:
        if op[0] in ("w", "mw"):
            _, a, v, m = op; s[a] = (s.get(a, 0) & ~m) | (v & m)
    return s

if __name__ == "__main__":
    X, F = parse(sys.argv[1]), parse(sys.argv[2])
    for n, ops in (("X", X), ("F", F)):
        cnt = collections.Counter(region(o[1]) if o[0] in ("w", "mw") else o[0] for o in ops)
        print(n, len(ops), dict(sorted(cnt.items())))
    sx, sf = state(X), state(F)
    diff = collections.Counter(); onlyx = collections.Counter()
    for a in sorted(set(sx) | set(sf)):
        if a not in sf: onlyx[region(a)] += 1
        elif sx.get(a) != sf[a]: diff[region(a)] += 1
    print("addr differ/only-F by region", dict(sorted(diff.items())))
    print("only-X addrs by region", dict(sorted(onlyx.items())))
    if len(sys.argv) > 3:
        for a in sorted(set(sx) | set(sf)):
            if sx.get(a) != sf.get(a) and region(a).startswith(sys.argv[3]):
                c, r, o = loc(a); print("%d,%d 0x%05x X=%s F=%s" % (c, r, o, "%08x" % sx[a] if a in sx else "-", "%08x" % sf[a] if a in sf else "-"))

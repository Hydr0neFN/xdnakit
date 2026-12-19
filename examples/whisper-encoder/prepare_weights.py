#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""prepare_weights.py OUT_DIR: get the public Breeze-ASR-25 encoder weights and convert them for the NPU chain.

  1. Downloads model.safetensors of MediaTek-Research/Breeze-ASR-25 (Apache-2.0, a Whisper-large-v2 fine-tune, BF16, 3.1 GB, decoder included) at the
     pinned revision into OUT_DIR/model/ and verifies its SHA-256 (stdlib only). A file that is there and matches is not downloaded again.
     Any other BF16 Whisper-large safetensors file with the same tensor names works too: pass it with --safetensors (no check of the revision then).
  2. Packs the 32 encoder layers (pack_weights.py: int8 QKV / O / FC1 tiles with per-channel scales, bf16 FC2 tiles, layer-norm parameters) into
     OUT_DIR/weights/x1.bin (per layer 5901408 bytes), x2.bin (per layer 24480576 bytes) and the conv stem, positional embedding and ln_post into
     frontend.npz. Needs numpy; a few hundred MB of RAM and about 10 s for the packing. Same bytes as the service that this example comes from (checked on layers 0 and 31).
The weights are not part of this repository; the derived files stay local.
"""
import argparse
import hashlib
import os
import sys
import time
import urllib.request

import numpy as np

REPO, REV = "MediaTek-Research/Breeze-ASR-25", "cffe7ccb404d025296a00758d0a33468bec3a9d0"
FILE, SIZE = "model.safetensors", 3086761032
SHA256 = "c5d952b3bc03ea277209aff0ef5b5c4c055d74449ff794c02d8f4e315fdef6b6"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_rate(txt):
    """'7500k' / '10m' / '1000000' -> bytes per second; None or '' -> no limit"""
    if not txt:
        return None
    t = txt.strip().lower()
    mul = {"k": 1000, "m": 1000000}.get(t[-1], 1)
    return float(t[:-1] if mul > 1 else t) * mul


def fetch(out, rate=None):
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, FILE)
    if os.path.exists(p) and os.path.getsize(p) == SIZE and sha256(p) == SHA256:
        print(f"ok      {FILE}")
        return p
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{FILE}"
    print(f"get     {FILE} ({SIZE / 1e9:.1f} GB)")
    with urllib.request.urlopen(url, timeout=60) as r, open(p + ".part", "wb") as f:
        t0, n = time.time(), 0
        while b := r.read(1 << 20):
            f.write(b)
            n += len(b)
            if rate:                                 # keep the mean speed under the limit
                lag = n / rate - (time.time() - t0)
                if lag > 0:
                    time.sleep(lag)
    got = sha256(p + ".part")
    if got != SHA256:
        sys.exit(f"{FILE}: sha256 {got}, expected {SHA256}; the partial file stays as {p}.part")
    os.replace(p + ".part", p)
    print(f"ok      {FILE}")
    return p


def pack_all(st, wdir, layers=range(32)):
    import pack_weights as PW
    l1, l2 = PW.TP.Lay1(), PW.TP.Lay2(PW.NH)
    t = time.time()
    with open(os.path.join(wdir, "x1.bin"), "wb") as f1, open(os.path.join(wdir, "x2.bin"), "wb") as f2:
        for l in layers:
            x1, x2 = PW.pack_layer(PW.layer_weights(st, l), l1, l2)
            assert x1.size == l1.xsz and x2.size == l2.xsz
            f1.write(x1.tobytes())
            f2.write(x2[l2.xrq:].tobytes())          # the device reads x2 from xrq on; the part before it is filled by the programs
            print(f"layer {l:2d}  {time.time() - t:6.1f} s", flush=True)
    np.savez(os.path.join(wdir, "frontend.npz"), **PW.frontend_weights(st))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="output directory (model/ and weights/ are created in it)")
    ap.add_argument("--safetensors", help="use this local file instead of the download")
    ap.add_argument("--limit-rate", default=None, metavar="RATE",
                    help="cap the download speed in bytes per second, with k or m suffix (like curl --limit-rate); default: no limit")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    from pack_weights import Safetensors
    src = a.safetensors or fetch(os.path.join(a.out, "model"), parse_rate(a.limit_rate))
    wdir = os.path.join(a.out, "weights")
    os.makedirs(wdir, exist_ok=True)
    pack_all(Safetensors(src), wdir)
    print("done", wdir)


if __name__ == "__main__":
    main()

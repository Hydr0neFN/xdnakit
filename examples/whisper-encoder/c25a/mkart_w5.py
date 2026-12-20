#!/usr/bin/env python3
"""mkart_w5.py OUTLOG: build the width-5 (+1 column shift) copies of every NPU service artifact family.
  whisper-int8e3b-npu-c24a -> whisper-int8e3b-npu-c25a   (xclbins + insts shifted, x1/x2 hard links, manifest sha256 + key c25a)
  docling-heron-npu-v5     -> docling-heron-npu-v5w5     (final.xclbin + insts shifted, weights hard link, SHA256SUMS)
  ppocrv6-rec-npu-v1       -> ppocrv6-rec-npu-v1w5       (final.xclbin + insts/*.bin shifted, rest hard links / copies, manifest files sha256)
  breeze-asr-25-npu/aot    -> breeze-asr-25-npu-aot-w5   (every *.xclbin + *.bin shifted; *.prj not copied)
Refuses to overwrite an existing output dir."""
import hashlib, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import w5shift as W

MD = os.environ.get("MODELS", os.path.expanduser("~/models"))
LOG = []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def is_txn(p):
    b = open(p, "rb").read(16)
    return len(b) == 16 and b[:4] == bytes.fromhex("00010306") and int.from_bytes(b[12:16], "little") == os.path.getsize(p)


def do_file(src, dst):
    if src.endswith(".xclbin"):
        info = W.shift_xclbin(src, dst); LOG.append({"xclbin": src, **{k: v for k, v in info.items()}})
    elif is_txn(src):
        out, st = W.shift_txn(open(src, "rb").read(), 5)
        open(dst, "wb").write(out); LOG.append({"insts": src, **st})
    else:
        os.link(src, dst); LOG.append({"link": src})


def tree(src, dst, skip=()):
    if os.path.exists(dst):
        raise SystemExit(f"{dst} exists")
    os.makedirs(dst)
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if not any(d.endswith(s) for s in skip)]
        rel = os.path.relpath(root, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for f in sorted(files):
            if f in ("manifest.json", "SHA256SUMS") or any(f.endswith(s) for s in skip):
                continue
            do_file(os.path.join(root, f), os.path.join(dst, rel, f))


def whisper():
    s, d = f"{MD}/whisper-int8e3b-npu-c24a", f"{MD}/whisper-int8e3b-npu-c25a"
    tree(s, d)
    m = json.load(open(f"{s}/manifest.json"))
    for f in m["sha256"]:
        m["sha256"][f] = sha(f"{d}/{f}")
    m["c25a"] = {"base": "c24a", "build": "examples/whisper-encoder/c25a (w5shift.py: every tile address column + 1, AIE_PARTITION column_width 5 start 0)",
                 "note": "Phase E: c24a moved to a width-5 partition (phys cols 0-4); the compute stays in phys cols 1-4, col 0 unused, so all NPU service contexts can share one width-5 partition"}
    m["attn_kernel"] += "; c25a: c24a at width 5 (column +1 shift, w5shift.py)"
    json.dump(m, open(f"{d}/manifest.json", "w"), indent=1)


def layout():
    s, d = f"{MD}/docling-heron-npu-v5", f"{MD}/docling-heron-npu-v5w5"
    tree(s, d)
    shutil.copy(f"{s}/manifest.json", f"{d}/manifest.json")
    names = [ln.split()[-1].lstrip("*") for ln in open(f"{s}/SHA256SUMS") if ln.strip()]
    with open(f"{d}/SHA256SUMS", "w") as f:
        for n in names:
            f.write(f"{sha(os.path.join(d, n))}  {n}\n")


def ocr():
    s, d = f"{MD}/ppocrv6-rec-npu-v1", f"{MD}/ppocrv6-rec-npu-v1w5"
    tree(s, d)
    m = json.load(open(f"{s}/manifest.json"))
    for f in m["files"]:
        m["files"][f] = sha(os.path.join(d, f))
    m["w5"] = "Phase E: v1 at width 5 (w5shift.py column + 1, phys cols 1-4 used, col 0 unused)"
    json.dump(m, open(f"{d}/manifest.json", "w"), indent=1)
    if os.path.exists(f"{s}/SHA256SUMS"):
        names = [ln.split()[-1].lstrip("*") for ln in open(f"{s}/SHA256SUMS") if ln.strip()]
        with open(f"{d}/SHA256SUMS", "w") as f:
            for n in names:
                f.write(f"{sha(os.path.join(d, n))}  {n}\n")


def aot():
    s, d = f"{MD}/breeze-asr-25-npu/aot", f"{MD}/breeze-asr-25-npu-aot-w5"
    tree(s, d, skip=(".prj",))


if __name__ == "__main__":
    which = sys.argv[2:] or ["whisper", "layout", "ocr", "aot"]
    for w in which:
        globals()[w]()
        print("OK", w, flush=True)
    json.dump(LOG, open(sys.argv[1], "w"), indent=0)
    print("files", len(LOG), "xclbin", sum(1 for x in LOG if "xclbin" in x), "insts", sum(1 for x in LOG if "insts" in x), "links", sum(1 for x in LOG if "link" in x))

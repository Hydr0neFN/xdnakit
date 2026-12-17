#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""bb_page.py: docling-layout-heron page harness with the ResNet-50vd backbone on the NPU (bf16), own process.

  bb_page.py --model M --pages P --base B --eng E --out O [--runs N] [--check K] [--limit L] [--mode npu|cpu|ref]

Pre-processing as docling (the HF image processor), backbone on the NPU (the engine graph bb640 in N runs of one
xclbin), encoder + decoder on the CPU (torch, the stock model with its backbone forward replaced). Writes O/<mode>.jsonl
(the layout_npu.py format), O/summary.json (timing, accuracy) and prints the summary. --check K: on the first K pages
compare S3/S4/S5 (and the stem / stage-0 outputs) with the torch fp32 and bf16 backbones (cosine), and on page 0 run the
groups one by one and re-check every layer whose tensors are still intact against a bf16 reference from its NPU input.
E: dir with folded.npz and bb640_weights.bin (tools/import_heron.py).
"""
import argparse, glob, json, os, resource, sys, time
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT]
from design import backbone as B, graph as G, tile as T   # noqa: E402

STAGES = ("p0", "s0b2_o", "s3", "s4", "s5")


def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def torch_backbone(conv, x, dt):
    """Folded ResNet-50vd in torch (dt = float32 or bfloat16: weights, bias and every activation in dt), x [1,3,H,W].
    Returns {stage tensor name: NCHW float32}."""
    def cv(n, y, s, p, relu=True):
        w, b = conv[n]; y = F.conv2d(y, torch.from_numpy(w).to(dt), torch.from_numpy(b).to(dt), s, p)
        return F.relu(y) if relu else y
    y = x.to(dt); y = cv("stem0", y, 2, 1); y = cv("stem1", y, 1, 1); y = cv("stem2", y, 1, 1)
    y = F.max_pool2d(y, 3, 2, 1); out = {"p0": y}
    for si, d in enumerate(B.DEPTHS):
        for bi in range(d):
            p, st = f"s{si}b{bi}", (2 if bi == 0 and si > 0 else 1)
            a = cv(p + "_c1", y, 1, 0); a = cv(p + "_c2", a, st, 1); a = cv(p + "_c3", a, 1, 0, False)
            if bi == 0: sc = cv(p + "_sc", y if si == 0 else F.avg_pool2d(y, 2, 2, 0, ceil_mode=True), 1, 0, False)
            else: sc = y
            y = F.relu(a + sc)
        out[{0: "s0b2_o", 1: "s3", 2: "s4", 3: "s5"}[si]] = y
    return {k: v.float() for k, v in out.items()}


class NPUBackbone:
    def __init__(self, eng, runs, gn="bb640"):
        from runtime.xrt_runner import Runner
        nm = lambda i: f"{gn}_g{i}of{runs}" if "__" in gn else f"{gn}__g{i}of{runs}"      # Ph3: gn may carry variants (bb640__dl)
        self.g = G.load(nm(0)); self.t, self.passes, self.sizes = G.plan(self.g)
        bd = f"{ROOT}/{os.environ.get('BUILD', 'build150')}"
        self.r = Runner(f"{bd}/{nm(0)}/final.xclbin", timeout_ms=10000)
        self.ins = [self.r.insts(f"{bd}/{nm(i)}/insts.bin") for i in range(runs)]
        self.ba, self.bw, self.by = self.r.bo(self.sizes["a"], 0), self.r.bo(self.sizes["w"], 1), self.r.bo(self.sizes["y"], 2)
        w = np.fromfile(f"{eng}/{gn.split('__')[0]}_weights.bin", np.uint8); assert w.size == self.sizes["w"]
        self.r.write(self.bw, w); self.r.write(self.ba, np.zeros(self.sizes["a"], np.uint8)); self.r.write(self.by, np.zeros(self.sizes["y"], np.uint8))
        self.am = np.frombuffer(self.ba.map(), np.uint8, count=self.sizes["a"]); self.ym = np.frombuffer(self.by.map(), np.uint8, count=self.sizes["y"])
        self.npu_s = []; self.host = []

    def sync(self, bo, d, off, n):
        try: bo.sync(d, int(n), int(off))
        except TypeError: bo.sync(d)

    def put_image(self, x):
        """x [1, 3, 640, 640] float -> im2col bf16 into the arena (stored layout of tensor img: one plane, no halo)."""
        t = self.t["img"]; h = x.shape[2] // 2
        assert t.halo == 0 and t.planes == 1 and (t.sh, t.sw, t.c) == (h, h, 64)
        xb = F.pad(x[0].to(torch.bfloat16), (1, 1, 1, 1)).view(torch.int16).permute(1, 2, 0).numpy()   # [H+2, W+2, 3] HWC
        dst = self.am[t.off:t.off + t.bytes].view(np.int16).reshape(h, h, 64)    # written in place; channels 27..63 stay 0
        for dy in range(3):
            for dx in range(3):
                k = 3 * (3 * dy + dx); dst[..., k:k + 3] = xb[dy:dy + 2 * h:2, dx:dx + 2 * h:2]   # tap-major, then channel
        self.sync(self.ba, self.r.TO, t.off, t.bytes)

    def get(self, name):
        t = self.t[name]; buf, bo = (self.ym, self.by) if t.bo == "y" else (self.am, self.ba)
        self.sync(bo, self.r.FR, t.off, t.bytes)
        b = torch.from_numpy(buf[t.off:t.off + t.bytes].view(np.int16).reshape(t.planes, t.sh, t.sw, t.cp))
        b = b[:, t.halo:t.halo + t.h, t.halo:t.halo + t.w].view(torch.bfloat16)                 # [planes, h, w, cp]
        return b.permute(0, 3, 1, 2).reshape(1, t.c, t.h, t.w).float()                          # NCHW (c = plane * cp + j)

    def __call__(self, x, names=("s3", "s4", "s5")):
        c0 = time.process_time(); self.put_image(x); c1 = time.process_time()
        npu = sum(self.r.run(ins, self.ba, self.bw, self.by) for ins in self.ins)
        c2 = time.process_time(); out = [self.get(n) for n in names]; c3 = time.process_time()
        self.npu_s.append(npu); self.host.append((c1 - c0, c2 - c1, c3 - c2))
        return out

    def layer_check(self, conv, x):
        """Run the groups one by one; after each, re-check every bf16 layer of the group whose input / output /
        residual bytes are still intact (no later layer of the group wrote them) against its reference from the NPU input."""
        P = B.layer_params(self.g, conv); self.put_image(x); rows = []
        L = {l["name"]: l for l in self.g["layers"]}; arena = [v for v in self.t.values() if v.bo == "a"]
        for i, ins in enumerate(self.ins):
            ps = G.groups(self.passes, [f"g{i}of{len(self.ins)}"]); self.r.run(ins, self.ba, self.bw, self.by)
            self.sync(self.ba, self.r.FR, 0, self.sizes["a"]); self.sync(self.by, self.r.FR, 0, self.sizes["y"])
            names = list(dict.fromkeys(p.layer for p in ps)); outs = [L[n]["out"] for n in names]
            for j, n in enumerate(names):
                l = L[n]; later = {self.t[o].name for o in outs[j + 1:]}
                used = [self.t[u] for u in (l["in"], l["out"], l.get("res")) if u]
                if any(o.bo == "a" and u.bo == "a" and o.off < u.off + u.bytes and u.off < o.off + o.bytes
                       for u in used for o in (self.t[m] for m in later) if o.name != u.name): continue
                rd = lambda m: G.read_tensor(self.t[m], self.ym if self.t[m].bo == "y" else self.am)
                xin = rd(l["in"])
                if "in_ch" in l: xin = xin[..., l["in_ch"][0]:l["in_ch"][1]]
                m = G.metrics(rd(l["out"]), G.bf16_layer_ref(l, xin, P[n], rd(l["res"]) if l.get("res") else None))
                rows.append(dict(layer=n, group=i, **m))
        return rows


def main():
    ap = argparse.ArgumentParser()
    for a, d in (("--model", "/m"), ("--pages", "/lay/pages"), ("--base", "/lay/cpu.jsonl"), ("--ref", "/lay/ref.jsonl"),
                 ("--eng", "models/heron"), ("--out", "out/ph2a"), ("--mode", "npu")): ap.add_argument(a, default=d)
    ap.add_argument("--graph", default="bb640"); ap.add_argument("--runs", type=int, default=8); ap.add_argument("--check", type=int, default=3); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    proc = AutoImageProcessor.from_pretrained(a.model); model = AutoModelForObjectDetection.from_pretrained(a.model).eval()
    ref = [json.loads(l) for l in open(a.ref)]; thr = ref[0]["thr"]
    if a.limit: ref = ref[:a.limit]
    z = np.load(f"{a.eng}/folded.npz"); conv = {k[:-2]: (z[k], z[k[:-2] + "_b"]) for k in z.files if k.endswith("_w")}
    summ = dict(mode=a.mode, pages=len(ref), runs=a.runs)
    bbm = model.model.backbone.model; stock = bbm.forward; npu = None
    if a.mode == "npu":
        t0 = time.time(); npu = NPUBackbone(a.eng, a.runs, a.graph); summ["setup_s"] = round(time.time() - t0, 1)
        summ["passes"], summ["arena_mb"], summ["weights_mb"] = len(npu.passes), round(npu.sizes["a"] / 2 ** 20, 1), round(npu.sizes["w"] / 2 ** 20, 1)
        bbm.forward = lambda pixel_values, **kw: SimpleNamespace(feature_maps=tuple(npu(pixel_values)))
    elif a.mode == "ref":                                           # torch bf16 folded backbone (the metric floor of bf16)
        bbm.forward = lambda pixel_values, **kw: SimpleNamespace(feature_maps=tuple(
            v for k, v in torch_backbone(conv, pixel_values, torch.bfloat16).items() if k in ("s3", "s4", "s5")))

    prof = []

    def run(img):
        w0, c0 = time.time(), time.process_time(); x = proc(images=[img], return_tensors="pt")
        w1, c1 = time.time(), time.process_time()
        with torch.inference_mode(): o = model(**x)
        w2, c2 = time.time(), time.process_time()
        d = proc.post_process_object_detection(o, target_sizes=torch.tensor([[img.height, img.width]]), threshold=thr)[0]
        prof.append((w1 - w0, c1 - c0, w2 - w1, c2 - c1, time.time() - w2, time.process_time() - c2))
        return x, d

    imgs = [Image.open(f"{a.pages}/{r['i']:04d}.png").convert("RGB") for r in ref]
    if npu is not None and a.check:                                 # accuracy before timing
        acc = []
        with torch.inference_mode():
            for k in range(min(a.check, len(imgs))):
                x = proc(images=[imgs[k]], return_tensors="pt")["pixel_values"]
                got = dict(zip(STAGES, npu(x, STAGES))); f32 = torch_backbone(conv, x, torch.float32); b16 = torch_backbone(conv, x, torch.bfloat16)
                summ.setdefault("pad_channels_nonzero", 0); summ["pad_channels_nonzero"] += int(got["p0"][:, 64:].abs().sum() > 0)
                got = {n: v[:, :f32[n].shape[1]] for n, v in got.items()}             # p0 is stored with 128 channels
                if k == 0:   # folded fp32 against the stock HF backbone
                    st = stock(x).feature_maps; summ["fold_vs_stock_maxabs"] = [float((f32[n] - s).abs().max()) for n, s in zip(("s3", "s4", "s5"), st)]
                acc.append({n: dict(cos_fp32=round(cos(got[n], f32[n]), 6), cos_bf16=round(cos(got[n], b16[n]), 6),
                                    bf16_vs_fp32=round(cos(b16[n], f32[n]), 6)) for n in STAGES})
            summ["stage_cos"] = acc
            rows = npu.layer_check(conv, proc(images=[imgs[0]], return_tensors="pt")["pixel_values"])
            json.dump(rows, open(f"{a.out}/layer_check.json", "w"), indent=0)
            w = sorted(rows, key=lambda r: r["cos"])[:5]
            summ["layer_check"] = dict(layers=len(rows), min_cos=w[0]["cos"] if w else None, worst=[(r["layer"], r["cos"], round(r["mar"], 5)) for r in w],
                                       max_mar=max((r["mar"] for r in rows), default=None))
        npu.npu_s, npu.host = [], []
    t = time.time(); run(imgs[0]); run(imgs[0]); summ["warm_s"] = round(time.time() - t, 1)
    if npu is not None: npu.npu_s, npu.host = [], []
    prof.clear()
    out = open(f"{a.out}/{a.mode}.jsonl", "w"); c = time.process_time(); t = time.time(); walls = []
    for r, img in zip(ref, imgs):
        t1 = time.time(); _, d = run(img); walls.append(time.time() - t1)
        out.write(json.dumps({"i": r["i"], "labels": d["labels"].tolist(), "scores": d["scores"].tolist(), "boxes": d["boxes"].tolist()}) + "\n")
    out.close(); w = time.time() - t; cpu = time.process_time() - c; n = len(ref)
    summ.update(wall_per_page=round(w / n, 4), cpu_s_per_page=round(cpu / n, 4), wall_p90=round(float(np.quantile(walls, 0.9)), 4),
                rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, omp_wait=os.environ.get("OMP_WAIT_POLICY", "default"))
    pr = np.array(prof).mean(0)
    summ["stages"] = dict(pre_wall=round(pr[0], 4), pre_cpu=round(pr[1], 4), model_wall=round(pr[2], 4), model_cpu=round(pr[3], 4),
                          post_wall=round(pr[4], 4), post_cpu=round(pr[5], 4))
    if npu is not None:
        h = np.array(npu.host)
        summ.update(npu_ms=round(1e3 * float(np.median(npu.npu_s)), 2), npu_ms_p90=round(1e3 * float(np.quantile(npu.npu_s, 0.9)), 2),
                    host_cpu_s_in=round(float(h[:, 0].mean()), 4), host_cpu_s_npu_wait=round(float(h[:, 1].mean()), 4),
                    host_cpu_s_out=round(float(h[:, 2].mean()), 4))
    summ["agree"] = compare(a.base, f"{a.out}/{a.mode}.jsonl")
    json.dump(summ, open(f"{a.out}/summary.json", "w"), indent=1); print(json.dumps(summ))


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def compare(base, new):
    """cmp_layout.py semantics (same label, IoU >= 0.9, greedy, per box of the larger side), plus the high-score check:
    a baseline box with score >= 0.5 that has no match is 'lost'."""
    A = {r["i"]: r for r in map(json.loads, open(base))}; Bn = {r["i"]: r for r in map(json.loads, open(new))}
    tot = hit = 0; lost = []
    for i in sorted(Bn):
        a, b = A[i], Bn[i]; used = set(); h = 0
        for la, ba, sa in zip(a["labels"], a["boxes"], a["scores"]):
            best = max(((iou(ba, bb), j) for j, (lb, bb) in enumerate(zip(b["labels"], b["boxes"])) if lb == la and j not in used), default=(0, -1))
            if best[0] >= 0.9: used.add(best[1]); h += 1
            elif sa >= 0.5: lost.append((i, la, round(sa, 3), round(best[0], 3)))
        tot += max(len(a["labels"]), len(b["labels"])); hit += h
    return dict(boxes=tot, agree=hit, rate=round(hit / max(tot, 1), 4), high_lost=len(lost), lost=lost[:20])


if __name__ == "__main__":
    main()
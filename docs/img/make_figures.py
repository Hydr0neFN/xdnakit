#!/usr/bin/env python3
"""Draw the README figures of xdnakit from figures.json (same folder).

Usage: python docs/img/make_figures.py      (needs matplotlib)
Every number comes from figures.json; nothing is measured here.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "figures.json").read_text())

# Palette. OURS = our build in every chart of every repo; STOCK = upstream / CPU / baseline. No other orange or red.
OURS, OURS_LIGHT, OURS_PALE = "#f47230", "#f9a77e", "#fcd3be"
STOCK, STOCK_DARK = "#8c8c8c", "#555555"
BLUE, SKY, GREEN, PURPLE = "#0072b2", "#56b4e9", "#009e73", "#cc79a7"
INK, MUTED = "#222222", "#666666"

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK, "figure.dpi": 150, "savefig.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "font.family": "DejaVu Sans",
})


def clean(ax, grid="x"):
    ax.grid(axis=grid, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def finish(fig, name, source, y=-0.12):
    fig.text(0.01, y, source, fontsize=8.5, color=MUTED, ha="left", va="top")
    fig.savefig(HERE / name, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


def backbone_time():
    b = D["backbone_ms_per_page"]
    rest = b["current_total"] - b["compute"] - b["fixed_per_pass"]
    fig, ax = plt.subplots(figsize=(9, 2.9))
    ax.barh(1, b["previous_engine_total"], color=STOCK, height=0.5)
    ax.text(b["previous_engine_total"] + 1.5, 1, f'{b["previous_engine_total"]:.1f} ms', va="center")
    left = 0
    parts = [(b["compute"], OURS, f'compute\nabout {b["compute"]:.0f} ms', INK),
             (b["fixed_per_pass"], OURS_LIGHT, f'fixed pass cost\nabout {b["fixed_per_pass"]:.0f} ms', INK),
             (rest, OURS_PALE, "", INK)]
    for val, col, lab, tc in parts:
        ax.barh(0, val, left=left, color=col, height=0.5)
        if lab:
            ax.text(left + val / 2, 0, lab, ha="center", va="center", color=tc, fontsize=10)
        left += val
    drop = 100 * (1 - b["current_total"] / b["previous_engine_total"])
    ax.text(left + 1.5, 0, f'{b["current_total"]:.1f} ms  (-{drop:.0f} %)', va="center", fontweight="bold")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["previous engine version", "current engine (bb640__dl,\n290 passes, 1 run)"])
    ax.set_xlim(0, 160)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("ms per 640x640 page, bf16, batch 1")
    ax.set_title("ResNet-50vd backbone on the NPU: where the 116 ms go", loc="left")
    clean(ax)
    finish(fig, "backbone-time.png",
           f"Source: README 'Measured numbers'. Ryzen 5 7640U, 2026-12-17. Pale orange = remainder {rest:.0f} ms "
           "(116.0 - 80 - 33; the split values are 'about').\nThe previous version has no split.")


def pipeline():
    p = D["pipeline_100_pages"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for ax, key, title, unit in [(axes[0], "wall_s_per_page", "Wall time", "s per page"),
                                 (axes[1], "cpu_s_per_page", "CPU time", "CPU-seconds per page")]:
        v = p[key]
        vals = [v["cpu_only"], v["npu_backbone"]]
        ax.bar([0, 1], vals, color=[STOCK, OURS], width=0.55)
        for i, x in enumerate(vals):
            ax.text(i, x * 1.02, f"{x:g}", ha="center", va="bottom", fontweight="bold")
        change = 100 * (vals[1] / vals[0] - 1)
        ax.text(0.5, max(vals) * 1.17, f"{change:+.1f} %", ha="center", color=INK, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["CPU only", "NPU backbone"])
        ax.set_ylim(0, max(vals) * 1.3)
        ax.set_ylabel(unit)
        ax.set_title(title, loc="left")
        clean(ax, "y")
    fig.suptitle("Docling layout in a PDF-to-markdown service, 100 pages", x=0.01, ha="left", y=1.02, fontsize=12)
    finish(fig, "pipeline-cpu-vs-npu.png",
           "Source: README 'Measured numbers'. Ryzen 5 7640U, 2026-12-16/17. Measured with an earlier engine version (229 ms backbone).")


def ocr():
    o = D["ocr_ms_per_page"]
    rows = [("detection (always CPU)", o["detection_cpu"], STOCK_DARK),
            ("recognition on the CPU", o["cpu_recognition"], STOCK),
            ("recognition on the NPU", o["npu_recognition"], OURS),
            ("time in NPU runs", o["npu_time_in_runs"], OURS_LIGHT)]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for i, (lab, (lo, hi), col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, hi - lo, left=lo, color=col, height=0.45)
        ax.text(hi + 25, y, f"{lo} to {hi} ms", va="center")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, 2500)
    ax.set_xlabel("ms per page (bar = range over the pages and runs)")
    ax.set_title("OCR (PP-OCRv6 small): NPU recognition is not reliably faster", loc="left")
    clean(ax)
    finish(fig, "ocr-ranges.png",
           "Source: README 'Measured numbers'. 4 pages of 4 PDFs at 150 dpi, 4 CPU threads, machine not idle, 2026-12-17.")


def gemm():
    g = D["gemm_gflops"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [4, 3]})
    names = {"gemm_peak": "GEMM peak\n(data in L1)", "weights_reused": "with weights\nreused",
             "stage3_block": "ResNet stage-3\nblock", "whole_backbone": "whole backbone\n(290 passes)"}
    cols = {"gemm_peak": STOCK, "weights_reused": STOCK_DARK, "stage3_block": OURS_LIGHT, "whole_backbone": OURS}
    for ax, dt in [(axes[0], "bf16"), (axes[1], "int8")]:
        d = g[dt]
        keys = [k for k in names if k in d]
        vals = [d[k] for k in keys]
        ax.bar(range(len(keys)), vals, color=[cols[k] for k in keys], width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.015, f"{v:,}", ha="center", va="bottom", fontweight="bold", fontsize=10)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([names[k] for k in keys], fontsize=9)
        ax.set_ylim(0, max(vals) * 1.15)
        ax.set_ylabel(d["unit"])
        ax.set_title(dt, loc="left")
        clean(ax, "y")
    fig.suptitle("Matrix-unit ceilings and what the engine reaches", x=0.01, ha="left", y=1.02, fontsize=12)
    finish(fig, "gemm-ceilings.png",
           "Source: README 'Measured numbers'. Ryzen 5 7640U, NPU clock 1028 MHz. int8 has no whole-backbone run yet.")


def columns():
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.set_xlim(-0.1, 8.2)
    ax.set_ylim(-1.0, 5.9)
    ax.axis("off")

    def box(x, y, w, h, fc, text, fs=9, ec="#777777"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)

    ax.text(-0.1, 5.65, "XDNA1 array as the engine uses it: 4 columns, each with a shim tile, a memory tile and 4 cores",
            fontsize=11.5, va="center")
    box(0.0, 0.0, 8.0, 0.5, "#eeeeee", "DDR (host memory): input planes, weights, outputs")
    for c in range(4):
        x, w = c * 2.1, 1.7
        ax.annotate("", xy=(x + w / 2, 0.95), xytext=(x + w / 2, 0.5), arrowprops=dict(arrowstyle="<->", color=STOCK, lw=1.2))
        box(x, 0.95, w, 0.5, "#f2f2f2", "shim tile (DMA)", fs=8.5)
        ax.annotate("", xy=(x + w / 2, 1.9), xytext=(x + w / 2, 1.45), arrowprops=dict(arrowstyle="<->", color=STOCK, lw=1.2))
        box(x, 1.9, w, 1.15, "#dcefe4", "memory tile, 512 KB\ntap views,\njoin buffer", fs=8.5)
        ax.annotate("", xy=(x + w / 2, 3.5), xytext=(x + w / 2, 3.05), arrowprops=dict(arrowstyle="<->", color=STOCK, lw=1.2))
        for k in range(4):
            cx = x + (k % 2) * 0.88
            cy = 3.5 + (1 - k // 2) * 0.75
            tile = "a" if k < 2 else "b"
            box(cx, cy, 0.82, 0.68, "#cfe6f5" if tile == "a" else "#efd9e6",
                f"core {k}\ntile {tile}\nhalf {k % 2}", fs=7.5)
        ax.text(x + w / 2, 5.1, f"column {c}", ha="center", fontsize=10, color=MUTED)
    ax.text(-0.1, -0.35,
            "Cores 0 and 1 make output tile a, cores 2 and 3 tile b. Even cores take channel half 0, odd cores half 1.\n"
            "Per pass only the memory-tile DMAs are rewritten; the cores and their DMAs are static. Each core tile has 64 KB L1.\n"
            "The chip has a fifth column; the toolchain target npu1 exposes 4.",
            fontsize=8.5, color=MUTED, va="top")
    finish(fig, "npu-columns.png", "Source: docs/ARCHITECTURE.md and devices/npu1.py. Schematic, not to scale.", y=0.02)


def whisper_steps():
    w = D["whisper_encoder"]
    names, vals = w["artifacts"], w["s_per_window"]
    cols = [STOCK] + [STOCK_DARK] * (len(vals) - 2) + [OURS]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(range(len(vals)), vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.03, f"{v:.2f} s", ha="center", va="bottom", fontweight="bold")
    drop = 100 * (1 - vals[-1] / vals[0])
    ax.text(len(vals) - 1.5, max(vals) * 1.12, f"-{drop:.1f} % from {names[0]} to {names[-1]}", ha="center", color=INK, fontweight="bold")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("encoder s per 30 s window")
    ax.set_title("Whisper-large encoder on XDNA1: time per window by artifact", loc="left")
    clean(ax, "y")
    finish(fig, "whisper-steps.png", "Source: examples/whisper-encoder/README.md. Client median of 53 windows, 2 rounds, outputs bit-identical. Ryzen 5 7640U, 2026-12-19.")


def whisper_cpu():
    w = D["whisper_encoder"]
    names, vals = w["artifacts"], w["host_cpu_s_per_window"]
    cols = [STOCK] + [STOCK_DARK] * (len(vals) - 2) + [OURS]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(range(len(vals)), vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.2f} s", ha="center", va="bottom", fontweight="bold")
    drop = 100 * (1 - vals[-1] / vals[0])
    ax.text(len(vals) - 1.5, max(vals) * 1.12, f"-{drop:.0f} % from {names[0]} to {names[-1]}", ha="center", color=INK, fontweight="bold")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("host CPU-seconds per window")
    ax.set_title("Whisper-large encoder on XDNA1: host CPU per window by artifact", loc="left")
    clean(ax, "y")
    finish(fig, "whisper-cpu.png", "Source: examples/whisper-encoder/README.md. Server CPU time (journal median) per window. Ryzen 5 7640U, 2026-12-19.")


def whisper_stages():
    w = D["whisper_encoder"]["stage_ms"]
    order = [("frontend", BLUE, "frontend (CPU)"), ("lnq", SKY, "layer norm + QKV (NPU)"), ("attention", GREEN, "attention incl. host pack / unpack"),
             ("rest", PURPLE, "O-proj, FC1, FC2 (NPU)"), ("other", STOCK, "other")]
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    rows = ["c23a", "c20f"]                           # c20f (first) against the newest artifact (ours, the last one in the artifact list)
    for y, name in enumerate(rows):
        left = 0
        for key, col, lab in order:
            v = w[name][key]
            ax.barh(y, v, left=left, color=col, height=0.5, label=lab if y == 0 else None)
            if v >= 70:
                ax.text(left + v / 2, y, f"{v}", ha="center", va="center", color="white" if key not in ("lnq",) else INK, fontsize=10, fontweight="bold")
            left += v
        ax.text(left + 30, y, f"{left / 1000:.2f} s", va="center", fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlim(0, 3100)
    ax.set_xlabel("ms per window (median of 51 requests)")
    ax.set_title("Where the time goes: attention loses the host pack / unpack, FC2 loses a context switch", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False, fontsize=9)
    clean(ax)
    finish(fig, "whisper-stages.png", "Source: examples/whisper-encoder/README.md. NPU journal of the A/B round 2, 51 requests. Ryzen 5 7640U, 2026-12-19. 'other' = layer-weight waits, X copy, ln_post.", y=-0.38)


if __name__ == "__main__":
    backbone_time()
    pipeline()
    ocr()
    gemm()
    columns()
    whisper_steps()
    whisper_cpu()
    whisper_stages()

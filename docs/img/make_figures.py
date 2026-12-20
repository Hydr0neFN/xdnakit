#!/usr/bin/env python3
"""Draw all README and docs figures for xdnakit from figures.json (same folder).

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
D = json.loads((HERE / "figures.json").read_text(encoding="utf-8"))

# Palette. NPU / ours = #f47230. CPU / baseline = grey (#8c8c8c family). iGPU = slate/blue-grey.
# No other orange or red anywhere.
NPU, NPU_LIGHT, NPU_PALE = "#f47230", "#f9a77e", "#fcd3be"
CPU, CPU_DARK, CPU_LIGHT, CPU_BG = "#8c8c8c", "#555555", "#d9d9d9", "#f2f2f2"
IGPU, IGPU_BG = "#4f6d8a", "#dce5ed"
BLUE, SKY, GREEN, PURPLE = "#0072b2", "#56b4e9", "#009e73", "#cc79a7"
INK, MUTED, GRID = "#222222", "#595959", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": MUTED,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "font.family": "DejaVu Sans",
})


def clean(ax, grid="x"):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def finish(fig, name, source, y=-0.03):
    fig.text(0.01, y, source, fontsize=8.8, color=MUTED, ha="left", va="top")
    fig.savefig(HERE / name, bbox_inches="tight", pad_inches=0.22, facecolor="white")
    plt.close(fig)


def _rbox(ax, x, y, w, h, fc, ec, text, tc=INK, fs=9.8, fw="normal", ls="-", lw=1.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=0.08",
        fc=fc, ec=ec, lw=lw, ls=ls,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight=fw, color=tc)


def load_spreading():
    w = D["whisper_cpu_vs_npu"]
    p = D["pipeline_100_pages"]
    fig, ax = plt.subplots(figsize=(10.6, 5.0))
    ax.set_xlim(0, 9.65)
    ax.set_ylim(-0.25, 4.9)
    ax.axis("off")

    ax.text(0.15, 4.60, "Move ML work off CPU and iGPU onto the idle XDNA1 NPU",
            fontsize=14, fontweight="bold", va="center", color=INK)

    # Column headers
    ax.text(2.70, 4.08, "BEFORE  (CPU-heavy)", fontsize=11.5, fontweight="bold",
            ha="center", va="center", color=CPU_DARK)
    ax.text(7.30, 4.08, "AFTER  (xdnakit load spreading)", fontsize=11.5, fontweight="bold",
            ha="center", va="center", color=NPU)

    # Arrow between Before and After
    ax.annotate("", xy=(5.24, 2.38), xytext=(4.68, 2.38),
                arrowprops=dict(arrowstyle="-|>", color=CPU_DARK, lw=2.4, mutation_scale=16))

    lanes = [
        (3.08, "CPU", CPU_DARK),
        (1.94, "iGPU", IGPU),
        (0.80, "NPU", NPU),
    ]
    lane_h = 0.84
    bx, bw = 0.85, 3.70
    ax_x, aw = 5.40, 3.80

    for ly, lname, lcol in lanes:
        ax.text(0.66, ly + lane_h / 2, lname, fontsize=11.5, fontweight="bold",
                ha="right", va="center", color=lcol)
        ax.add_patch(FancyBboxPatch((bx, ly), bw, lane_h,
                                    boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="#fafafa", ec="#e2e2e2", lw=0.8))
        ax.add_patch(FancyBboxPatch((ax_x, ly), aw, lane_h,
                                    boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="#fafafa", ec="#e2e2e2", lw=0.8))

    # BEFORE blocks
    _rbox(ax, bx + 0.10, 3.20, 1.02, 0.60, CPU_LIGHT, CPU, "Layout", fs=9.8, fw="bold")
    _rbox(ax, bx + 1.22, 3.20, 0.88, 0.60, CPU_LIGHT, CPU, "OCR", fs=9.8, fw="bold")
    _rbox(ax, bx + 2.20, 3.20, 1.40, 0.60, CPU, CPU_DARK, "Whisper\nencoder", tc="white", fs=9.5, fw="bold")
    _rbox(ax, bx + 0.10, 2.06, 3.50, 0.60, IGPU_BG, IGPU, "Local LLM", tc=INK, fs=10, fw="bold")
    _rbox(ax, bx + 0.10, 0.92, 3.50, 0.60, "white", "#bbbbbb", "idle", tc=MUTED, fs=10, ls="--")

    # AFTER blocks
    _rbox(ax, ax_x + 0.10, 3.20, 3.60, 0.60, CPU_BG, CPU, "Orchestration + small rest", tc=INK, fs=9.8, fw="bold")
    _rbox(ax, ax_x + 0.10, 2.06, 3.60, 0.60, IGPU_BG, IGPU, "Local LLM", tc=INK, fs=10, fw="bold")
    _rbox(ax, ax_x + 0.10, 0.92, 1.12, 0.60, NPU, NPU, "Layout\nbackbone", tc="white", fs=9.2, fw="bold")
    _rbox(ax, ax_x + 1.30, 0.92, 1.10, 0.60, NPU, NPU, "OCR\nrecognition", tc="white", fs=9.2, fw="bold")
    _rbox(ax, ax_x + 2.48, 0.92, 1.22, 0.60, NPU, NPU, "Whisper\nencoder", tc="white", fs=9.2, fw="bold")

    # Three separate callout cards along the bottom (no overlap)
    cards = [
        (0.85, 2.68, "Whisper encoder (host CPU)",
         f"~{w['host_cpu_s_per_window']['cpu']:.0f} → {w['host_cpu_s_per_window']['npu']:.2f} CPU-s/window"),
        (3.69, 2.68, "Documents (host CPU)",
         f"{p['cpu_s_per_page']['cpu_only']:.2f} → {p['cpu_s_per_page']['npu_backbone']:.2f} CPU-s/page"),
        (6.52, 2.68, f"Whisper on NPU ({w['live_build']}), package power",
         f"{min(w['npu_c26a_power']['package_w']):.1f}–{max(w['npu_c26a_power']['package_w']):.1f} W"),
    ]
    for cx, cw, clab, cval in cards:
        ax.add_patch(FancyBboxPatch((cx, -0.10), cw, 0.66,
                                    boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="#f7f7f7", ec="#d8d8d8", lw=0.9))
        ax.text(cx + cw / 2, 0.37, clab, ha="center", va="center", fontsize=8.8, color=MUTED)
        ax.text(cx + cw / 2, 0.11, cval, ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK)

    finish(fig, "load-spreading.png",
           f"Verified on Ryzen 5 7640U (XDNA1). Live NPU service {w['live_server']}, at most 6 hardware contexts: layout 1, Whisper int8 chain 3,\n"
           "OCR 1 (stays resident), bf16 fallback only on demand. Documents figure uses earlier 229 ms build.",
           y=0.02)


def offload_scorecard():
    build = D["whisper_cpu_vs_npu"]["live_build"]
    w = D["whisper_cpu_vs_npu"]["host_cpu_s_per_window"]
    p = D["pipeline_100_pages"]["cpu_s_per_page"]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.5), gridspec_kw={"wspace": 0.56})

    panels = [
        (axes[0], f"Whisper encoder (live, {build})",
         [w["cpu"], w["npu"]], [f"~{w['cpu']:.0f} CPU-s", f"{w['npu']:.2f} CPU-s"],
         18.5, "host CPU-s per 30 s window", f"{100 * (w['npu'] / w['cpu'] - 1):.1f} %"),
        (axes[1], "Document pipeline (earlier 229 ms build)",
         [p["cpu_only"], p["npu_backbone"]], [f"{p['cpu_only']:.2f} CPU-s", f"{p['npu_backbone']:.2f} CPU-s"],
         7.4, "host CPU-s per page", f"{D['pipeline_100_pages']['reported_change_pct']['cpu']:.1f} %"),
    ]

    for ax, sub, vals, labs, xmax, xlab, pct in panels:
        y = [1, 0]
        ax.barh(y, vals, color=[CPU, NPU], height=0.52)
        for yi, v, lab in zip(y, vals, labs):
            ax.text(v + xmax * 0.02, yi, lab, va="center", ha="left",
                    fontsize=10.5, fontweight="bold", color=INK)
        ax.text(xmax * 0.98, 0.0, pct, va="center", ha="right",
                fontsize=10, fontweight="bold", color=NPU)
        ax.set_yticks(y)
        ax.set_yticklabels(["CPU baseline", "NPU offload"], fontsize=10.5)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.55, 1.55)
        ax.set_xlabel(xlab)
        ax.set_title(sub, loc="left", fontsize=11.5, fontweight="bold")
        clean(ax, "x")

    fig.suptitle("Host CPU-seconds freed per unit of work",
                 x=0.01, ha="left", y=1.05, fontsize=14, fontweight="bold")
    fig.text(0.5, -0.06,
             "OCR (PP-OCRv6 small): 13 conv segments moved to NPU — wall time about equal (NPU/CPU 0.71–1.14), host CPU freed.",
             ha="center", va="top", fontsize=9.8, color=INK,
             bbox=dict(boxstyle="round,pad=0.35", fc="#f5f5f5", ec="#dddddd", lw=0.8))
    finish(fig, "offload-scorecard.png",
           f"Two linear panels, both starting at 0, so {w['npu']:.2f} CPU-s stays visible. Ryzen 5 7640U (XDNA1). Documents change % as reported in the 100-page run.",
           y=-0.16)


def pipeline():
    p = D["pipeline_100_pages"]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), gridspec_kw={"wspace": 0.28})
    specs = [
        (axes[0], "wall_s_per_page", "Wall time", "s per page",
         f"{p['reported_change_pct']['wall']:+.1f} %"),
        (axes[1], "cpu_s_per_page", "Host CPU time", "CPU-seconds per page",
         f"{p['reported_change_pct']['cpu']:+.1f} %"),
    ]
    for ax, key, title, unit, chg in specs:
        v = p[key]
        vals = [v["cpu_only"], v["npu_backbone"]]
        bars = ax.bar([0, 1], vals, color=[CPU, NPU], width=0.52)
        for i, x in enumerate(vals):
            ax.text(i, x + max(vals) * 0.025, f"{x:g}", ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color=INK)
        ax.text(0.5, max(vals) * 1.18, chg, ha="center", color=NPU,
                fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["CPU only", "NPU backbone"], fontsize=10.5)
        ax.set_ylim(0, max(vals) * 1.32)
        ax.set_ylabel(unit)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        clean(ax, "y")
    fig.suptitle("Document pipeline per page: NPU backbone frees host CPU (earlier 229 ms build)",
                 x=0.01, ha="left", y=1.03, fontsize=13.5, fontweight="bold")
    finish(fig, "pipeline-cpu-vs-npu.png",
           "100 pages, docling layout in a PDF-to-markdown service, Ryzen 5 7640U, 2026-12-16/17. Earlier engine version (229 ms backbone).",
           y=-0.05)


def ocr():
    o = D["ocr_ms_per_page"]
    rows = [
        ("CPU recognition", o["cpu_recognition"], CPU),
        ("NPU recognition", o["npu_recognition"], NPU),
    ]
    fig, ax = plt.subplots(figsize=(10.0, 2.7))
    for i, (lab, (lo, hi), col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, hi - lo, left=lo, color=col, height=0.46)
        ax.text(lo, y + 0.30, f"{lo}", va="bottom", ha="left", fontsize=9.5, color=MUTED)
        ax.text(hi + 30, y, f"{lo} to {hi} ms", va="center", ha="left",
                fontsize=10.5, fontweight="bold", color=INK)
    ax.text(1250, -0.58,
            f"NPU/CPU wall ratio: {o['npu_over_cpu_ratio'][0]:.2f} to {o['npu_over_cpu_ratio'][1]:.2f} (about equal) — "
            "13 conv segments moved off CPU.",
            ha="center", va="center", fontsize=9.6, color=INK,
            bbox=dict(boxstyle="round,pad=0.3", fc="#f5f5f5", ec="#dddddd", lw=0.8))
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["CPU recognition", "NPU recognition"], fontsize=10.8)
    ax.set_xlim(0, 2500)
    ax.set_ylim(-0.85, 1.55)
    ax.set_xlabel("ms per page (bar = min to max range across 4 pages, 4 runs)")
    ax.set_title("OCR recognition: about equal wall time, NPU takes 13 conv segments off CPU",
                 loc="left", fontsize=13, fontweight="bold")
    clean(ax, "x")
    finish(fig, "ocr-ranges.png",
           "PP-OCRv6 small, 4 pages of 4 PDFs at 150 dpi, 4 CPU threads, machine not idle, 2026-12-17. Full breakdown (detection + NPU run time) in docs/benchmarks.md.",
           y=-0.12)


def whisper_offload_steps():
    w = D["whisper_encoder"]
    names = w["artifacts"]
    wall = w["s_per_window"]
    cpu_s = w["host_cpu_s_per_window"]
    xs = list(range(len(names)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.6, 5.6), sharex=True,
                                   gridspec_kw={"hspace": 0.30})
    brk = names.index(w["output_change_at"]) - 0.5      # output changes between c23b and c24a

    # Top panel: wall s/window
    bar_cols = [CPU] + [CPU_DARK] * (len(names) - 2) + [NPU]
    ax1.bar(xs, wall, color=bar_cols, width=0.60)
    for i, v in enumerate(wall):
        ax1.text(i, v + 0.06, f"{v:.2f} s", ha="center", va="bottom",
                 fontsize=10.2, fontweight="bold", color=INK)
    for name, lab in w["step_labels"].items():
        i = names.index(name)
        ax1.text(i, wall[i] * 0.45, lab, ha="center", va="center", fontsize=8.2,
                 color="white", fontweight="bold")
    ax1.set_ylim(0, max(wall) * 1.42)
    ax1.set_ylabel("wall s per 30 s window")
    ax1.set_title("Wall time per 30 s window", loc="left", fontsize=11.5, fontweight="bold")
    clean(ax1, "y")

    # Bottom panel: host CPU-s/window (skip None, e.g. c22a)
    valid = [(i, v) for i, v in enumerate(cpu_s) if v is not None]
    v_idx = [i for i, _ in valid]
    v_val = [v for _, v in valid]
    v_col = [CPU if i == 0 else (NPU if i == len(names) - 1 else CPU_DARK) for i in v_idx]
    ax2.bar(v_idx, v_val, color=v_col, width=0.56)
    for i, v in valid:
        ax2.text(i, v + 0.018, f"{v:.2f}" if v >= 0.2 else f"{v:.3f}", ha="center", va="bottom",
                 fontsize=10.2, fontweight="bold", color=INK)
    for i, v in enumerate(cpu_s):
        if v is None:
            ax2.text(i, 0.03, "no data", ha="center", va="bottom",
                     fontsize=9.2, color=MUTED, style="italic")
    ax2.set_ylim(0, max(v_val) * 1.28)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(names, fontsize=10.8, fontweight="bold")
    ax2.set_ylabel("host CPU-s per 30 s window")
    ax2.set_title("Host CPU time per 30 s window (c22a has no value)", loc="left",
                  fontsize=11.5, fontweight="bold")
    clean(ax2, "y")

    # Output change marker between c23b and c24a
    for ax in (ax1, ax2):
        ax.axvline(brk, color=CPU_DARK, lw=1.2, ls="--", zorder=0)
    ax1.text(brk - 0.08, max(wall) * 1.30, f"bit-identical {w['bit_identical_windows']} at each step",
             ha="right", va="center", fontsize=9.2, color=MUTED)
    ax1.text(brk + 0.08, max(wall) * 1.30,
             f"{w['output_change_at']}: output changes (0/53 bit-identical,\n"
             f"CER +{w['cer_change_c24a_pp']:.2f} pp); then {w['bit_identical_windows']} again",
             ha="left", va="center", fontsize=9.2, color=MUTED)

    fig.suptitle(f"Whisper NPU steps {names[0]} → {names[-1]}: wall time and host CPU drop",
                 x=0.01, ha="left", y=1.01, fontsize=13, fontweight="bold")
    finish(fig, "whisper-offload-steps.png",
           "Ryzen 5 7640U (XDNA1), 53 windows of 30 s, 2 runs per A/B. c24a runs the conv stem on the NPU in bf16 (CER 0.74 → 0.97 %, gate +0.3 pp).\n"
           "c25a: all contexts 5 columns wide. c26a: fc2 on 20 cores (live). c23b only reserves 3 contexts instead of 4. c22a host CPU-s not plotted (no value).",
           y=-0.04)


def llm_coexist():
    c = D["llm_coexist"]
    labels = ["LLM alone\n(iGPU)", "LLM + Whisper\non CPU", "LLM + Whisper\non NPU"]
    vals = [c["llm_alone"], c["llm_plus_whisper_cpu"], c["llm_plus_whisper_npu"]]
    cols = [IGPU, CPU, NPU]

    fig, ax = plt.subplots(figsize=(9.6, 3.8))
    bars = ax.bar([0, 1, 2], vals, color=cols, width=0.52)
    for i, v in enumerate(vals):
        delta = "" if i == 0 else f"  ({100 * (v / vals[0] - 1):+.0f} %)"
        ax.text(i, v + 0.30, f"{v:.1f} t/s{delta}", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color=INK)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labels, fontsize=10.8)
    ax.set_ylim(0, max(vals) * 1.24)
    ax.set_ylabel("iGPU LLM decode speed (tokens/s)")
    ax.set_title("Co-running Whisper slows the iGPU LLM (NPU slightly worse here)",
                 loc="left", fontsize=13, fontweight="bold")
    clean(ax, "y")
    finish(fig, "llm-coexist.png",
           "Older bf16-era test on Ryzen 5 7640U. NPU (11.5 t/s) is slightly lower than CPU (11.9 t/s) because of shared memory bandwidth.",
           y=-0.05)


def whisper_cpu_vs_npu():
    w = D["whisper_cpu_vs_npu"]
    pw = w["npu_c26a_power"]
    old = w["package_power_w"]
    wall, cpu_s = w["wall_s_per_window"], w["host_cpu_s_per_window"]
    npu_lab = f"NPU\n({w['live_build']})"
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.9), gridspec_kw={"wspace": 0.38})
    panels = [
        (axes[0], "Wall time", [wall["cpu"], wall["npu"]],
         [f"{wall['cpu']:.1f} s", f"{wall['npu']:.2f} s"], "s per 30 s window", npu_lab),
        (axes[1], "Host CPU time", [cpu_s["cpu"], cpu_s["npu"]],
         [f"~{cpu_s['cpu']:.0f}", f"{cpu_s['npu']:.2f}"], "CPU-s per 30 s window", npu_lab),
        (axes[2], f"Package power\n(older test, {old['date']})", [old["cpu"], old["npu"]],
         [f"{old['cpu']:.1f} W", f"{old['npu']:.1f} W"], "W while encoding", "NPU\n(bf16 encoder)"),
    ]
    for ax, title, vals, labs, unit, xl in panels:
        ax.bar([0, 1], vals, color=[CPU, NPU], width=0.56)
        top = max(vals)
        for i, (v, lab) in enumerate(zip(vals, labs)):
            ax.text(i, v + top * 0.03, lab, ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color=INK)
        drop = 100 * (vals[1] / vals[0] - 1)
        ax.text(0.5, top * 1.19, f"{drop:.0f} %", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color=NPU)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["CPU", xl], fontsize=10.5)
        ax.set_ylim(0, top * 1.35)
        ax.set_ylabel(unit)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        clean(ax, "y")

    cut_cpu = 100 * (1 - cpu_s["npu"] / cpu_s["cpu"])
    cut_wall = 100 * (1 - wall["npu"] / wall["cpu"])
    fig.suptitle(f"Whisper-large encoder ({w['live_build']}): {cut_cpu:.0f} % less host CPU and {cut_wall:.0f} % less wall time than CPU",
                 x=0.01, ha="left", y=1.06, fontsize=13.5, fontweight="bold")
    finish(fig, "whisper-cpu-vs-npu.png",
           f"Ryzen 5 7640U (XDNA1), per 30 s window. NPU: artifact {w['live_build']} (live service {w['live_server']}), 106 windows. CPU host CPU-s is approximate (~13).\n"
           f"Power panel: older test ({old['date']}, bf16 NPU encoder). {w['live_build']} int8 encode loop: {min(pw['package_w']):.1f}–{max(pw['package_w']):.1f} W package, "
           f"{pw['j_per_window']:.1f} J/window; no CPU arm measured that way.",
           y=-0.08)


def backbone_time():
    b = D["backbone_ms_per_page"]
    rest = b["current_total"] - b["compute"] - b["fixed_per_pass"]
    fig, ax = plt.subplots(figsize=(10.0, 3.1))
    ax.barh(1, b["previous_engine_total"], color=CPU, height=0.5)
    ax.text(b["previous_engine_total"] + 1.5, 1, f'{b["previous_engine_total"]:.1f} ms',
            va="center", fontweight="bold")
    left = 0
    parts = [
        (b["compute"], NPU, f'compute\nabout {b["compute"]:.0f} ms', "white"),
        (b["fixed_per_pass"], NPU_LIGHT, f'fixed pass cost\nabout {b["fixed_per_pass"]:.0f} ms', INK),
        (rest, NPU_PALE, "", INK),
    ]
    for val, col, lab, tc in parts:
        ax.barh(0, val, left=left, color=col, height=0.5)
        if lab:
            ax.text(left + val / 2, 0, lab, ha="center", va="center", color=tc,
                    fontsize=9.8, fontweight="bold")
        left += val
    drop = 100 * (1 - b["current_total"] / b["previous_engine_total"])
    ax.text(left + 1.5, 0, f'{b["current_total"]:.1f} ms  (-{drop:.0f} %)',
            va="center", fontweight="bold")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["previous engine version", "current engine (bb640__dl,\n290 passes, 1 run)"])
    ax.set_xlim(0, 162)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("ms per 640x640 page, bf16, batch 1")
    ax.set_title("ResNet-50vd backbone on the NPU: where the 116 ms go", loc="left")
    clean(ax)
    finish(fig, "backbone-time.png",
           f"Ryzen 5 7640U, 2026-12-17. Pale orange = remainder {rest:.0f} ms "
           "(116.0 - 80 - 33; the split values are 'about'). The previous version has no split.",
           y=-0.12)


def gemm():
    g = D["gemm_gflops"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), gridspec_kw={"width_ratios": [4, 3]})
    names = {
        "gemm_peak": "GEMM peak\n(data in L1)",
        "weights_reused": "with weights\nreused",
        "stage3_block": "ResNet stage-3\nblock",
        "whole_backbone": "whole backbone\n(290 passes)",
    }
    cols = {
        "gemm_peak": CPU,
        "weights_reused": CPU_DARK,
        "stage3_block": NPU_LIGHT,
        "whole_backbone": NPU,
    }
    for ax, dt in [(axes[0], "bf16"), (axes[1], "int8")]:
        d = g[dt]
        keys = [k for k in names if k in d]
        vals = [d[k] for k in keys]
        ax.bar(range(len(keys)), vals, color=[cols[k] for k in keys], width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.015, f"{v:,}", ha="center", va="bottom",
                    fontweight="bold", fontsize=10)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([names[k] for k in keys], fontsize=9.2)
        ax.set_ylim(0, max(vals) * 1.17)
        ax.set_ylabel(d["unit"])
        ax.set_title(dt, loc="left")
        clean(ax, "y")
    fig.suptitle("Matrix-unit ceilings and what the engine reaches",
                 x=0.01, ha="left", y=1.03, fontsize=13.5, fontweight="bold")
    finish(fig, "gemm-ceilings.png",
           "Ryzen 5 7640U, NPU clock 1028 MHz, 2026-12-16/17. int8 has no whole-backbone run yet.",
           y=-0.06)


def columns():
    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    ax.set_xlim(-0.1, 8.2)
    ax.set_ylim(-1.0, 5.9)
    ax.axis("off")

    def box(x, y, w, h, fc, text, fs=9, ec="#777777"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)

    ax.text(-0.1, 5.65,
            "XDNA1 array as the engine uses it: 4 columns, each with a shim tile, a memory tile and 4 cores",
            fontsize=12, fontweight="bold", va="center")
    box(0.0, 0.0, 8.0, 0.5, "#eeeeee", "DDR (host memory): input planes, weights, outputs")
    for c in range(4):
        x, w = c * 2.1, 1.7
        ax.annotate("", xy=(x + w / 2, 0.95), xytext=(x + w / 2, 0.5),
                    arrowprops=dict(arrowstyle="<->", color=CPU, lw=1.2))
        box(x, 0.95, w, 0.5, "#f2f2f2", "shim tile (DMA)", fs=8.5)
        ax.annotate("", xy=(x + w / 2, 1.9), xytext=(x + w / 2, 1.45),
                    arrowprops=dict(arrowstyle="<->", color=CPU, lw=1.2))
        box(x, 1.9, w, 1.15, "#dcefe4", "memory tile, 512 KB\ntap views,\njoin buffer", fs=8.5)
        ax.annotate("", xy=(x + w / 2, 3.5), xytext=(x + w / 2, 3.05),
                    arrowprops=dict(arrowstyle="<->", color=CPU, lw=1.2))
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
            fontsize=8.6, color=MUTED, va="top")
    finish(fig, "npu-columns.png",
           "Source: docs/ARCHITECTURE.md and devices/npu1.py. Schematic, not to scale.", y=0.02)


def whisper_steps():
    w = D["whisper_encoder"]
    end = w["artifacts"].index(w["history_end"]) + 1           # historical chart: c20f to c23b only
    names, vals = w["artifacts"][:end], w["s_per_window"][:end]
    cols = [CPU] + [CPU_DARK] * (len(vals) - 2) + [NPU]
    fig, ax = plt.subplots(figsize=(9.8, 3.8))
    ax.bar(range(len(vals)), vals, color=cols, width=0.58)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.04, f"{v:.2f} s", ha="center", va="bottom", fontweight="bold")
    drop = 100 * (1 - vals[-1] / vals[0])
    ax.text(len(vals) - 1.5, max(vals) * 1.13, f"-{drop:.1f} % from {names[0]} to {names[-1]}",
            ha="center", color=INK, fontweight="bold")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_ylabel("encoder s per 30 s window")
    ax.set_title("Whisper-large encoder on XDNA1: time per window by artifact", loc="left")
    clean(ax, "y")
    finish(fig, "whisper-steps.png",
           "Client median of 53 windows, 2 rounds, outputs bit-identical. Ryzen 5 7640U, 2026-12-19.",
           y=-0.06)


def whisper_cpu():
    w = D["whisper_encoder"]
    end = w["artifacts"].index(w["history_end"]) + 1           # historical chart: c20f to c23b only
    names, vals = w["artifacts"][:end], w["host_cpu_s_per_window"][:end]
    valid = [(i, v) for i, v in enumerate(vals) if v is not None]
    cols = [CPU if i == 0 else (NPU if i == len(names) - 1 else CPU_DARK) for i, _ in valid]
    fig, ax = plt.subplots(figsize=(9.8, 3.8))
    ax.bar([i for i, _ in valid], [v for _, v in valid], color=cols, width=0.58)
    for i, v in valid:
        ax.text(i, v + 0.015, f"{v:.2f} s", ha="center", va="bottom", fontweight="bold")
    for i, v in enumerate(vals):
        if v is None:
            ax.text(i, 0.02, "no data", ha="center", va="bottom",
                    fontsize=9, color=MUTED, style="italic")
    drop = 100 * (1 - valid[-1][1] / valid[0][1])
    ax.text(len(names) - 1.5, max(v for _, v in valid) * 1.13,
            f"-{drop:.0f} % from {names[0]} to {names[-1]}",
            ha="center", color=INK, fontweight="bold")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylim(0, max(v for _, v in valid) * 1.25)
    ax.set_ylabel("host CPU-seconds per window")
    ax.set_title("Whisper-large encoder on XDNA1: host CPU per window by artifact", loc="left")
    clean(ax, "y")
    finish(fig, "whisper-cpu.png",
           "Server CPU time (journal median) per window. Ryzen 5 7640U, 2026-12-19. c22a has no value in this series.",
           y=-0.06)


def whisper_stages():
    w = D["whisper_encoder"]["stage_ms"]
    order = [
        ("frontend", BLUE, "frontend (CPU; NPU in c26a)"),
        ("lnq", SKY, "layer norm + QKV (NPU)"),
        ("attention", GREEN, "attention incl. host pack / unpack"),
        ("rest", PURPLE, "O-proj, FC1, FC2 (NPU)"),
        ("other", CPU, "other"),
    ]
    fig, ax = plt.subplots(figsize=(10.0, 4.1))
    rows = ["c26a", "c23a", "c20f"]
    for y, name in enumerate(rows):
        left = 0
        for key, col, lab in order:
            v = w[name][key]
            ax.barh(y, v, left=left, color=col, height=0.5, label=lab if y == 0 else None)
            if v >= 70:
                ax.text(left + v / 2, y, f"{v}", ha="center", va="center",
                        color="white" if key != "lnq" else INK, fontsize=10, fontweight="bold")
            left += v
        ax.text(left + 30, y, f"{left / 1000:.2f} s", va="center", fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=11, fontweight="bold")
    ax.set_xlim(0, 3100)
    ax.set_xlabel("ms per window (NPU journal median)")
    ax.set_title("Where the time goes: host pack / unpack gone, then a context switch,\n"
                 "then the stem moves to the NPU and FC2 uses 20 cores",
                 loc="left", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=9.2)
    clean(ax)
    finish(fig, "whisper-stages.png",
           "NPU journal medians. c20f, c23a: A/B round 2, 51 requests. c26a: c26a A/B, 106 requests. Ryzen 5 7640U, 2026-12-19.\n"
           "'other' = layer-weight waits, X copy, ln_post (client median minus the stages).",
           y=-0.25)


def who_runs_what():
    fig, ax = plt.subplots(figsize=(5.4, 4.9))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.05)
    ax.set_xlim(0, 5.4)
    ax.set_ylim(0.0, 5.35)
    ax.axis("off")

    ax.text(0.18, 5.10, "Who runs what", fontsize=13.5, fontweight="bold",
            ha="left", va="center", color=INK)

    # Host CPU group
    ax.add_patch(FancyBboxPatch((0.18, 3.80), 5.04, 1.06,
                                boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#fafafa", ec=CPU, lw=1.1, zorder=1))
    ax.text(0.34, 4.70, "Host CPU", fontsize=10.0, fontweight="bold",
            ha="left", va="center", color=CPU_DARK)
    _rbox(ax, 0.34, 3.94, 4.72, 0.60, CPU_BG, CPU,
          "Orchestration, layout enc/dec,\nOCR det, Whisper log-mel + decoder",
          tc=INK, fs=9.8, fw="bold")

    # iGPU group
    ax.add_patch(FancyBboxPatch((0.76, 2.66), 4.46, 0.88,
                                boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#fafafa", ec=IGPU, lw=1.1, zorder=1))
    ax.text(0.92, 3.38, "iGPU", fontsize=10.0, fontweight="bold",
            ha="left", va="center", color=IGPU)
    _rbox(ax, 0.92, 2.80, 4.14, 0.44, IGPU_BG, IGPU,
          "Local LLM", tc=INK, fs=10.0, fw="bold")

    # XDNA1 NPU service group
    ax.add_patch(FancyBboxPatch((0.76, 0.08), 4.46, 2.34,
                                boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#fafafa", ec=NPU_LIGHT, lw=1.1, zorder=1))
    w = D["whisper_cpu_vs_npu"]
    ax.text(0.92, 2.25, f"XDNA1 NPU service ({w['live_server']}, max 6 contexts)", fontsize=10.0,
            fontweight="bold", ha="left", va="center", color=NPU)

    npu_boxes = [
        (1.56, "Layout backbone\n(ResNet-50vd, bf16)"),
        (0.89, "OCR recognition\n(13 conv segments, resident)"),
        (0.22, f"Whisper-large encoder + conv stem\n(int8, {w['live_build']})"),
    ]
    for by, label in npu_boxes:
        _rbox(ax, 0.92, by, 4.14, 0.55, NPU_PALE, NPU, label,
              tc=INK, fs=9.8, fw="bold")

    # Arrows from the Host CPU box to each of the 4 other boxes
    trunk_x = 0.48
    targets_y = [3.02, 1.835, 1.165, 0.495]
    ax.plot([trunk_x, trunk_x], [targets_y[-1], 3.94],
            color=CPU_DARK, lw=1.6, solid_capstyle="round", zorder=3)
    for ty in targets_y:
        ax.annotate("", xy=(0.92, ty), xytext=(trunk_x, ty),
                    arrowprops=dict(arrowstyle="-|>", color=CPU_DARK, lw=1.6,
                                    mutation_scale=12, shrinkA=0, shrinkB=0),
                    zorder=4)

    finish(fig, "who-runs-what.png",
           "Static workload placement across host CPU, iGPU, and XDNA1 NPU.",
           y=0.02)


def layer_dataflow():
    fig, ax = plt.subplots(figsize=(6.4, 4.9))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.97, bottom=0.05)
    ax.set_xlim(0, 6.4)
    ax.set_ylim(0.0, 4.90)
    ax.axis("off")

    ax.text(0.10, 4.68, "Data flow of one layer (c20f vs c21f+)",
            fontsize=13, fontweight="bold", ha="left", va="center", color=INK)

    def arrow(p0, p1, col=CPU_DARK):
        ax.annotate("", xy=p1, xytext=p0,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5,
                                    mutation_scale=12, shrinkA=0, shrinkB=0),
                    zorder=4)

    def wrap_arrow(x_end, y_top_mid, x_start, y_bot_mid, y_mid, label=None, col=CPU_DARK):
        y_top_bot = y_top_mid - 0.31
        y_bot_top = y_bot_mid + 0.31
        ax.plot([x_end, x_end, x_start],
                [y_top_bot, y_mid, y_mid],
                color=col, lw=1.5, solid_joinstyle="round", zorder=3)
        ax.annotate("", xy=(x_start, y_bot_top), xytext=(x_start, y_mid),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5,
                                    mutation_scale=12, shrinkA=0, shrinkB=0),
                    zorder=4)
        if label:
            ax.text((x_end + x_start) / 2, y_mid + 0.04, label,
                    ha="center", va="bottom", fontsize=9.6, color=INK,
                    bbox=dict(boxstyle="round,pad=0.14", fc="#fafafa", ec="none"))

    # Top group: c20f (host in the loop)
    ax.add_patch(FancyBboxPatch((0.08, 2.48), 6.24, 1.98,
                                boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#fafafa", ec=CPU, lw=1.1, zorder=1))
    ax.text(0.24, 4.26, "c20f: host in the loop", fontsize=10.2, fontweight="bold",
            ha="left", va="center", color=CPU_DARK)

    bh = 0.62
    r1_y1, r1_y2 = 3.46, 2.62
    g = 0.22
    x0 = 0.24
    top_l1 = [
        (1.36, "LN1 + quantise\nNPU", False),
        (1.00, "QKV int8\nNPU", False),
        (1.70, "host: read back, pack\nQ, K^T, V tiles", True),
        (1.20, "attention E3d\nNPU", False),
    ]
    cx = x0
    centers_l1 = []
    for w, txt, is_host in top_l1:
        if is_host:
            _rbox(ax, cx, r1_y1, w, bh, CPU_BG, CPU_DARK, txt,
                  tc=INK, fs=9.6, ls="--", lw=1.3)
        else:
            _rbox(ax, cx, r1_y1, w, bh, NPU_PALE, NPU, txt,
                  tc=INK, fs=9.6, lw=1.2)
        centers_l1.append((cx, cx + w, cx + w / 2))
        cx += w + g
    for i in range(len(centers_l1) - 1):
        arrow((centers_l1[i][1], r1_y1 + bh / 2),
              (centers_l1[i + 1][0], r1_y1 + bh / 2))

    top_l2 = [
        (1.42, "host: unpack O\nto row-major", True),
        (1.22, "O-proj, LN2\nNPU", False),
        (1.24, "FC1 + GELU\nNPU", False),
        (1.38, "FC2 + residual\nNPU", False),
    ]
    cx = x0
    centers_l2 = []
    for w, txt, is_host in top_l2:
        if is_host:
            _rbox(ax, cx, r1_y2, w, bh, CPU_BG, CPU_DARK, txt,
                  tc=INK, fs=9.6, ls="--", lw=1.3)
        else:
            _rbox(ax, cx, r1_y2, w, bh, NPU_PALE, NPU, txt,
                  tc=INK, fs=9.6, lw=1.2)
        centers_l2.append((cx, cx + w, cx + w / 2))
        cx += w + g
    for i in range(len(centers_l2) - 1):
        arrow((centers_l2[i][1], r1_y2 + bh / 2),
              (centers_l2[i + 1][0], r1_y2 + bh / 2))

    wrap_arrow(centers_l1[-1][2], r1_y1 + bh / 2,
               centers_l2[0][2], r1_y2 + bh / 2,
               y_mid=3.35)

    # Bottom group: c21f and later
    ax.add_patch(FancyBboxPatch((0.08, 0.12), 6.24, 2.16,
                                boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#fafafa", ec=NPU_LIGHT, lw=1.1, zorder=1))
    ax.text(0.24, 2.08,
            "c21f and later: layout in DMA descriptors (c23a: FC2 in context X)",
            fontsize=10.0, fontweight="bold", ha="left", va="center", color=NPU)

    r2_y1, r2_y2 = 1.30, 0.26
    b_l1 = [
        (0.24, 1.34, "LN1 + quantise\nNPU"),
        (1.80, 0.96, "QKV int8\nNPU"),
        (4.94, 1.22, "attention E3f\nNPU"),
    ]
    for bx, bw, txt in b_l1:
        _rbox(ax, bx, r2_y1, bw, bh, NPU_PALE, NPU, txt, tc=INK, fs=9.6, lw=1.2)
    arrow((0.24 + 1.34, r2_y1 + bh / 2), (1.80, r2_y1 + bh / 2), col=NPU)
    arrow((1.80 + 0.96, r2_y1 + bh / 2), (4.94, r2_y1 + bh / 2), col=NPU)
    ax.text((2.76 + 4.94) / 2, r2_y1 + bh / 2 + 0.08,
            "DMA BDs gather Q, K, V\n(K transposed in matmul load)",
            ha="center", va="bottom", fontsize=9.2, color=INK)

    b_l2 = [
        (0.24, 1.62, "O-proj, LN2\nNPU"),
        (2.36, 1.62, "FC1 + GELU\nNPU"),
        (4.48, 1.68, "FC2 + residual\nNPU, in context X"),
    ]
    for bx, bw, txt in b_l2:
        _rbox(ax, bx, r2_y2, bw, bh, NPU_PALE, NPU, txt, tc=INK, fs=9.6, lw=1.2)
    arrow((0.24 + 1.62, r2_y2 + bh / 2), (2.36, r2_y2 + bh / 2), col=NPU)
    arrow((2.36 + 1.62, r2_y2 + bh / 2), (4.48, r2_y2 + bh / 2), col=NPU)

    wrap_arrow(4.94 + 1.22 / 2, r2_y1 + bh / 2,
               0.24 + 1.62 / 2, r2_y2 + bh / 2,
               y_mid=1.06, label="DMA BDs write O row-major", col=NPU)

    finish(fig, "layer-dataflow.png",
           "Solid orange border: NPU pass. Dashed grey border: host step.",
           y=0.02)


def encoder_split():
    fig, ax = plt.subplots(figsize=(6.9, 1.35))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.95, bottom=0.14)
    ax.set_xlim(0, 6.9)
    ax.set_ylim(0.0, 1.15)
    ax.axis("off")

    bw, bh, by = 2.07, 0.78, 0.18
    gap = 0.28
    x0 = 0.06
    build = D["whisper_cpu_vs_npu"]["live_build"]
    boxes = [
        (CPU_BG, CPU, INK, "CPU frontend\n(log-mel)"),
        (NPU, NPU, "white", f"NPU encoder ({build})\nstem + 32 int8 layers"),
        (CPU_BG, CPU, INK, "CPU decoder\n(outside this example)"),
    ]
    for i, (fc, ec, tc, txt) in enumerate(boxes):
        bx = x0 + i * (bw + gap)
        _rbox(ax, bx, by, bw, bh, fc, ec, txt, tc=tc, fs=9.5, fw="bold", lw=1.3)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(bx + bw + gap, by + bh / 2),
                        xytext=(bx + bw, by + bh / 2),
                        arrowprops=dict(arrowstyle="-|>", color=CPU_DARK,
                                        lw=1.8, mutation_scale=14,
                                        shrinkA=1, shrinkB=1))

    finish(fig, "encoder-split.png",
           f"Live split ({build}): the conv stem (since c24a) and the 32 encoder layers run on the NPU.\n"
           "The example library (c23b) still runs the conv stem on the CPU.",
           y=0.07)


def mixed_queue():
    m = D["mixed_queue"]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.7), gridspec_kw={"wspace": 0.40})
    panels = [
        (axes[0], "Total wall time", m["total_wall_s"], "s per queue", "{:.1f} s"),
        (axes[1], "Host CPU time", m["cpu_s"], "CPU-s per queue", "{:.2f}"),
        (axes[2], "Package energy", m["package_j"], "J per queue", "{:.0f} J"),
    ]
    for ax, title, vals, unit, fmt in panels:
        ax.bar([0, 1], vals, color=[CPU, NPU], width=0.56)
        top = max(vals)
        for i, v in enumerate(vals):
            ax.text(i, v + top * 0.03, fmt.format(v), ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color=INK)
        ax.text(0.5, top * 1.19, f"{100 * (vals[1] / vals[0] - 1):.1f} %", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color=NPU)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["c26a service", "c27a service\n(OCR resident)"], fontsize=10.0)
        ax.set_ylim(0, top * 1.35)
        ax.set_ylabel(unit)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        clean(ax, "y")
    fig.suptitle("NPU service c27a: the OCR context stays loaded, so a mixed queue needs less host CPU",
                 x=0.01, ha="left", y=1.05, fontsize=13, fontweight="bold")
    finish(fig, "mixed-queue.png",
           "One queue: 53 Whisper windows + 39 layout pages + 20 OCR pages, mean of 2 runs per arm, Ryzen 5 7640U, 2026-12-20.\n"
           f"OCR context loads per run: {m['ocr_loads_per_run'][0]} → {m['ocr_loads_per_run'][1]}. Outputs identical (Whisper 53/53, layout + OCR 59/59).",
           y=-0.08)


def bf16_retest():
    m = D["bf16_retest"]
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.7), gridspec_kw={"wspace": 0.45})
    panels = [
        (axes[0], "Wall time", m["s_per_window"], "s per 30 s window", "{:.2f} s"),
        (axes[1], "Host CPU time", m["cpu_s_per_window"], "CPU-s per window", "{:.3f}"),
        (axes[2], "Package energy", m["j_per_window"], "J per window", "{:.1f} J"),
        (axes[3], "Error rate (CER)", m["cer_pct"], "CER %, 53 windows", "{:.2f} %"),
    ]
    for ax, title, vals, unit, fmt in panels:
        ax.bar([0, 1], vals, color=[NPU, CPU], width=0.56)
        top = max(vals)
        for i, v in enumerate(vals):
            ax.text(i, v + top * 0.03, fmt.format(v), ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["int8\n(live c26a)", "bf16\n(5 contexts)"], fontsize=10.0)
        ax.set_ylim(0, top * 1.30)
        ax.set_ylabel(unit)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        clean(ax, "y")
    lo, hi = m["cer_ci95_pp"]
    fig.suptitle("Whisper encoder on the NPU: bf16 needs 4.2x the host CPU and 2.4x the energy of int8, with no clear CER gain",
                 x=0.01, ha="left", y=1.05, fontsize=13, fontweight="bold")
    finish(fig, "bf16-vs-int8.png",
           f"Re-test 2026-12-20, Ryzen 5 7640U (XDNA1), service c27a, 53 windows, mean of 2 runs. CER difference int8 - bf16 = +{m['cer_delta_pp']:.2f} pp, "
           f"CI95 [{lo:+.2f}, {hi:+.2f}] pp (includes 0).\n"
           f"Mixed queue (53 Whisper + 39 layout + 20 OCR): NPU busy {m['mixed_queue_npu_busy_s'][0]:.0f} vs {m['mixed_queue_npu_busy_s'][1]:.0f} s, "
           f"host CPU {m['mixed_queue_cpu_s'][0]:.1f} vs {m['mixed_queue_cpu_s'][1]:.1f} CPU-s, {m['mixed_queue_j'][0]} vs {m['mixed_queue_j'][1]} J.",
           y=-0.08)


if __name__ == "__main__":
    load_spreading()
    offload_scorecard()
    pipeline()
    ocr()
    whisper_offload_steps()
    llm_coexist()
    whisper_cpu_vs_npu()
    backbone_time()
    gemm()
    columns()
    whisper_steps()
    whisper_cpu()
    whisper_stages()
    who_runs_what()
    layer_dataflow()
    encoder_split()
    mixed_queue()
    bf16_retest()

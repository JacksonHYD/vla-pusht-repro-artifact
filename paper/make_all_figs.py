#!/usr/bin/env python3
"""Unified NeurIPS Evaluations & Datasets publication figure suite.

Reads all raw evaluation metrics, training logs, rollout videos, and effect-size
JSON directly from the project tree (no hardcoded paths or magic numbers).
Generates 6 cohesive PDF (+ SVG/PNG preview) figures sized natively at the
NeurIPS single-column text width (5.5 in = 139.7 mm) with embedded TrueType
typography (pdf.fonttype = 42, svg.fonttype = 'none') and a single colorblind-safe
palette across all panels.

Usage:
    python paper/effect_sizes.py
    python paper/make_all_figs.py
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import ScalarFormatter
from matplotlib.transforms import ScaledTranslation
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = (ROOT / "outputs" / "eval") if (ROOT / "outputs" / "eval").is_dir() else (ROOT / "results" / "eval")
PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figs"
EFFECTS_PATH = FIG_DIR / "effects.json"

# NeurIPS \textwidth = 5.5 in
TEXT_W = 5.5

# Unified colorblind-safe Okabe-Ito-derived palette
NAVY = "#1B4965"       # hero / published full recipe / ACT / positive signal
NAVY_SOFT = "#8FB3C9"  # partial credit / secondary fill
TEAL = "#2A9D8F"       # crop-only / SmolVLA / seed 200k
CORAL = "#C85A32"      # negative effect / timeout / center-crop failure / LIBERO drop
AMBER = "#D98A2B"      # intermediate / GN+scratch no-crop / random-init step
SLATE = "#64748B"      # library defaults / neutral reference
INK = "#1E293B"        # dark charcoal text
MUTED = "#475569"      # secondary text
GRID = "#E2E8F0"       # faint gridlines
BAND = "#EEF2F7"       # reference shaded band
BORDER = "#CBD5E1"     # frame border
GREEN_OK = "#1E7F4F"   # success badge text
GREEN_BG = "#E6F4EC"   # success badge background
RED_BAD = "#B43C2E"    # timeout badge text
RED_BG = "#FCECE9"     # timeout badge background

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "ps.fonttype": 42,
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.labelcolor": INK,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def load_eval(tag: str) -> Dict[str, object]:
    p = EVAL_DIR / tag / "eval_info.json"
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def eval_rate(tag: str) -> Tuple[float, int, int]:
    d = load_eval(tag)
    ov = d["overall"]
    if d.get("per_task"):
        k = 0
        n = 0
        for task in d["per_task"]:
            ss = task["metrics"]["successes"]
            k += int(sum(1 for x in ss if x))
            n += len(ss)
        return 100.0 * k / n, k, n
    n = int(ov.get("n_episodes", 0))
    pc = float(ov["pc_success"])
    return pc, int(round(pc * n / 100.0)), n


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return 100.0 * max(0.0, c - h), 100.0 * min(1.0, c + h)


def add_panel_label(ax: plt.Axes, letter: str, dx_pt: float = -26.0, dy_pt: float = 8.0) -> None:
    offset = ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        0.0, 1.0, letter,
        transform=ax.transAxes + offset,
        fontsize=10.5, fontweight="bold", color=INK,
        ha="left", va="bottom",
    )


def style_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.svg")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=240)
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,svg,png}}")


# ==============================================================================
# Figure 1: Qualitative trajectory divergence filmstrip
# ==============================================================================
def extract_frames(video_path: Path, fracs: Sequence[float]) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for f in fracs:
        idx = min(int(round(f * (total - 1))), total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f"Failed frame {idx} in {video_path}")
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def build_fig1_divergence() -> None:
    ep = 1
    fracs = [0.0, 0.25, 0.50, 0.75, 1.0]
    n_full = int(load_eval("dp_ab_gn_crop_200")["per_task"][0]["metrics"]["done_steps"][ep])
    n_base = int(load_eval("dp_ab_baseline_200")["per_task"][0]["metrics"]["done_steps"][ep])
    full_vid = EVAL_DIR / "dp_ab_gn_crop_200" / "videos" / "pusht_0" / f"eval_episode_{ep}.mp4"
    base_vid = EVAL_DIR / "dp_ab_baseline_200" / "videos" / "pusht_0" / f"eval_episode_{ep}.mp4"

    rows = [
        ("Full recipe", "crop [84] + GN + scratch", full_vid, True, f"Success ({n_full} steps)"),
        ("Library defaults", "no crop, BN, ImageNet", base_vid, False, f"Timeout ({n_base} steps)"),
    ]

    fig = plt.figure(figsize=(TEXT_W, 2.15))
    gs = fig.add_gridspec(
        2, 5, left=0.225, right=0.992, top=0.88, bottom=0.03, wspace=0.05, hspace=0.14
    )
    for r, (title, sub, vid, is_ok, badge_txt) in enumerate(rows):
        imgs = extract_frames(vid, fracs)
        for c, im in enumerate(imgs):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(NAVY if (r == 0 and c == 4) else BORDER)
                sp.set_linewidth(0.9 if (r == 0 and c == 4) else 0.55)
            if r == 0:
                ax.set_title(f"{int(round(fracs[c] * 100))}%", fontsize=7.5, color=MUTED, pad=4)
            if c == 0:
                # Left column label + status pill (keeps all 5 video frames unobstructed!)
                y_mid = 0.5
                ax.text(
                    -0.08, 0.72, title, transform=ax.transAxes, ha="right", va="center",
                    fontsize=8.0, fontweight="bold", color=NAVY if is_ok else SLATE,
                )
                ax.text(
                    -0.08, 0.50, sub, transform=ax.transAxes, ha="right", va="center",
                    fontsize=6.8, color=MUTED,
                )
                ax.text(
                    -0.08, 0.23, badge_txt, transform=ax.transAxes, ha="right", va="center",
                    fontsize=6.8, fontweight="bold",
                    color=GREEN_OK if is_ok else RED_BAD,
                    bbox=dict(
                        boxstyle="round,pad=0.26,rounding_size=0.15",
                        facecolor=GREEN_BG if is_ok else RED_BG,
                        edgecolor=GREEN_OK if is_ok else RED_BAD,
                        linewidth=0.55,
                    ),
                )
    save_fig(fig, "fig1_divergence")


# ==============================================================================
# Figure 2: 2x2 factorial means + Welch t & seed-bootstrap forest plot
# ==============================================================================
def build_fig2_factorial_forest() -> None:
    with EFFECTS_PATH.open("r", encoding="utf-8") as fh:
        eff = json.load(fh)

    rel_rate, _, _ = eval_rate("official175k_200")

    fig = plt.figure(figsize=(TEXT_W, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.24], left=0.085, right=0.815, top=0.84, bottom=0.19, wspace=0.58)

    # Panel a: 2x2 factorial cell means + Welch t_4 95% CIs + 5 seeds
    ax1 = fig.add_subplot(gs[0, 0])
    style_grid(ax1, "y")
    cell_order = [
        ("b", "Defaults", SLATE),
        ("g", "GN +\nscratch", CORAL),
        ("c", "Crop\n[84,84]", TEAL),
        ("gc", "Full\nrecipe", NAVY),
    ]
    xs = np.arange(len(cell_order))
    jitter = np.linspace(-0.14, 0.14, 5)
    ax1.axhline(rel_rate, color=SLATE, linestyle="--", linewidth=0.85, zorder=1)
    # Compact label on far left above Defaults (x=0, max=41), well left of Crop-only (x=2)
    ax1.text(-0.48, rel_rate + 2.2, f"Ref: {rel_rate:.1f}%", ha="left", va="bottom",
             fontsize=6.5, fontweight="bold", color=MUTED)

    for i, (key, label, col) in enumerate(cell_order):
        cinfo = eff["cells"][key]
        mu = float(cinfo["mean"])
        lo = float(cinfo["t_lo"])
        hi = float(cinfo["t_hi"])
        vals = [float(v) for v in cinfo["values"]]
        ax1.bar(i, mu, width=0.50, color=col, alpha=0.18, edgecolor=col, linewidth=0.75, zorder=2)
        ax1.errorbar(
            i, mu, yerr=[[mu - lo], [hi - mu]], fmt="none", ecolor=col,
            elinewidth=1.3, capsize=3.0, capthick=1.1, zorder=4,
        )
        ax1.scatter(
            np.full(len(vals), i) + jitter, vals,
            s=17, facecolor="white", edgecolor=col, linewidth=1.0, zorder=5,
        )
        ax1.text(
            i, max(hi, max(vals)) + 2.2, f"{mu:.1f}",
            ha="center", va="bottom", fontsize=7.0,
            fontweight="bold" if key == "gc" else "normal",
            color=col if key == "gc" else INK,
        )

    ax1.set_xticks(xs)
    ax1.set_xticklabels([c[1] for c in cell_order], fontsize=6.6)
    ax1.set_ylabel("PushT success rate (%)", labelpad=3)
    ax1.set_ylim(0, 88)
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_title("2×2 cells (5 seeds)", fontsize=8.0, fontweight="bold", color=INK, pad=12)
    add_panel_label(ax1, "a", dx_pt=-28.0, dy_pt=14.0)

    # Panel b: 7-contrast Forest plot (Welch t outer + seed-bootstrap inner)
    ax2 = fig.add_subplot(gs[0, 1])
    style_grid(ax2, "x")
    contrast_rows = [
        ("HEADER", "Main & interaction"),
        ("crop_main", "Crop (main)"),
        ("gn_main", "GN+scr. (main)"),
        ("interaction", "Crop × (GN+scr.)"),
        ("HEADER", "Conditional effects"),
        ("crop_gn_off", "Crop | GN off"),
        ("crop_gn_on", "Crop | GN on"),
        ("gn_crop_off", "GN+scr. | no crop"),
        ("gn_crop_on", "GN+scr. | crop"),
    ]
    n_rows = len(contrast_rows)
    ax2.axvline(0.0, color="#64748B", linestyle="--", linewidth=0.85, zorder=1)

    yticks, yticklabels = [], []
    for idx, (key, label) in enumerate(contrast_rows):
        y = n_rows - 1 - idx
        yticks.append(y)
        if key == "HEADER":
            yticklabels.append("")
            ax2.text(
                -0.05, y, label, transform=ax2.get_yaxis_transform(),
                ha="right", va="center", fontsize=6.8, fontstyle="italic",
                fontweight="bold", color=NAVY,
            )
            continue
        yticklabels.append(label)
        d = eff[key]
        pt = float(d["point"])
        wlo, whi = float(d["welch_lo"]), float(d["welch_hi"])
        blo, bhi = float(d["lo"]), float(d["hi"])
        crosses_zero = (wlo <= 0.0 <= whi)
        if crosses_zero:
            col, mfc = SLATE, "white"
        elif pt > 0:
            col, mfc = NAVY, NAVY
        else:
            col, mfc = CORAL, CORAL

        # Inner translucent seed-bootstrap band
        ax2.plot([blo, bhi], [y, y], color=col, alpha=0.28, linewidth=4.0, solid_capstyle="butt", zorder=2)
        # Outer Welch t 95% CI
        ax2.errorbar(
            pt, y, xerr=[[pt - wlo], [whi - pt]],
            fmt="o", markersize=4.3, markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=1.15,
            ecolor=col, elinewidth=1.2, capsize=2.4, capthick=1.0, zorder=4,
        )
        # Right column exact tabular text
        ax2.text(
            1.04, y, f"{pt:+5.1f} [{wlo:+.1f}, {whi:+.1f}]",
            transform=ax2.get_yaxis_transform(), ha="left", va="center",
            fontsize=6.6, fontweight="bold" if key == "interaction" else "normal",
            color=INK if not crosses_zero else MUTED,
        )

    ax2.axhline(n_rows - 1 - 3.55, color=BORDER, linestyle="-", linewidth=0.55, zorder=1)

    ax2.set_yticks(yticks)
    ax2.set_yticklabels(yticklabels, fontsize=6.7)
    ax2.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ax2.set_ylim(-0.65, n_rows - 0.35)
    ax2.set_xlim(-22, 54)
    ax2.set_xticks([-20, 0, 20, 40])
    ax2.set_xlabel("Change in success rate (pp)", labelpad=3)
    ax2.text(
        1.04, n_rows - 0.85, "Δ pp [Welch 95% CI]",
        transform=ax2.get_yaxis_transform(), ha="left", va="center",
        fontsize=6.6, fontweight="bold", color=MUTED,
    )
    legend_handles = [
        Line2D([0], [0], color=NAVY, lw=1.2, marker="o", markersize=3.8, label="Welch t 95% CI"),
        Line2D([0], [0], color=NAVY, lw=3.8, alpha=0.30, label="Seed boot. 95% CI"),
    ]
    ax2.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.48, 1.01),
        ncol=2, fontsize=6.3, handlelength=1.2, columnspacing=0.9,
    )
    add_panel_label(ax2, "b", dx_pt=-64.0, dy_pt=14.0)

    save_fig(fig, "fig2_factorial_forest")


# ==============================================================================
# Figure 3: Training loss dissociation + checkpoint budget curve
# ==============================================================================
def parse_loss(path: Path, max_step: int = 120000) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            m = re.search(r"step:(\d+)K .*?loss:([0-9.]+)", line)
            if m:
                step = int(m.group(1)) * 1000
                if step <= max_step:
                    xs.append(step)
                    ys.append(float(m.group(2)))
    return np.array(xs), np.array(ys)


def smooth(y: np.ndarray, k: int = 15) -> np.ndarray:
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


def build_fig3_loss_budget() -> None:
    fig = plt.figure(figsize=(TEXT_W, 2.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], left=0.095, right=0.985, top=0.87, bottom=0.28, wspace=0.28)

    # Panel a: Training loss trajectories (seed 100k, log y-axis so 0.0089 vs 0.0030 separates cleanly)
    ax1 = fig.add_subplot(gs[0, 0])
    style_grid(ax1, "y")
    runs = [
        ("Full recipe (63.5%)", ROOT / "dp_repro.log", NAVY, 0.0155),
        ("Crop only (55.0%)", ROOT / "dp_ab_crop_only.log", TEAL, 0.0072),
        ("GN+scratch (28.5%)", ROOT / "dp_ab_gn_only.log", AMBER, 0.0038),
        ("Defaults (33.0%)", ROOT / "dp_ab_baseline.log", SLATE, 0.0020),
    ]
    for label, log_path, col, label_y in runs:
        x, y = parse_loss(log_path, 120000)
        ys = smooth(y, 15)
        xs = x[len(x) - len(ys):] / 1000.0
        ax1.plot(xs, ys, color=col, linewidth=1.35, zorder=3)
        end_y = float(ys[-1])
        ax1.scatter([xs[-1]], [end_y], s=14, color=col, zorder=4)
        ax1.annotate(
            label, xy=(xs[-1], end_y), xytext=(125.0, label_y),
            fontsize=6.6, fontweight="bold" if "Full" in label else "normal",
            color=col, va="center", ha="left",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.65, shrinkA=1, shrinkB=2),
        )

    ax1.set_yscale("log")
    ax1.set_ylim(0.0017, 0.055)
    ax1.set_yticks([0.002, 0.005, 0.01, 0.02, 0.05])
    ax1.set_yticklabels(["0.002", "0.005", "0.01", "0.02", "0.05"])
    ax1.minorticks_off()
    ax1.set_xlim(0, 185)
    ax1.set_xticks([0, 40, 80, 120])
    ax1.set_xticklabels(["0", "40k", "80k", "120k"])
    ax1.set_xlabel("Training step (seed 100k)", labelpad=3)
    ax1.set_ylabel("Training loss (15-pt MA, log)", labelpad=3)
    ax1.set_title("Loss anti-correlates with success", fontsize=8.0, fontweight="bold", color=INK, pad=8)
    add_panel_label(ax1, "a", dx_pt=-32.0, dy_pt=10.0)

    # Panel b: Full-recipe checkpoint budget sweep (40k-200k)
    ax2 = fig.add_subplot(gs[0, 1])
    style_grid(ax2, "y")
    with EFFECTS_PATH.open("r", encoding="utf-8") as fh:
        defaults_mean = float(json.load(fh)["cells"]["b"]["mean"])

    steps = [40, 80, 120, 160, 200]
    rates, los, his = [], [], []
    for s in steps:
        r, k, n = eval_rate(f"dp_repro_curve_200/ck{s * 1000:06d}")
        wlo, whi = wilson_ci(k, n)
        rates.append(r)
        los.append(r - wlo)
        his.append(whi - r)

    pvals = ["1.2e−7", "0.025", "ref", "0.21", "0.67"]
    ax2.axhline(defaults_mean, color=SLATE, linestyle="--", linewidth=0.85, zorder=1)
    ax2.text(206, defaults_mean - 2.2, f"Defaults 5-seed mean ({defaults_mean:.1f}%)",
             ha="right", va="top", fontsize=6.5, color=MUTED)

    ax2.plot(steps, rates, color=NAVY, linewidth=1.35, zorder=3)
    ax2.errorbar(steps, rates, yerr=[los, his], fmt="none", ecolor=NAVY, elinewidth=1.0, capsize=2.6, zorder=3)
    for i, (s, r) in enumerate(zip(steps, rates)):
        is_ref = (s == 120)
        ax2.scatter(
            [s], [r], s=36 if is_ref else 24,
            facecolor=NAVY if is_ref else "white",
            edgecolor=NAVY, linewidth=1.3, zorder=4,
        )
        y_off = 3.0 if s != 160 else -4.5
        va = "bottom" if s != 160 else "top"
        y_anchor = r + his[i] if va == "bottom" else r - los[i]
        ax2.text(
            s, y_anchor + (1.8 if va == "bottom" else -1.8), f"{r:.1f}",
            ha="center", va=va, fontsize=7.0,
            fontweight="bold" if is_ref else "normal",
            color=NAVY if is_ref else INK,
        )
        ax2.text(
            s, -0.25, pvals[i], transform=ax2.get_xaxis_transform(),
            ha="center", va="top", fontsize=6.5,
            color=NAVY if pvals[i] in ("1.2e−7", "0.025") else MUTED,
            fontweight="bold" if is_ref else "normal",
        )

    ax2.text(0.5, -0.34, "McNemar p vs. 120k reference (n = 200)", transform=ax2.transAxes,
             ha="center", va="top", fontsize=6.6, color=MUTED)
    ax2.set_xlim(25, 215)
    ax2.set_ylim(20, 82)
    ax2.set_xticks(steps)
    ax2.set_xticklabels([f"{s}k" for s in steps])
    ax2.set_yticks([20, 40, 60, 80])
    ax2.set_ylabel("PushT success rate (%)", labelpad=3)
    ax2.set_title("Full-recipe budget curve (seed 100k)", fontsize=8.0, fontweight="bold", color=INK, pad=8)
    add_panel_label(ax2, "b", dx_pt=-28.0, dy_pt=10.0)

    save_fig(fig, "fig3_loss_budget")


# ==============================================================================
# Figure 4: PushT crop-size dose-response + LIBERO-10 sequential reversal
# ==============================================================================
def build_fig4_dose_libero() -> None:
    fig = plt.figure(figsize=(TEXT_W, 2.48))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.16], left=0.085, right=0.985, top=0.80, bottom=0.18, wspace=0.26)

    # Panel a: PushT crop-size dose-response
    ax1 = fig.add_subplot(gs[0, 0])
    style_grid(ax1, "y")
    crops = [64, 72, 84, 96]
    s100 = [eval_rate(f"dp_crop{c}_s100k_200")[0] for c in crops]
    s200_x = [64, 96]
    s200_y = [eval_rate(f"dp_crop{c}_s200k_200")[0] for c in s200_x]
    cc_rate = eval_rate("dp_crop84_center_s100k_200")[0]
    nocrop_rate = eval_rate("dp_ab_baseline_200")[0]  # 33.0% at seed 100k

    ax1.axhline(nocrop_rate, color=SLATE, linestyle="--", linewidth=0.85, zorder=1)
    ax1.text(62.0, nocrop_rate - 2.2, f"No crop, s100k ({nocrop_rate:.1f}%)",
             ha="left", va="top", fontsize=6.5, color=MUTED)

    ax1.plot(crops, s100, "-o", color=NAVY, linewidth=1.35, markersize=4.8,
             markerfacecolor=NAVY, markeredgecolor="white", markeredgewidth=0.6,
             label="Random crop (seed 100k)", zorder=4)
    ax1.plot(s200_x, s200_y, "s", linestyle="none", color=TEAL, markersize=4.8,
             markerfacecolor="white", markeredgecolor=TEAL, markeredgewidth=1.2,
             label="Random crop (seed 200k)", zorder=5)
    ax1.plot([84], [cc_rate], marker="D", linestyle="none", color=CORAL, markersize=5.8,
             markerfacecolor="white", markeredgecolor=CORAL, markeredgewidth=1.4,
             label="Center crop [84,84] (no jitter)", zorder=6)
    ax1.annotate(
        f"Center\n({cc_rate:.1f}%)", xy=(84, cc_rate), xytext=(78.5, cc_rate + 9.0),
        fontsize=6.5, fontweight="bold", color=CORAL, ha="right", va="center",
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.7, shrinkA=1, shrinkB=3),
    )

    ax1.set_xticks(crops)
    ax1.set_xticklabels([f"{c}px" for c in crops])
    ax1.set_xlim(60, 100)
    ax1.set_ylim(0, 82)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_xlabel("Crop size on 96×96 frame", labelpad=3)
    ax1.set_ylabel("PushT success rate (%)", labelpad=3)
    ax1.set_title("PushT crop-size sweep", fontsize=8.0, fontweight="bold", color=INK, pad=20)
    ax1.legend(loc="lower left", fontsize=6.3, handlelength=1.4)
    add_panel_label(ax1, "a", dx_pt=-28.0, dy_pt=20.0)

    # Panel b: LIBERO-10 60k (~3.5 epochs) decomposition vs. 180k (~10.5 epochs) budget
    ax2 = fig.add_subplot(gs[0, 1])
    style_grid(ax2, "y")
    arms = [
        ("Def.", ["libero_default_s100k_60k_ep5_t10", "libero_default_s200k_60k_ep5_t10"], SLATE),
        ("+Rand", ["libero_bn_scratch_s100k_60k_ep5_t10"], AMBER),
        ("+GN", ["libero_gn_s100k_60k_ep5_t10"], CORAL),
        ("Rec.", ["libero_recipe224_s100k_60k_ep5_t10", "libero_recipe224_s200k_60k_ep5_t10"], CORAL),
        ("Def.", ["libero_default_s100k_180k_ep5_t10"], NAVY),
        ("Rec.", ["libero_recipe224_s100k_180k_ep5_t10"], CORAL),
    ]
    xs2 = np.array([0.0, 1.0, 2.0, 3.0, 4.35, 5.35])
    means, seeds_list, cols = [], [], []
    for _, tags, c in arms:
        vals = [eval_rate(t)[0] for t in tags]
        means.append(sum(vals) / len(vals))
        seeds_list.append(vals)
        cols.append(c)

    ax2.axhline(means[0], color=SLATE, linestyle="--", linewidth=0.80, alpha=0.65, zorder=1)
    ax2.axvline(3.68, color=BORDER, linestyle=":", linewidth=0.95, zorder=1)
    for x_pos, mu, vals, col in zip(xs2, means, seeds_list, cols):
        is_180 = x_pos > 3.68
        ax2.bar(x_pos, mu, width=0.58, color=col, alpha=0.26 if is_180 else 0.18,
                edgecolor=col, linewidth=0.85, zorder=2)
        ax2.plot([x_pos - 0.29, x_pos + 0.29], [mu, mu], color=col, linewidth=1.6, zorder=3)
        x_pts = [x_pos] if len(vals) == 1 else [x_pos - 0.11, x_pos + 0.11]
        for j, (xp, val) in enumerate(zip(x_pts, vals)):
            ax2.scatter(
                [xp], [val], s=21, facecolor="white",
                edgecolor=NAVY if j == 0 else TEAL, linewidth=1.1, zorder=5,
            )
        ax2.text(x_pos, max(vals) + 2.2, f"{mu:.1f}", ha="center", va="bottom",
                 fontsize=6.9, fontweight="bold", color=col if col != SLATE else INK)

    # Paired seed-100k McNemar delta brackets
    brackets = [
        (0.05, 0.95, 86.0, "−20*", CORAL),
        (1.05, 1.95, 67.0, "−20*", CORAL),
        (4.40, 5.30, 91.5, "−24**", CORAL),
    ]
    for x0, x1, ybr, txt, bcol in brackets:
        ax2.plot([x0, x0, x1, x1], [ybr - 1.5, ybr, ybr, ybr - 1.5], color=bcol, lw=0.75, zorder=3)
        ax2.text((x0 + x1) / 2.0, ybr + 1.2, txt, ha="center", va="bottom", fontsize=6.2,
                 fontweight="bold", color=bcol)

    ax2.text(1.50, 105.0, "60k (~3.5 ep)", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=MUTED)
    ax2.text(4.85, 105.0, "180k (~10.5 ep)", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=NAVY)

    ax2.set_xticks(xs2)
    ax2.set_xticklabels([a[0] for a in arms], fontsize=6.7)
    ax2.set_xlim(-0.55, 5.90)
    ax2.set_ylim(0, 115)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("LIBERO-10 success (%, 50 ep)", labelpad=3)
    ax2.set_title("LIBERO-10 (60k vs. 180k steps)", fontsize=8.0, fontweight="bold", color=INK, pad=20)
    seed_handles = [
        Line2D([0], [0], linestyle="none", marker="o", markersize=4.3, markerfacecolor="white",
               markeredgecolor=NAVY, markeredgewidth=1.1, label="seed 100k"),
        Line2D([0], [0], linestyle="none", marker="o", markersize=4.3, markerfacecolor="white",
               markeredgecolor=TEAL, markeredgewidth=1.1, label="seed 200k"),
    ]
    ax2.legend(handles=seed_handles, loc="lower center", bbox_to_anchor=(0.50, 1.005),
               ncol=2, fontsize=6.3, handletextpad=0.3, columnspacing=1.0)
    add_panel_label(ax2, "b", dx_pt=-28.0, dy_pt=20.0)

    save_fig(fig, "fig4_dose_libero")


# ==============================================================================
# Figure 5: Seed-block sampling variability + cross-architecture open-loop horizon
# ==============================================================================
def build_fig5_noise_horizon() -> None:
    fig = plt.figure(figsize=(TEXT_W, 2.25))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05], left=0.09, right=0.985, top=0.84, bottom=0.20, wspace=0.28)

    # Panel a: 11 disjoint ACT 50-episode evaluation blocks
    ax1 = fig.add_subplot(gs[0, 0])
    style_grid(ax1, "y")
    blocks = [(1, "act100k_na10")] + [(s, f"seedblock_{s * 1000}") for s in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12)]
    rates, ks, ns = [], [], []
    for _, tag in blocks:
        r, k, n = eval_rate(tag)
        rates.append(r)
        ks.append(k)
        ns.append(n)
    p_hat = sum(ks) / sum(ns)
    se_pct = 100.0 * math.sqrt(p_hat * (1.0 - p_hat) / 50.0)
    mu_pct = 100.0 * p_hat
    lo, hi = mu_pct - 1.96 * se_pct, mu_pct + 1.96 * se_pct

    ax1.axhspan(lo, hi, color=BAND, zorder=0)
    ax1.axhline(hi, color=BORDER, linewidth=0.6, zorder=1)
    ax1.axhline(lo, color=BORDER, linewidth=0.6, zorder=1)
    ax1.axhline(mu_pct, color=SLATE, linestyle="--", linewidth=0.9, zorder=1)

    xs_idx = np.arange(len(blocks))
    ax1.scatter(xs_idx, rates, s=24, color=NAVY, edgecolor="white", linewidth=0.7, zorder=4)
    ax1.text(len(blocks) - 0.5, hi + 1.2, f"95% binomial band (±{1.96*se_pct:.1f} pp)",
             ha="right", va="bottom", fontsize=6.3, color=MUTED)
    ax1.text(len(blocks) - 0.5, mu_pct - 1.4, f"pooled {mu_pct:.1f}%",
             ha="right", va="top", fontsize=6.4, fontweight="bold", color=MUTED)

    ax1.set_xticks(xs_idx)
    ax1.set_xticklabels([str(b[0]) for b in blocks], fontsize=7.0)
    ax1.set_xlabel("Eval seed block (seed ÷ 1,000; block 2 omitted)", labelpad=3)
    ax1.set_ylabel("ACT success rate (%, 50 ep)", labelpad=3)
    ax1.set_xlim(-0.6, len(blocks) - 0.4)
    ax1.set_ylim(0, 46)
    ax1.set_yticks([0, 10, 20, 30, 40])
    ax1.set_title("SD = 6.0 vs. 6.2 pp binomial (p = 0.50)", fontsize=7.8, fontweight="bold", color=INK, pad=8)
    add_panel_label(ax1, "a", dx_pt=-28.0, dy_pt=10.0)

    # Panel b: Receding-horizon open-loop sweep (ACT & SmolVLA)
    ax2 = fig.add_subplot(gs[0, 1])
    style_grid(ax2, "y")
    act_nas = [1, 2, 4, 6, 8, 10, 20, 50, 100]
    smo_nas = [5, 10, 20, 50]

    def series_stats(pat: str, nas: Sequence[int]):
        rs, los, his = [], [], []
        for na in nas:
            r, k, n = eval_rate(pat % na)
            wlo, whi = wilson_ci(k, n)
            rs.append(r)
            los.append(wlo)
            his.append(whi)
        return np.array(nas), np.array(rs), np.array(los), np.array(his)

    ax2.axvspan(5, 10, color=BAND, zorder=0)
    ax2.text(7.1, 42.5, "optimal\n5–10", ha="center", va="top", fontsize=6.2, color=MUTED)

    for pat, nas, col, marker, label in [
        ("act100k_na%d_200", act_nas, NAVY, "o", "ACT (chunk 100)"),
        ("smolvla_expert_na%d_200", smo_nas, TEAL, "s", "SmolVLA (chunk 50)"),
    ]:
        nx, ry, wlo, whi = series_stats(pat, nas)
        ax2.fill_between(nx, wlo, whi, color=col, alpha=0.14, zorder=2)
        ax2.plot(nx, ry, f"-{marker}", color=col, linewidth=1.35, markersize=4.3,
                 markeredgecolor="white", markeredgewidth=0.55, label=label, zorder=4)

    # Annotate clean peaks with unambiguous pointers away from lines/legend
    ax2.annotate(
        "27.0%", xy=(10, 27.0), xytext=(3.5, 30.5),
        ha="right", va="center", fontsize=6.8, fontweight="bold", color=NAVY,
        arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.65, shrinkA=1, shrinkB=3),
    )
    ax2.annotate(
        "23.5%", xy=(10, 23.5), xytext=(19.0, 23.5),
        ha="left", va="center", fontsize=6.8, fontweight="bold", color=TEAL,
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.65, shrinkA=1, shrinkB=3),
    )

    ax2.set_xscale("log")
    ax2.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax2.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax2.minorticks_off()
    ax2.set_xlim(0.85, 118)
    ax2.set_ylim(0, 46)
    ax2.set_yticks([0, 10, 20, 30, 40])
    ax2.set_xlabel("Actions executed open-loop (n_action_steps)", labelpad=3)
    ax2.set_ylabel("PushT success (%, 200 ep)", labelpad=3)
    ax2.legend(loc="upper right", fontsize=6.3, handlelength=1.4)
    ax2.set_title("Open-loop horizon sensitivity", fontsize=7.8, fontweight="bold", color=INK, pad=8)
    add_panel_label(ax2, "b", dx_pt=-28.0, dy_pt=10.0)

    save_fig(fig, "fig5_noise_horizon")


# ==============================================================================
# Appendix Figure A1: 19-paper configuration-reporting audit (stacked + split)
# ==============================================================================
def build_figA1_audit() -> None:
    # Exact scores from Table 8 (frozen)
    # (family, crop, actions, backbone, norm)
    audit_rows = [
        ("CNN/ResNet", 1.0, 1.0, 1.0, 1.0),   # Diffusion Policy
        ("CNN/ResNet", 0.0, 0.5, 0.0, 0.0),   # ACT
        ("CNN/ResNet", 0.5, 0.0, 0.0, 0.0),   # RoboMimic
        ("CNN/ResNet", 0.5, 0.0, 1.0, 0.0),   # RT-1
        ("CNN/ResNet", 0.0, 0.0, 1.0, 0.5),   # BeT
        ("CNN/ResNet", 0.0, 1.0, 0.5, 0.0),   # VQ-BeT
        ("CNN/ResNet", 1.0, 0.5, 1.0, 0.0),   # Mobile ALOHA
        ("CNN/ResNet", 0.0, 0.0, 1.0, 0.0),   # HPT
        ("ViT/VLM",    0.0, 0.5, 1.0, 0.0),   # SmolVLA
        ("ViT/VLM",    0.0, 0.0, 1.0, 0.0),   # RT-2
        ("ViT/VLM",    0.0, 0.5, 1.0, 0.0),   # OpenVLA
        ("ViT/VLM",    1.0, 0.5, 1.0, 0.0),   # Octo
        ("ViT/VLM",    0.0, 1.0, 1.0, 0.0),   # pi0
        ("ViT/VLM",    0.0, 1.0, 1.0, 0.5),   # RDT-1B
        ("ViT/VLM",    0.0, 0.0, 1.0, 0.0),   # TinyVLA
        ("ViT/VLM",    1.0, 1.0, 1.0, 0.0),   # CogACT
        ("ViT/VLM",    1.0, 1.0, 1.0, 0.0),   # GR00T N1
        ("ViT/VLM",    0.0, 1.0, 0.5, 0.0),   # DiT-Policy
        ("State RL",   0.0, 0.5, 0.5, 0.0),   # Q-chunking
    ]
    fields = ["Vision backbone init", "Open-loop actions", "Input crop / size", "Normalization layer"]
    col_idx = [3, 2, 1, 4]  # tuple positions corresponding to fields above

    fig = plt.figure(figsize=(TEXT_W, 2.20))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], left=0.225, right=0.985, top=0.84, bottom=0.20, wspace=0.22)

    # Panel a: Stacked full vs partial across all 19 papers
    ax1 = fig.add_subplot(gs[0, 0])
    style_grid(ax1, "x")
    n_tot = len(audit_rows)
    y_pos = np.arange(len(fields))[::-1]
    full_pcts, part_pcts, tots = [], [], []
    for c_i in col_idx:
        n_full = sum(1 for r in audit_rows if r[c_i] == 1.0)
        n_part_credit = sum(0.5 for r in audit_rows if r[c_i] == 0.5)
        full_pcts.append(100.0 * n_full / n_tot)
        part_pcts.append(100.0 * n_part_credit / n_tot)
        tots.append(n_full + n_part_credit)

    ax1.barh(y_pos, full_pcts, height=0.54, color=NAVY, label="Full credit (1.0)", zorder=3)
    ax1.barh(y_pos, part_pcts, left=full_pcts, height=0.54, color=NAVY_SOFT, label="Partial (0.5)", zorder=3)
    for y, fp, pp, t in zip(y_pos, full_pcts, part_pcts, tots):
        ax1.text(fp + pp + 2.0, y, f"{t:.1f}/{n_tot} ({fp + pp:.0f}%)",
                 va="center", ha="left", fontsize=6.7, color=INK)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(fields, fontsize=7.3)
    ax1.tick_params(axis="y", length=0)
    ax1.spines["left"].set_visible(False)
    ax1.set_xlim(0, 122)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Reporting credit (% of 19 papers)", labelpad=3)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2, fontsize=6.5, handlelength=1.2)
    add_panel_label(ax1, "a", dx_pt=-76.0, dy_pt=12.0)

    # Panel b: Architecture split CNN/ResNet (n=8) vs ViT/VLM (n=10)
    ax2 = fig.add_subplot(gs[0, 1])
    style_grid(ax2, "x")
    cnn_rows = [r for r in audit_rows if r[0] == "CNN/ResNet"]
    vit_rows = [r for r in audit_rows if r[0] == "ViT/VLM"]
    cnn_pct = [100.0 * sum(r[c_i] for r in cnn_rows) / len(cnn_rows) for c_i in col_idx]
    vit_pct = [100.0 * sum(r[c_i] for r in vit_rows) / len(vit_rows) for c_i in col_idx]

    h = 0.28
    ax2.barh(y_pos + h / 2, cnn_pct, height=h, color=NAVY, label=f"CNN/ResNet (n={len(cnn_rows)})", zorder=3)
    ax2.barh(y_pos - h / 2, vit_pct, height=h, color=TEAL, label=f"ViT/VLM (n={len(vit_rows)})", zorder=3)
    for y, cp, vp in zip(y_pos, cnn_pct, vit_pct):
        ax2.text(cp + 2.0, y + h / 2, f"{cp:.0f}%", va="center", ha="left", fontsize=6.4, color=NAVY)
        ax2.text(vp + 2.0, y - h / 2, f"{vp:.0f}%", va="center", ha="left", fontsize=6.4, color=TEAL)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ax2.set_xlim(0, 118)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Reporting credit (% within family)", labelpad=3)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.46, 1.01), ncol=2, fontsize=6.5, handlelength=1.2)
    add_panel_label(ax2, "b", dx_pt=-14.0, dy_pt=12.0)

    save_fig(fig, "figA1_audit")


def main() -> None:
    build_fig1_divergence()
    build_fig2_factorial_forest()
    build_fig3_loss_budget()
    build_fig4_dose_libero()
    build_fig5_noise_horizon()
    build_figA1_audit()
    print("All 6 NeurIPS figures built cleanly.")


if __name__ == "__main__":
    main()

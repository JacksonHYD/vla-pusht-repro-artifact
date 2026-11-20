#!/usr/bin/env python3
"""额外三张图：
  fig5_seeds_budget  (a) 每格 5 个种子的散点 + 均值±sd   (b) 训练预算曲线
  fig6_loss          四个配置的训练损失曲线（seed 100k）
  fig7_audit         19 篇论文对四个字段的报告率

运行：conda activate vla && python paper/make_fig_extra.py
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EVAL = "/mnt/f/vla/outputs/eval"
FIG = "/mnt/f/vla/paper/figs"
MM = 1 / 25.4

plt.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})
BLUE, GREY, DARK = "#2B6CB0", "#8A8F98", "#2D3748"


def rate(tag):
    d = json.load(open(os.path.join(EVAL, tag, "eval_info.json")))
    return d["overall"]["pc_success"]


def nostack(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------- fig5: seeds + budget ----------------
cells = [
    ("GN off\ncrop off", ["dp_ab_baseline_200", "dp_ab_baseline_s200k_200",
                          "dp_ab_baseline_s300k_200", "dp_ab_baseline_s400k_200",
                          "dp_ab_baseline_s500k_200"]),
    ("GN off\ncrop on", ["dp_ab_crop_only_200", "dp_ab_crop_only_s200k_200",
                         "dp_ab_crop_only_s300k_200", "dp_ab_crop_only_s400k_200",
                         "dp_ab_crop_only_s500k_200"]),
    ("GN on\ncrop off", ["dp_ab_gn_only_200", "dp_ab_gn_only_s200k_200",
                         "dp_ab_gn_only_s300k_200", "dp_ab_gn_only_s400k_200",
                         "dp_ab_gn_only_s500k_200"]),
    ("GN on\ncrop on", ["dp_ab_gn_crop_200", "dp_ab_gn_crop_s300k_200",
                        "dp_ab_gn_crop_s400k_200", "dp_ab_gn_crop_s500k_200",
                        "dp_ab_gn_crop_s600k_200"]),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(150 * MM, 55 * MM))
rng = np.random.default_rng(0)
for i, (_, tags) in enumerate(cells):
    v = [rate(t) for t in tags]
    ax1.scatter(np.full(len(v), i) + rng.uniform(-0.12, 0.12, len(v)), v,
                s=9, color=GREY, zorder=3, linewidths=0)
    m, sd = np.mean(v), np.std(v, ddof=1)
    ax1.plot([i - 0.28, i + 0.28], [m, m], color=BLUE, lw=1.4, zorder=4)
    ax1.plot([i, i], [m - sd, m + sd], color=BLUE, lw=0.8, zorder=4)
    ax1.text(i, m + sd + 2.0, "%.1f" % m, ha="center", va="bottom",
             fontsize=6, color=BLUE)
ax1.set_xticks(range(4))
ax1.set_xticklabels([c[0] for c in cells], fontsize=6.5)
ax1.set_ylabel("success rate (%), 200 episodes", labelpad=2)
ax1.set_ylim(0, 82)
ax1.set_xlim(-0.5, 3.5)
ax1.set_title("(a) every training seed, five per cell", fontsize=7.5, pad=3)

steps = [40, 80, 120, 160, 200]
vals = [rate("dp_repro_curve_200/ck%06d" % (s * 1000)) for s in steps]
pvals = ["$p$=1e-7", "$p$=0.025", "", "$p$=0.21", "$p$=0.67"]
ax2.plot(steps, vals, "o-", color=BLUE, ms=3.2, lw=1.0)
for s, v, p in zip(steps, vals, pvals):
    ax2.annotate("%.1f" % v, (s, v), textcoords="offset points", xytext=(0, 5),
                 ha="center", fontsize=6, color=DARK)
    if p:
        ax2.annotate(p, (s, v), textcoords="offset points", xytext=(0, -11),
                     ha="center", fontsize=5.5, color=GREY)
ax2.axhline(33.8, color="k", ls=":", lw=0.8)
ax2.text(41, 35.5, "library defaults (33.8%)", fontsize=6, va="bottom")
ax2.set_xlabel("training steps (k)")
ax2.set_ylabel("success rate (%), 200 episodes", labelpad=2)
ax2.set_xticks(steps)
ax2.set_ylim(0, 80)
ax2.set_title("(b) full recipe vs training budget", fontsize=7.5, pad=3)

for ax in (ax1, ax2):
    nostack(ax)
fig.tight_layout(w_pad=1.8)
fig.savefig(os.path.join(FIG, "fig5_seeds_budget.pdf"))
plt.close(fig)
print("fig5 done", [round(v, 1) for v in vals])


# ---------------- fig6: training loss ----------------
def parse_loss(path):
    xs, ys = [], []
    for line in open(path, errors="ignore"):
        m = re.search(r"step:(\d+)K .*?loss:([0-9.]+)", line)
        if m:
            xs.append(int(m.group(1)) * 1000)
            ys.append(float(m.group(2)))
    return np.array(xs), np.array(ys)


def smooth(y, k=15):
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


runs = [("library defaults", "/mnt/f/vla/dp_ab_baseline.log", GREY),
        ("crop only", "/mnt/f/vla/dp_ab_crop_only.log", "#4A90C2"),
        ("GN + random backbone", "/mnt/f/vla/dp_ab_gn_only.log", "#7A9E4B"),
        ("full recipe", "/mnt/f/vla/dp_ab_gn_crop.log" if os.path.exists("/mnt/f/vla/dp_ab_gn_crop.log") else "/mnt/f/vla/dp_repro.log", BLUE)]

fig, ax = plt.subplots(figsize=(89 * MM, 52 * MM))
for label, path, col in runs:
    if not os.path.exists(path):
        print("missing", path)
        continue
    x, y = parse_loss(path)
    keep = x <= 120000          # 四个配置统一截到 120k，才可比
    x, y = x[keep], y[keep]
    ys = smooth(y)
    ax.plot(x[len(x) - len(ys):], ys, lw=1.0, color=col, label="%s" % label)
    print("%-22s final loss %.4f at %d steps" % (label, y[-1], x[-1]))
ax.set_xlabel("training step")
ax.set_ylabel("diffusion training loss (moving average)", labelpad=2)
ax.set_xlim(0, 120000)
ax.set_ylim(0, 0.05)
ax.legend(frameon=False, fontsize=6, loc="upper right")
nostack(ax)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig6_loss.pdf"))
plt.close(fig)
print("fig6 done")


# ---------------- fig7: reporting audit ----------------
fields = ["vision backbone init", "actions executed open-loop",
          "input crop or resolution", "normalization layer"]
frac = [15.5, 10.0, 6.0, 2.0]
n = 19
fig, ax = plt.subplots(figsize=(89 * MM, 40 * MM))
ypos = np.arange(len(fields))[::-1]
ax.barh(ypos, [f / n * 100 for f in frac], height=0.55, color=BLUE, zorder=2)
for y, f in zip(ypos, frac):
    ax.text(f / n * 100 + 1.5, y, "%g/%d" % (f, n), va="center", fontsize=6.5, color=DARK)
ax.set_yticks(ypos)
ax.set_yticklabels(fields, fontsize=6.5)
ax.set_xlim(0, 100)
ax.set_xlabel("papers stating a value (%), of 19 audited", labelpad=2)
nostack(ax)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig7_audit.pdf"))
plt.close(fig)
print("fig7 done")
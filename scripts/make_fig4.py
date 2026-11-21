#!/usr/bin/env python3
"""fig4：左 = crop 剂量曲线（两个种子），右 = LIBERO 三臂。

数据来源：
  outputs/eval/dp_crop{64,72,84,96}_s100k_200/eval_info.json
  outputs/eval/dp_crop{64,96}_s200k_200/eval_info.json
  outputs/eval/libero_{default,gn,recipe224}_s100k_60k_ep5_t10/eval_info.json
运行：conda activate vla && python paper/make_fig4.py
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVAL = "/mnt/f/vla/outputs/eval"
OUT = "/mnt/f/vla/paper/figs/fig4_dose_libero.pdf"
MM = 1 / 25.4

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
})

BLUE = "#2B6CB0"
GREY = "#8A8F98"


def rate(tag):
    d = json.load(open(os.path.join(EVAL, tag, "eval_info.json")))
    o = d["overall"]
    return o["pc_success"], o["n_episodes"]


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(150 * MM, 58 * MM))

# ---------------- (a) crop dose ----------------
crops = [64, 72, 84, 96]
s1 = [rate("dp_crop%d_s100k_200" % c)[0] for c in crops]
s2 = [rate("dp_crop64_s200k_200")[0], None, None, rate("dp_crop96_s200k_200")[0]]
mean = [(a + b) / 2 if b is not None else a for a, b in zip(s1, s2)]

ax1.plot(crops, s1, "o-", color=BLUE, ms=3, lw=0.9, label="seed 100k")
xs = [c for c, v in zip(crops, s2) if v is not None]
ys = [v for v in s2 if v is not None]
ax1.plot(xs, ys, "s--", color=GREY, ms=3, lw=0.9, label="seed 200k")
ax1.axhline(33.0, color="k", ls=":", lw=0.8)
ax1.text(64.2, 34.6, "no crop (33.0%)", fontsize=6, va="bottom")
ax1.set_xlabel("crop size (px, on a 96-px frame)")
ax1.set_ylabel("success rate (%), 200 episodes")
ax1.set_xticks(crops)
ax1.set_ylim(0, 80)
ax1.set_xlim(60, 100)
ax1.legend(frameon=False, fontsize=6, loc="lower left")
ax1.set_title("(a) crop dose--response", fontsize=7.5, pad=3)

# ---------------- (b) LIBERO ----------------
arms = [("defaults", ["libero_default_s100k_60k_ep5_t10", "libero_default_s200k_60k_ep5_t10"]),
        ("GN + random\nbackbone", ["libero_gn_s100k_60k_ep5_t10"]),
        ("recipe\n(+crop 224)", ["libero_recipe224_s100k_60k_ep5_t10",
                                  "libero_recipe224_s200k_60k_ep5_t10"])]
means, dots = [], []
for _, tags in arms:
    v = [rate(t)[0] for t in tags]
    means.append(sum(v) / len(v))
    dots.append(v)

ax2.bar(range(3), means, width=0.55, color=[GREY, BLUE, BLUE], zorder=2)
for i, v in enumerate(dots):
    xs = [i + (j - (len(v) - 1) / 2) * 0.18 for j in range(len(v))]
    ax2.scatter(xs, v, s=10, color="white", edgecolors="k", linewidths=0.6, zorder=4)
ax2.text(0, means[0] + 3, "%.1f" % means[0], ha="center", va="bottom", fontsize=6.5)
ax2.text(1, means[1] + 3, "%.1f" % means[1], ha="center", va="bottom", fontsize=6.5)
ax2.text(2, means[2] + 3, "%.1f" % means[2], ha="center", va="bottom", fontsize=6.5)
ax2.set_xticks(range(3))
ax2.set_xticklabels([a[0] for a in arms], fontsize=6.5)
ax2.set_ylim(0, 100)
ax2.set_ylabel("success rate (%), 50 episodes", labelpad=2)
ax2.set_title("(b) LIBERO-10, same recipe", fontsize=7.5, pad=3)

for ax in (ax1, ax2):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.tight_layout(w_pad=1.6)
fig.savefig(OUT)
print("saved", OUT, "| dose means", mean, "| libero", means, "| dots", dots)
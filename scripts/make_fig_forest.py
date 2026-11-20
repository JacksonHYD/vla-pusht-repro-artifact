#!/usr/bin/env python3
"""fig8：效应量森林图 —— 主效应、交互项与四个简单效应。

数值**不写死**：从 figs/effects.json 读，那份由 paper/effect_sizes.py 用同一次
bootstrap（种子层重采样 20000 次）算出，保证正文、表格与图完全一致。
先跑：python paper/effect_sizes.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
})

BLUE, GREY, DARK = "#2B6CB0", "#8A8F98", "#2D3748"
E = json.load(open("/mnt/f/vla/paper/figs/effects.json"))

order = [("crop_main", None), ("gn_main", None), ("interaction", None),
         ("crop_gn_off", "simple effects"), ("crop_gn_on", None),
         ("gn_crop_off", None), ("gn_crop_on", None)]

rows = [("", None, None, None)]
rows.append(("", None, None, None))                     # 组标题占一行
for key, header in order:
    if header:
        rows.append(("", None, None, None))
    d = E[key]
    rows.append((d["label"], d["point"], d["lo"], d["hi"]))

n = len(rows)
fig, ax = plt.subplots(figsize=(122 * MM, 50 * MM))

headers = {1: "main effects", 4: "simple effects"}
for i, (label, pt, lo, hi) in enumerate(rows):
    y = n - 1 - i
    if pt is None:
        if i in headers:
            ax.text(0.01, y, headers[i], transform=ax.get_yaxis_transform(),
                    fontsize=6.5, style="italic", color=GREY, ha="left", va="center")
        continue
    ax.errorbar(pt, y, xerr=[[pt - lo], [hi - pt]], fmt="o", ms=3.2, color=BLUE,
                ecolor=BLUE, elinewidth=0.9, capsize=2.0, capthick=0.8, zorder=3)
    ax.text(hi + 1.8, y, "%+.1f  [%+.1f, %+.1f]" % (pt, lo, hi),
            va="center", fontsize=6, color=DARK)

ax.axvline(0, color="k", lw=0.7, ls=":", zorder=1)
ax.set_yticks([n - 1 - i for i in range(n)])
ax.set_yticklabels([r[0] for r in rows], fontsize=6.5)
ax.tick_params(axis="y", length=0)
ax.set_ylim(-0.7, n - 0.3)
ax.set_xlim(-20, 62)
ax.set_xlabel("change in success rate (pp), seed-bootstrap 95\\% interval", labelpad=2)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)

fig.tight_layout()
out = "/mnt/f/vla/paper/figs/fig8_forest.pdf"
fig.savefig(out)
print("saved", out, "| interaction", E["interaction"])
#!/usr/bin/env python3
"""fig8：效应量森林图 —— 主效应、交互项与四个简单效应，种子层 bootstrap 95% 区间。

主效应与交互项用正文里的值（seed 层重采样 20000 次）；四个简单效应由同一方法算出：
  crop @ GN关 +24.2 [18.3, 30.4]   crop @ GN开 +40.4 [35.2, 45.6]
  GN @ crop关  -9.0 [-13.6, -4.0]  GN @ crop开  +7.2 [ 0.7, 13.5]
"""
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

rows = [
    ("", None, None, None),
    ("crop (main)", 32.3, 28.3, 36.3),
    ("GN + random backbone (main)", -0.9, -4.9, 3.1),
    ("crop $\\times$ GN (interaction)", 16.2, 7.9, 24.3),
    ("", None, None, None),
    ("crop effect, GN off", 24.2, 18.3, 30.4),
    ("crop effect, GN on", 40.4, 35.2, 45.6),
    ("GN effect, crop off", -9.0, -13.6, -4.0),
    ("GN effect, crop on", 7.2, 0.7, 13.5),
]
headers = {0: "main effects", 4: "simple effects"}

n = len(rows)
fig, ax = plt.subplots(figsize=(122 * MM, 50 * MM))

for i, (label, pt, lo, hi) in enumerate(rows):
    y = n - 1 - i
    if pt is None:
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
print("saved", out)
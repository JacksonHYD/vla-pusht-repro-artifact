#!/usr/bin/env python3
"""七个效应量在**同一次** bootstrap 里算，保证彼此可比；结果写进 figs/effects.json，
`make_fig_forest.py` 和论文正文都用这一份。

方法：在每个格子内对 5 个训练种子做有放回重采样，20000 次，取 2.5/97.5 分位。
运行：python paper/effect_sizes.py
"""
import json
import os
import random

EVAL = "/mnt/f/vla/outputs/eval"
OUT = "/mnt/f/vla/paper/figs/effects.json"

CELLS = {
    "b":  ["dp_ab_baseline_200", "dp_ab_baseline_s200k_200", "dp_ab_baseline_s300k_200",
           "dp_ab_baseline_s400k_200", "dp_ab_baseline_s500k_200"],
    "c":  ["dp_ab_crop_only_200", "dp_ab_crop_only_s200k_200", "dp_ab_crop_only_s300k_200",
           "dp_ab_crop_only_s400k_200", "dp_ab_crop_only_s500k_200"],
    "g":  ["dp_ab_gn_only_200", "dp_ab_gn_only_s200k_200", "dp_ab_gn_only_s300k_200",
           "dp_ab_gn_only_s400k_200", "dp_ab_gn_only_s500k_200"],
    "gc": ["dp_ab_gn_crop_200", "dp_ab_gn_crop_s300k_200", "dp_ab_gn_crop_s400k_200",
           "dp_ab_gn_crop_s500k_200", "dp_ab_gn_crop_s600k_200"],
}


def rate(tag):
    return json.load(open(os.path.join(EVAL, tag, "eval_info.json")))["overall"]["pc_success"]


data = {k: [rate(t) for t in v] for k, v in CELLS.items()}

EFFECTS = {
    "crop_main":       ("crop (main)", lambda s: (s["c"] + s["gc"]) / 2 - (s["b"] + s["g"]) / 2),
    "gn_main":         ("GN + random backbone (main)", lambda s: (s["g"] + s["gc"]) / 2 - (s["b"] + s["c"]) / 2),
    "interaction":     ("crop x GN (interaction)", lambda s: (s["gc"] - s["g"]) - (s["c"] - s["b"])),
    "crop_gn_off":     ("crop effect, GN off", lambda s: s["c"] - s["b"]),
    "crop_gn_on":      ("crop effect, GN on", lambda s: s["gc"] - s["g"]),
    "gn_crop_off":     ("GN effect, crop off", lambda s: s["g"] - s["b"]),
    "gn_crop_on":      ("GN effect, crop on", lambda s: s["gc"] - s["c"]),
}

point = {k: f({c: sum(v) / len(v) for c, v in data.items()}) for k, (_, f) in EFFECTS.items()}

random.seed(0)
N = 20000
draws = {k: [] for k in EFFECTS}
for _ in range(N):                      # 同一次抽样算全部七个效应
    s = {c: sum(random.choices(v, k=len(v))) / len(v) for c, v in data.items()}
    for k, (_, f) in EFFECTS.items():
        draws[k].append(f(s))

out = {}
print("%-30s %6s  %s" % ("effect", "point", "95% interval"))
for k, (label, _) in EFFECTS.items():
    v = sorted(draws[k])
    lo, hi = v[int(0.025 * N)], v[int(0.975 * N)]
    out[k] = {"label": label, "point": round(point[k], 1),
              "lo": round(lo, 1), "hi": round(hi, 1)}
    print("%-30s %+6.1f  [%+.1f, %+.1f]" % (label, point[k], lo, hi))

out["cells"] = {k: {"mean": round(sum(v) / len(v), 2),
                    "sd": round((sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1)) ** 0.5, 2),
                    "values": v} for k, v in data.items()}
json.dump(out, open(OUT, "w"), indent=1)
print("\nwritten", OUT)
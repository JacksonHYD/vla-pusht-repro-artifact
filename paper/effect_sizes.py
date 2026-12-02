#!/usr/bin/env python3
"""Compute factorial cell summaries and seven contrasts under both
within-cell seed bootstrap (20,000 draws, seed 0) and calibrated Welch t
inference; write all values to paper/figs/effects.json.

Usage:
    python paper/effect_sizes.py
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "outputs" / "eval"
OUT_PATH = Path(__file__).resolve().parent / "figs" / "effects.json"

CELLS: Dict[str, List[str]] = {
    "b": [
        "dp_ab_baseline_200",
        "dp_ab_baseline_s200k_200",
        "dp_ab_baseline_s300k_200",
        "dp_ab_baseline_s400k_200",
        "dp_ab_baseline_s500k_200",
    ],
    "c": [
        "dp_ab_crop_only_200",
        "dp_ab_crop_only_s200k_200",
        "dp_ab_crop_only_s300k_200",
        "dp_ab_crop_only_s400k_200",
        "dp_ab_crop_only_s500k_200",
    ],
    "g": [
        "dp_ab_gn_only_200",
        "dp_ab_gn_only_s200k_200",
        "dp_ab_gn_only_s300k_200",
        "dp_ab_gn_only_s400k_200",
        "dp_ab_gn_only_s500k_200",
    ],
    "gc": [
        "dp_ab_gn_crop_200",
        "dp_ab_gn_crop_s300k_200",
        "dp_ab_gn_crop_s400k_200",
        "dp_ab_gn_crop_s500k_200",
        "dp_ab_gn_crop_s600k_200",
    ],
}

EFFECTS: Dict[str, Tuple[str, Dict[str, float]]] = {
    "crop_main": ("Crop main effect", {"b": -0.5, "c": 0.5, "g": -0.5, "gc": 0.5}),
    "gn_main": ("GN + random backbone (main)", {"b": -0.5, "c": -0.5, "g": 0.5, "gc": 0.5}),
    "interaction": ("Crop x (GN + random)", {"b": 1.0, "c": -1.0, "g": -1.0, "gc": 1.0}),
    "crop_gn_off": ("Crop effect | GN off, ImageNet", {"b": -1.0, "c": 1.0}),
    "crop_gn_on": ("Crop effect | GN on, random", {"g": -1.0, "gc": 1.0}),
    "gn_crop_off": ("GN + random | crop off", {"b": -1.0, "g": 1.0}),
    "gn_crop_on": ("GN + random | crop on", {"c": -1.0, "gc": 1.0}),
}


def load_rate(tag: str) -> float:
    path = EVAL_DIR / tag / "eval_info.json"
    with path.open("r", encoding="utf-8") as fh:
        return float(json.load(fh)["overall"]["pc_success"])


def mean_sd(vals: List[float]) -> Tuple[float, float]:
    mu = sum(vals) / len(vals)
    var = sum((x - mu) ** 2 for x in vals) / (len(vals) - 1)
    return mu, math.sqrt(var)


def welch_contrast(data: Dict[str, List[float]], weights: Dict[str, float]) -> Dict[str, float]:
    est = 0.0
    var_sum = 0.0
    den = 0.0
    for cell, w in weights.items():
        vals = data[cell]
        n = len(vals)
        mu, sd = mean_sd(vals)
        est += w * mu
        v_i = (w ** 2) * (sd ** 2) / n
        var_sum += v_i
        den += (v_i ** 2) / (n - 1)
    se = math.sqrt(var_sum)
    df = var_sum ** 2 / den
    t_stat = est / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    t_crit = float(stats.t.ppf(0.975, df))
    return {
        "est": est,
        "se": se,
        "df": df,
        "t": t_stat,
        "p": p_val,
        "welch_lo": round(est - t_crit * se, 1),
        "welch_hi": round(est + t_crit * se, 1),
    }


def main() -> None:
    data: Dict[str, List[float]] = {k: [load_rate(t) for t in v] for k, v in CELLS.items()}

    # Paired bootstrap draws across all 7 contrasts (seed=0, N=20000)
    random.seed(0)
    n_draws = 20000
    draws: Dict[str, List[float]] = {k: [] for k in EFFECTS}
    for _ in range(n_draws):
        sampled = {c: sum(random.choices(v, k=len(v))) / len(v) for c, v in data.items()}
        for k, (_, weights) in EFFECTS.items():
            draws[k].append(sum(w * sampled[c] for c, w in weights.items()))

    out: Dict[str, object] = {}
    print(f"{'Contrast':30s} {'Est':>6s}  {'Bootstrap CI':>16s}  {'Welch t CI':>16s}  {'df':>5s}  {'t':>6s}  {'p':>9s}")
    for k, (label, weights) in EFFECTS.items():
        v = sorted(draws[k])
        lo = v[int(0.025 * n_draws)]
        hi = v[int(0.975 * n_draws)]
        wres = welch_contrast(data, weights)
        pt = round(wres["est"], 1)
        out[k] = {
            "label": label,
            "point": pt,
            "lo": round(lo, 1),
            "hi": round(hi, 1),
            "welch_lo": wres["welch_lo"],
            "welch_hi": wres["welch_hi"],
            "se": round(wres["se"], 2),
            "df": round(wres["df"], 1),
            "t": round(wres["t"], 2),
            "p": float(f"{wres['p']:.6g}"),
        }
        print(
            f"{label:30s} {pt:+6.1f}  "
            f"[{out[k]['lo']:+5.1f}, {out[k]['hi']:+5.1f}]  "
            f"[{out[k]['welch_lo']:+5.1f}, {out[k]['welch_hi']:+5.1f}]  "
            f"{out[k]['df']:5.1f}  {out[k]['t']:+6.2f}  {wres['p']:9.5f}"
        )

    cells_out = {}
    print("\nCell summaries (n=5):")
    for k, v in data.items():
        mu, sd = mean_sd(v)
        se = sd / math.sqrt(len(v))
        t_crit = float(stats.t.ppf(0.975, len(v) - 1))
        # Exact bootstrap quantile (all 5^5 = 3125 draws via sorted mean enumeration not needed;
        # keep same weighted summary consistency)
        cells_out[k] = {
            "mean": round(mu, 2),
            "sd": round(sd, 2),
            "se": round(se, 2),
            "t_lo": round(mu - t_crit * se, 1),
            "t_hi": round(mu + t_crit * se, 1),
            "values": [round(x, 4) for x in v],
        }
        print(f"  {k:3s}: {mu:5.1f} +/- {sd:4.2f}  t4 CI [{cells_out[k]['t_lo']:.1f}, {cells_out[k]['t_hi']:.1f}]")

    out["cells"] = cells_out
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"\nWritten {OUT_PATH}")


if __name__ == "__main__":
    main()

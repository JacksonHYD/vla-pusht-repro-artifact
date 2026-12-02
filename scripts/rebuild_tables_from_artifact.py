#!/usr/bin/env python3
"""Rebuild the manuscript verification tables offline with Python 3.8+."""
import csv
import itertools
import json
import math
import random
import re
import statistics as stats
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "results" / "eval"
CODING = ROOT / "audit_phase3" / "coding"


def check(label, actual, expected, tolerance=0):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance + 1e-12):
        raise ValueError(f"{label}: expected {expected}, found {actual}")


def row(*values):
    print("| " + " | ".join(map(str, values)) + " |")


def table(title, *headers):
    print(f"\n## {title}\n")
    row(*headers)
    row(*(["---"] * len(headers)))


def outcomes(name, expected_count, libero=False):
    data = json.loads((EVAL / (name + ".json")).read_bytes())
    group, ntasks, episodes = ("libero_10", 10, 5) if libero else ("pusht", 1, 200)
    tasks = sorted(data["per_task"], key=lambda t: t["task_id"])
    check(name + " task count", len(tasks), ntasks)
    results = []
    for index, task in enumerate(tasks):
        if (task["task_group"], task["task_id"]) != (group, index):
            raise ValueError(f"{name}: missing or duplicate task {group}/{index}")
        flags = task["metrics"]["successes"]
        check(name + " episodes per task", len(flags), episodes)
        if any(type(flag) is not bool for flag in flags):
            raise ValueError(f"{name}: non-boolean episode outcome")
        results.extend(flags)
    check(name + " successes", sum(results), expected_count)
    check(name + " overall episodes", data["overall"]["n_episodes"], len(results))
    check(name + " overall rate", data["overall"]["pc_success"], rate(results))
    return results


def rate(flags):
    return 100 * sum(flags) / len(flags)


def paired(label, a, b, published):
    """Two-sided exact conditional binomial test on ordered discordant pairs."""
    check(label + " pair count", len(a), len(b))
    wins = sum(x and not y for x, y in zip(a, b))
    losses = sum(y and not x for x, y in zip(a, b))
    n = wins + losses
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    # The final printed digit determines the manuscript's rounding precision.
    reference = Decimal(published)
    check(label + " p", p, float(reference), 0.5 * 10**reference.as_tuple().exponent)
    return f"{wins}/{losses}", f"{p:.8g}"


def paired_bootstrap_ci(diffs, seed=42, n_draws=20000):
    rng = random.Random(seed)
    n = len(diffs)
    boots = sorted(100.0 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_draws))
    return boots[int(0.025 * n_draws)], boots[int(0.975 * n_draws)]


def sign_flip_p(diffs, seed=42, n_draws=20000):
    rng = random.Random(seed)
    obs = abs(sum(diffs))
    ge = sum(abs(sum(d if rng.getrandbits(1) else -d for d in diffs)) >= obs for _ in range(n_draws))
    return (ge + 1) / (n_draws + 1)


def factorial():
    table("PushT DP at 120k steps (200 episodes per training seed)",
          "Arm", "Training seeds (k)", "Success (%) by seed", "Mean +/- SD (%)",
          "Single-cell t(4) 95% CI", "Seed bootstrap 95% CI")
    first, means, by_seed = {}, {}, {}
    for arm, counts, mean, sd, intervals in (
        ("baseline", [66, 51, 80, 77, 64], 33.8, 5.8, [26.6, 41.0, 29.4, 38.1]),
        ("crop_only", [110, 116, 131, 120, 103], 58.0, 5.3, [51.4, 64.6, 54.1, 62.3]),
        ("gn_only", [57, 50, 49, 46, 46], 24.8, 2.3, [22.0, 27.6, 23.3, 26.7]),
        ("gn_crop", [127, 139, 113, 127, 146], 65.2, 6.3, [57.3, 73.1, 60.5, 70.2]),
    ):
        seeds = [100, 300, 400, 500, 600] if arm == "gn_crop" else [100, 200, 300, 400, 500]
        rates = []
        by_seed[arm] = {}
        for seed, count in zip(seeds, counts):
            suffix = "" if seed == 100 else f"_s{seed}k"
            flags = outcomes(f"dp_ab_{arm}{suffix}_200", count)
            if seed == 100:
                first[arm] = flags
            r = rate(flags)
            rates.append(r)
            by_seed[arm][seed] = r
        m, s = stats.mean(rates), stats.stdev(rates)
        means[arm] = m
        half_width = 2.776445105 * s / math.sqrt(5)
        # Enumerate all 5^5 ordered resamples. Equal-tail order statistics.
        draws = sorted(sum(sample)/5 for sample in itertools.product(rates, repeat=5))
        tail = int(0.025 * len(draws))
        bounds = [m-half_width, m+half_width, draws[tail], draws[-1-tail]]
        for actual, expected in zip([m, s] + bounds, [mean, sd] + intervals):
            check(arm, actual, expected, 0.05)
        row(arm, ", ".join(map(str, seeds)), ", ".join(f"{v:.1f}" for v in rates),
            f"{m:.1f} +/- {s:.1f}", f"[{bounds[0]:.1f}, {bounds[1]:.1f}]",
            f"[{bounds[2]:.1f}, {bounds[3]:.1f}]")
    interaction = means["gn_crop"] - means["gn_only"] - means["crop_only"] + means["baseline"]
    check("DP interaction", interaction, 16.2)
    matched = [by_seed["gn_crop"][s] - by_seed["gn_only"][s] - by_seed["crop_only"][s] + by_seed["baseline"][s]
               for s in (100, 300, 400, 500)]
    for val, exp in zip(matched, (13.0, 19.5, 12.0, 21.0)):
        check("matched block interaction", val, exp)
    bm, bs = stats.mean(matched), stats.stdev(matched)
    b_hw = 3.182446305 * bs / math.sqrt(4)
    check("matched block mean", bm, 16.4, 0.05)
    check("matched block SD", bs, 4.5, 0.05)
    check("matched block t(3) lo", bm - b_hw, 9.2, 0.05)
    check("matched block t(3) hi", bm + b_hw, 23.6, 0.05)
    drop_all_100k = stats.mean(matched[1:])
    check("3-block (excl s100k) interaction", drop_all_100k, 17.5)
    gn_crop_no100 = stats.mean([by_seed["gn_crop"][s] for s in (300, 400, 500, 600)])
    drop_full_100k = gn_crop_no100 - means["gn_only"] - means["crop_only"] + means["baseline"]
    check("full-only (excl s100k) interaction", drop_full_100k, 16.625)
    print(f"\nCrop-by-backbone interaction: {interaction:+.1f} pp (4 matched blocks: {bm:+.1f} +/- {bs:.1f} pp, "
          f"t3 CI [{bm - b_hw:+.1f}, {bm + b_hw:+.1f}]; excl. s100k all-arms {drop_all_100k:+.1f} / full-only {drop_full_100k:+.1f} pp).")
    return first


def libero_table():
    table("LIBERO-10 (10 tasks x 5 episodes per seed)", "Steps", "Arm",
          "Seed (k)", "Successes", "Success (%)", "Arm/default only", "Exact p")
    baselines, rates = {}, {}
    for steps, seed, arm, count, p in (
        (60, 100, "default", 37, None), (60, 200, "default", 33, None),
        (60, 100, "crop224", 33, "0.42"), (60, 100, "bn_scratch", 27, "0.021"),
        (60, 100, "gn", 17, "3.6e-5"), (60, 100, "recipe224", 16, "5.7e-6"),
        (60, 200, "recipe224", 17, "8.6e-4"), (180, 100, "default", 40, None),
        (180, 100, "recipe224", 28, "0.0042"),
    ):
        name = f"libero_{arm}_s{seed}k_{steps}k_ep5_t10"
        flags = outcomes(name, count, libero=True)
        rates.setdefault((steps, arm), []).append(rate(flags))
        if p is None:
            baselines[steps, seed] = flags
            test = ("-", "-")
        else:
            test = paired(name, flags, baselines[steps, seed], p)
        row(f"{steps}k", arm, seed, f"{sum(flags)}/50", f"{rate(flags):.1f}", *test)
    for arm, mean, sd in (("default", 70, 5.7), ("recipe224", 33, 1.4)):
        values = rates[60, arm]
        m, s = stats.mean(values), stats.stdev(values)
        check(arm, m, mean)
        check(arm, s, sd, 0.05)
        print(f"\n60k {arm}, two-seed mean +/- SD: {m:.1f} +/- {s:.1f}%.")


def vqbet(dp):
    table("PushT VQ-BeT (seed 100k)", "Arm", "100k successes (%)", "200k successes (%)")
    runs = {}
    for arm, counts in (("nocrop", [34, 52]), ("default", [85, 92]),
                        ("gn_nocrop", [35, 35]), ("gn_crop", [108, 106])):
        cells = []
        for steps, count in zip((100, 200), counts):
            flags = outcomes(f"vqbet_{arm}_s100k_{steps}k_200", count)
            runs[arm, steps] = flags
            cells.append(f"{sum(flags)}/200 ({rate(flags):.1f}%)")
        row(arm, *cells)
    for steps, expected, exp_p in ((100, 11.0, 0.070), (200, 15.5, 0.012)):
        int_diffs = [
            (int(gc) - int(gn)) - (int(df) - int(nc))
            for gc, gn, df, nc in zip(runs["gn_crop", steps], runs["gn_nocrop", steps],
                                       runs["default", steps], runs["nocrop", steps])
        ]
        interaction = 100.0 * sum(int_diffs) / len(int_diffs)
        ci_lo, ci_hi = paired_bootstrap_ci(int_diffs)
        sf_p = sign_flip_p(int_diffs)
        check("VQ-BeT interaction", interaction, expected)
        check("VQ-BeT interaction sign-flip p", sf_p, exp_p, 0.002)
        if steps == 200:
            check("VQ-BeT 200k interaction CI lo", ci_lo, 4.0, 0.5)
            check("VQ-BeT 200k interaction CI hi", ci_hi, 27.0, 0.5)
        print(f"\n{steps}k crop-by-backbone interaction: {interaction:+.1f} pp (bootstrap CI [{ci_lo:+.1f}, {ci_hi:+.1f}], sign-flip p={sf_p:.4f}).")
    table("DP vs VQ-BeT (200 shared episodes, DP at 120k)", "VQ-BeT steps", "Comparison",
          "DP (%)", "VQ-BeT (%)", "DP/VQ-BeT only", "Exact p")
    did_notes = []
    for steps, p_default, p_full in ((100, "0.045", "0.053"), (200, "0.0095", "0.028")):
        for d, v, p in (("baseline", "default", p_default), ("gn_crop", "gn_crop", p_full)):
            a, b = dp[d], runs[v, steps]
            row(f"{steps}k", v, f"{rate(a):.1f}", f"{rate(b):.1f}", *paired(v, a, b, p))
        did_diffs = [
            (int(dpf) - int(dpd)) - (int(vqf) - int(vqd))
            for dpf, dpd, vqf, vqd in zip(dp["gn_crop"], dp["baseline"],
                                           runs["gn_crop", steps], runs["default", steps])
        ]
        did = 100.0 * sum(did_diffs) / len(did_diffs)
        d_lo, d_hi = paired_bootstrap_ci(did_diffs)
        d_p = sign_flip_p(did_diffs)
        exp_did, exp_lo, exp_hi = (19.0, 6.5, 31.5) if steps == 100 else (23.5, 11.0, 36.0)
        check(f"{steps}k cross-policy DiD", did, exp_did)
        check(f"{steps}k cross-policy DiD CI lo", d_lo, exp_lo, 0.5)
        check(f"{steps}k cross-policy DiD CI hi", d_hi, exp_hi, 0.5)
        if steps == 200:
            check("200k cross-policy DiD sign-flip p", d_p, 0.00045, 0.00045)
        did_notes.append(f"{steps}k cross-policy DiD: {did:+.1f} pp (bootstrap CI [{d_lo:+.1f}, {d_hi:+.1f}], sign-flip p={d_p:.5f}).")
    for note in did_notes:
        print(f"\n{note}")


def audit():
    with (CODING / "adjudicated_included.csv").open(encoding="utf-8-sig", newline="") as f:
        papers = list(csv.DictReader(f))
    check("included papers", len(papers), 148)
    check("distinct included papers", len({r["paper_id"] for r in papers}), 148)
    # Proposed-only budgets and direct PDF code links use the first coder's
    # narrower source fields, as in the adjudication protocol.
    with (CODING / "coder1_hydrogen_all207.csv").open(encoding="utf-8-sig", newline="") as f:
        first_coder = {r["paper_id"]: r for r in csv.DictReader(f)}
    measures = []
    for r in papers:
        if r["stage2_decision"] != "INCLUDE":
            raise ValueError(f"Unexpected exclusion: {r['paper_id']}")
        # Strip task multiplicities (e.g. '3 x 10' means ten episodes per task).
        spec = re.sub(r"\b\d+\s*[x\u00d7]\s*", "", r["n_eval_episodes_per_task"], flags=re.I)
        episodes = list(map(int, re.findall(r"\d+", spec)))
        seeds = list(map(int, re.findall(r"\d+", r["n_train_seeds"])))
        norm = r["reports_backbone_init_norm"]
        uncertainty = r["reports_uncertainty_or_tests"]
        original = first_coder[r["paper_id"]]
        measures.append((
            norm == "init_and_norm", norm in ("init_and_norm", "norm_only"),
            r["reports_crop_aug"] == "yes_exact", r["reports_crop_aug"] == "no",
            r["reports_compute_budget"] == "steps_and_batch", max(seeds, default=0) >= 2,
            uncertainty != "none", uncertainty == "paired_test", min(episodes, default=21) <= 20,
            max(episodes, default=0) >= 50, max(episodes, default=0) > 50, r["code_released"] == "yes_url",
            original["reports_compute_budget"] == "steps_and_batch",
            original["reports_compute_budget"] == "steps_and_batch" and r["reports_compute_budget"] != "steps_and_batch",
            original["code_released"] == r["code_released"] == "yes_url",
        ))
    check("both compute subset of c1 proposed",
          sum(original["reports_compute_budget"] != "steps_and_batch" and r["reports_compute_budget"] == "steps_and_batch"
              for r in papers for original in [first_coder[r["paper_id"]]]), 0)
    labels = (("Backbone init and norm", 8), ("Any visual norm", 10), ("Exact crop/augmentation", 28),
              ("Crop/augmentation omitted", 38), ("Proposed and baseline compute", 27),
              ("At least two training seeds", 36), ("Any uncertainty or test", 62), ("Formal test", 5),
              ("At most 20 episodes on any task", 108), ("At least 50 episodes on any task", 56),
              ("Over 50 episodes on any task", 30), ("Verified public code", 64),
              ("At least proposed compute (Coder 1)", 62), ("Proposed-only compute (exclusive)", 35),
              ("Direct code URL in PDF", 25))
    table("Phase 3B adjudicated reporting rates", "Indicator", "Papers", "Rate (%)")
    for (label, expected), flags in zip(labels, zip(*measures)):
        check(label, sum(flags), expected)
        row(label, f"{sum(flags)}/{len(flags)}", f"{rate(flags):.1f}")

    data = json.loads((CODING / "kappa_hydrogen_vs_sol.json").read_bytes())
    check("double-coded PDFs", data["n_overlap"], 198)
    check("both included", data["n_both_include"], 145)
    check("disagreements", len(data["disagreements"]), 484)
    check("reported disagreements", data["disagreement_count"], 484)
    table("Phase 3B pre-adjudication agreement (198 PDFs, 145 jointly included)",
          "Indicator", "Agreed / coded", "Agreement (%)", "Cohen's kappa")
    for key, agree, kappa in (
        ("stage2_include", 181, .754), ("reports_uncertainty_any", 137, .886),
        ("eval_ep_ge50_any", 135, .856), ("multi_seed_ge2", 134, .807),
        ("eval_ep_gt50_any", 130, .721), ("reports_backbone_init_norm_5class", 122, .678),
        ("reports_compute_budget_4class", 106, .560), ("code_released_3class", 91, .361),
        ("reports_crop_aug_4class", 62, .251), ("reports_crop_aug_yes_exact", 74, .177),
    ):
        metric = data["metrics"][key]
        n = metric["n"]
        check(key + " denominator", n, 198 if key == "stage2_include" else 145)
        check(key + " agreements", metric["agree"], agree)
        observed = metric["agree"] / n
        check(key + " observed agreement", observed, metric["po"], .00005)
        check(key + " agreement %", 100 * observed, metric["percent_agreement"], .005)
        calculated = (observed - metric["pe"]) / (1 - metric["pe"])
        # The chance agreement in the archive is stored to four decimal places.
        check(key + " reconstructed kappa", calculated, metric["kappa"], .00005 + .00005/(1-metric["pe"]))
        check(key + " manuscript kappa", metric["kappa"], kappa, .0005)
        shown = Decimal(str(metric["kappa"])).quantize(Decimal(".001"), rounding=ROUND_HALF_UP)
        row(key, f"{metric['agree']}/{n}", f"{100*observed:.1f}", shown)


if __name__ == "__main__":
    try:
        dp = factorial()
        libero_table()
        vqbet(dp)
        audit()
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, csv.Error) as error:
        sys.exit(f"FAIL: {error}")
    print("\nPASS: all verification tables match.")

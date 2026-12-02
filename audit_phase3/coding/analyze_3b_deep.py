#!/usr/bin/env python3
"""Deep Phase 3B audit over Hydrogen Coder 1 outputs (n=157 included, N=207 total)."""

from __future__ import annotations

import csv
import json
import math
import pathlib
import re
from collections import Counter
from urllib.parse import urlparse

import fitz  # PyMuPDF
from scipy.stats import fisher_exact

ROOT = pathlib.Path(__file__).resolve().parent.parent
CODING_DIR = ROOT / "coding"
PDF_TEXT_DIR = ROOT / "pdf_text"

BOILERPLATE_HOSTS = {
    "arxiv.org",
    "doi.org",
    "dx.doi.org",
    "creativecommons.org",
    "neurips.cc",
    "nips.cc",
    "openreview.net",
    "proceedings.mlr.press",
    "mlr.press",
    "orcid.org",
    "acm.org",
    "dl.acm.org",
    "ieee.org",
    "ieeexplore.ieee.org",
    "springer.com",
    "link.springer.com",
    "wikipedia.org",
    "en.wikipedia.org",
    "youtube.com",
    "www.youtube.com",
    "youtu.be",
    "w3.org",
    "purl.org",
}

URL_RE = re.compile(r"https?://[^\s<>\"'\)\]\},;]+", re.IGNORECASE)
BENCH_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^real", re.IGNORECASE), "Real"),
    (re.compile(r"^libero", re.IGNORECASE), "LIBERO"),
    (re.compile(r"^robomimic", re.IGNORECASE), "Robomimic"),
    (re.compile(r"^mimicgen", re.IGNORECASE), "MimicGen"),
    (re.compile(r"^rlbench", re.IGNORECASE), "RLBench"),
    (re.compile(r"^simpler", re.IGNORECASE), "SIMPLER"),
    (re.compile(r"^calvin", re.IGNORECASE), "CALVIN"),
    (re.compile(r"^pusht", re.IGNORECASE), "PushT"),
    (re.compile(r"^meta-?world", re.IGNORECASE), "Meta-World"),
    (re.compile(r"^robocasa", re.IGNORECASE), "RoboCasa"),
    (re.compile(r"^aloha", re.IGNORECASE), "ALOHA"),
    (re.compile(r"^adroit", re.IGNORECASE), "Adroit"),
    (re.compile(r"^dexart", re.IGNORECASE), "DexArt"),
    (re.compile(r"^ogbench", re.IGNORECASE), "OGBench"),
    (re.compile(r"^isaac\s*gym", re.IGNORECASE), "IsaacGym"),
    (re.compile(r"^robotwin", re.IGNORECASE), "RoboTwin"),
]


def is_boilerplate_host(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return True
    if not host:
        return True
    return any(host == bh or host.endswith("." + bh) for bh in BOILERPLATE_HOSTS)


def clean_url(u: str) -> str:
    return u.strip().rstrip(".,;:)]}>\"'")


def extract_pdf_urls(pdf_path: pathlib.Path, page_texts: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Return (non_boilerplate_all_urls, github_com_urls, page1_or_proj_urls)."""
    annot_urls: list[str] = []
    page1_urls: list[str] = []
    doc = fitz.open(str(pdf_path))
    try:
        for idx, page in enumerate(doc):
            for lk in page.get_links():
                uri = lk.get("uri")
                if uri and uri.lower().startswith(("http://", "https://")):
                    cu = clean_url(uri)
                    annot_urls.append(cu)
                    if idx == 0:
                        page1_urls.append(cu)
    finally:
        doc.close()

    text_urls: list[str] = []
    for idx, txt in enumerate(page_texts):
        for m in URL_RE.finditer(txt):
            cu = clean_url(m.group(0))
            text_urls.append(cu)
            if idx == 0:
                page1_urls.append(cu)

    all_clean: list[str] = []
    seen: set[str] = set()
    for u in annot_urls + text_urls:
        if u not in seen and not is_boilerplate_host(u):
            seen.add(u)
            all_clean.append(u)

    github_urls = [u for u in all_clean if "github.com/" in u.lower()]
    proj_domain_urls = [
        u
        for u in all_clean
        if ("github.io" in u.lower() or "sites.google.com" in u.lower())
    ]
    return all_clean, github_urls, proj_domain_urls


def classify_pdf_url_disclosure(
    row: dict[str, str], all_urls: list[str], proj_domain_urls: list[str]
) -> str:
    cr = row["code_released"]
    if cr == "yes_url":
        return "direct_code_repo_in_pdf"

    qn = f"{row.get('evidence_page_quote', '')} {row.get('reviewer_note', '')}"
    has_proj_signal = bool(proj_domain_urls) or bool(
        re.search(r"github\.io|sites\.google|project\s*(?:page|web\s*page|site)|homepage|webpage", qn, re.I)
        and (bool(URL_RE.search(qn)) or bool(all_urls))
    )
    if has_proj_signal:
        return "project_page_only_in_pdf"
    if cr == "promised":
        return "promised_no_url"
    return "no_url_in_pdf"


def parse_eval_episodes(val: str) -> dict:
    s = (val or "").strip()
    if s == "not_reported":
        return {
            "reported": False,
            "partial": False,
            "nums": [],
            "min_ep": None,
            "max_ep": None,
            "bin_max": "not_reported",
            "bin_min": "not_reported",
        }
    partial = "not_reported" in s.lower()
    cleaned = re.sub(r"\b\d+\s*[x×]\s*", "", s, flags=re.IGNORECASE)
    nums = [int(x) for x in re.findall(r"\d+", cleaned)]
    if not nums:
        raise ValueError(f"Unparsed n_eval_episodes_per_task value: {val!r}")
    mn, mx = min(nums), max(nums)
    return {
        "reported": True,
        "partial": partial,
        "nums": nums,
        "min_ep": mn,
        "max_ep": mx,
        "bin_max": bucket_ep(mx),
        "bin_min": bucket_ep(mn),
    }


def bucket_ep(v: int) -> str:
    if v <= 10:
        return "<=10"
    if v <= 20:
        return "11-20"
    if v <= 50:
        return "21-50"
    return ">50"


def classify_env_regime(benchmarks: str) -> str:
    parts = [p.strip() for p in benchmarks.split(";") if p.strip()]
    has_real = any(p.lower().startswith("real") for p in parts)
    has_sim = any(not p.lower().startswith("real") for p in parts)
    if has_real and has_sim:
        return "Sim+Real"
    if has_real:
        return "Real-only"
    return "Sim-only"


def normalize_benchmark(tok: str) -> str:
    t = tok.strip()
    for pat, label in BENCH_RULES:
        if pat.search(t):
            return label
    return t


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "pct": 0.0, "lo": 0.0, "hi": 0.0}
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return {
        "k": k,
        "n": n,
        "pct": round(100.0 * p, 1),
        "lo": round(100.0 * max(0.0, center - half), 1),
        "hi": round(100.0 * min(1.0, center + half), 1),
    }


def fisher_2groups(g1_flags: list[bool], g2_flags: list[bool]) -> dict:
    k1, n1 = sum(g1_flags), len(g1_flags)
    k2, n2 = sum(g2_flags), len(g2_flags)
    _, p = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")
    return {
        "g1": wilson_ci(k1, n1),
        "g2": wilson_ci(k2, n2),
        "diff_pp": round(100.0 * (k1 / n1 - k2 / n2), 1) if (n1 and n2) else 0.0,
        "fisher_p": float(p),
    }


def quantile_stats(vals: list[int]) -> dict:
    if not vals:
        return {"n": 0, "median": None, "q25": None, "q75": None, "min": None, "max": None}
    s = sorted(vals)
    n = len(s)

    def pct(q: float) -> float:
        idx = q * (n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return float(s[lo])
        return round(s[lo] + (idx - lo) * (s[hi] - s[lo]), 1)

    return {
        "n": n,
        "median": pct(0.5),
        "q25": pct(0.25),
        "q75": pct(0.75),
        "min": s[0],
        "max": s[-1],
    }


def summarize_ep_group(recs: list[dict]) -> dict:
    n = len(recs)
    rep = [r for r in recs if r["ep"]["reported"]]
    bins_max = Counter(r["ep"]["bin_max"] for r in recs)
    bins_min = Counter(r["ep"]["bin_min"] for r in recs)
    return {
        "n": n,
        "reported_n": len(rep),
        "max_ep_stats": quantile_stats([r["ep"]["max_ep"] for r in rep]),
        "min_ep_stats": quantile_stats([r["ep"]["min_ep"] for r in rep]),
        "bins_max": {b: bins_max.get(b, 0) for b in ("<=10", "11-20", "21-50", ">50", "not_reported")},
        "bins_min": {b: bins_min.get(b, 0) for b in ("<=10", "11-20", "21-50", ">50", "not_reported")},
        "gt50_any": wilson_ci(sum(r["flags"]["eval_ep_gt50_any"] for r in recs), n),
        "ge50_any": wilson_ci(sum(r["flags"]["eval_ep_ge50_any"] for r in recs), n),
        "gt50_min": wilson_ci(sum(r["flags"]["eval_ep_gt50_min"] for r in recs), n),
        "le20_min": wilson_ci(sum(r["flags"]["eval_ep_le20_min"] for r in recs), n),
        "le10_min": wilson_ci(sum(r["flags"]["eval_ep_le10_min"] for r in recs), n),
    }


def is_multi_seed(val: str) -> bool:
    if not val or val in ("not_reported", "NA"):
        return False
    nums = [int(x) for x in re.findall(r"\d+", str(val))]
    return bool(nums) and max(nums) >= 2


def fmt_ci(d: dict) -> str:
    return f"{d['k']}/{d['n']} ({d['pct']:.1f}%, [{d['lo']:.1f}, {d['hi']:.1f}])"


def main() -> None:
    inc_rows = list(csv.DictReader((CODING_DIR / "coder1_hydrogen_included.csv").open(encoding="utf-8")))
    all_rows = list(csv.DictReader((CODING_DIR / "coder1_hydrogen_all207.csv").open(encoding="utf-8")))

    records: list[dict] = []
    github_url_audit: list[dict] = []

    for r in inc_rows:
        pid = r["paper_id"]
        pt = json.loads((PDF_TEXT_DIR / f"{pid}.json").read_text(encoding="utf-8"))
        pdf_path = pathlib.Path(pt["pdf_path"])
        page_texts = [pg["text"] for pg in pt["pages"]]

        all_urls, github_urls, proj_domain_urls = extract_pdf_urls(pdf_path, page_texts)
        pdf_disclosure = classify_pdf_url_disclosure(r, all_urls, proj_domain_urls)
        if r["code_released"] != "yes_url" and github_urls:
            github_url_audit.append(
                {
                    "paper_id": pid,
                    "venue_year": r["venue_year"],
                    "title": r["title"],
                    "code_released": r["code_released"],
                    "github_urls_in_pdf": github_urls,
                    "reviewer_note": r["reviewer_note"],
                }
            )

        ep = parse_eval_episodes(r["n_eval_episodes_per_task"])
        env_regime = classify_env_regime(r["benchmarks"])
        suites = sorted({normalize_benchmark(tok) for tok in r["benchmarks"].split(";") if tok.strip()})

        flags = {
            "crop_exact": r["reports_crop_aug"] == "yes_exact",
            "crop_no": r["reports_crop_aug"] == "no",
            "init_and_norm": r["reports_backbone_init_norm"] == "init_and_norm",
            "any_norm": r["reports_backbone_init_norm"] in ("init_and_norm", "norm_only"),
            "compute_full": r["reports_compute_budget"] == "steps_and_batch",
            "multi_seed_ge2": is_multi_seed(r["n_train_seeds"]),
            "uncertainty_any": r["reports_uncertainty_or_tests"] != "none",
            "paired_test": r["reports_uncertainty_or_tests"] == "paired_test",
            "eval_ep_gt50_any": bool(ep["reported"] and ep["max_ep"] > 50),
            "eval_ep_ge50_any": bool(ep["reported"] and ep["max_ep"] >= 50),
            "eval_ep_gt50_min": bool(ep["reported"] and ep["min_ep"] > 50),
            "eval_ep_le20_min": bool(ep["reported"] and ep["min_ep"] <= 20),
            "eval_ep_le10_min": bool(ep["reported"] and ep["min_ep"] <= 10),
            "code_direct_url": r["code_released"] == "yes_url",
            "code_direct_or_project_url": pdf_disclosure in ("direct_code_repo_in_pdf", "project_page_only_in_pdf"),
        }

        records.append(
            {
                "paper_id": pid,
                "venue_year": r["venue_year"],
                "title": r["title"],
                "policy_family": r["policy_family"],
                "benchmarks": r["benchmarks"],
                "suites": suites,
                "env_regime": env_regime,
                "code_released": r["code_released"],
                "pdf_url_disclosure": pdf_disclosure,
                "n_eval_episodes_per_task": r["n_eval_episodes_per_task"],
                "ep": ep,
                "flags": flags,
            }
        )

    # 1) Code disclosure audit
    url_disclosure_overall = dict(Counter(x["pdf_url_disclosure"] for x in records).most_common())
    url_disclosure_by_venue = {
        v: dict(Counter(x["pdf_url_disclosure"] for x in records if x["venue_year"] == v).most_common())
        for v in ("NeurIPS2025", "CoRL2025")
    }

    # 2) Eval episode breakdown
    eval_summary = {
        "overall": summarize_ep_group(records),
        "by_venue": {v: summarize_ep_group([x for x in records if x["venue_year"] == v]) for v in ("NeurIPS2025", "CoRL2025")},
        "by_env_regime": {er: summarize_ep_group([x for x in records if x["env_regime"] == er]) for er in ("Sim-only", "Sim+Real", "Real-only")},
    }

    # 3) Venue comparisons with Wilson CI & Fisher exact p
    neurips_recs = [x for x in records if x["venue_year"] == "NeurIPS2025"]
    corl_recs = [x for x in records if x["venue_year"] == "CoRL2025"]
    indicators = [
        "crop_exact",
        "crop_no",
        "init_and_norm",
        "any_norm",
        "compute_full",
        "multi_seed_ge2",
        "uncertainty_any",
        "paired_test",
        "eval_ep_gt50_any",
        "eval_ep_ge50_any",
        "eval_ep_le20_min",
        "code_direct_url",
        "code_direct_or_project_url",
    ]
    venue_comparisons = {}
    for ind in indicators:
        overall_ci = wilson_ci(sum(x["flags"][ind] for x in records), len(records))
        comp = fisher_2groups([x["flags"][ind] for x in neurips_recs], [x["flags"][ind] for x in corl_recs])
        venue_comparisons[ind] = {
            "overall": overall_ci,
            "NeurIPS2025": comp["g1"],
            "CoRL2025": comp["g2"],
            "diff_neurips_minus_corl_pp": comp["diff_pp"],
            "fisher_p": comp["fisher_p"],
        }

    # 4) Policy family cross-tab & DP/Flow vs VLA/VLM
    families = ["DP/Flow", "VLA/VLM", "ACT/Transformer", "Other", "Visual-RL", "BC-RNN/MLP"]
    key_fam_inds = [
        "crop_exact",
        "init_and_norm",
        "any_norm",
        "compute_full",
        "multi_seed_ge2",
        "uncertainty_any",
        "eval_ep_gt50_any",
        "code_direct_url",
        "code_direct_or_project_url",
    ]
    by_family = {}
    for fam in families:
        sub = [x for x in records if x["policy_family"] == fam]
        by_family[fam] = {
            "n": len(sub),
            **{ind: wilson_ci(sum(x["flags"][ind] for x in sub), len(sub)) for ind in key_fam_inds},
        }
    dp_recs = [x for x in records if x["policy_family"] == "DP/Flow"]
    vla_recs = [x for x in records if x["policy_family"] == "VLA/VLM"]
    dp_vs_vla = {
        ind: fisher_2groups([x["flags"][ind] for x in dp_recs], [x["flags"][ind] for x in vla_recs])
        for ind in key_fam_inds
    }

    # 5) Benchmark suite counts & top 8 simulation benchmark reporting rates
    suite_counts = Counter(s for x in records for s in x["suites"])
    top_sim_suites = [s for s, _ in suite_counts.most_common() if s != "Real"][:8]
    by_top_sim_suite = {}
    for sname in top_sim_suites:
        sub = [x for x in records if sname in x["suites"]]
        by_top_sim_suite[sname] = {
            "n": len(sub),
            **{
                ind: wilson_ci(sum(x["flags"][ind] for x in sub), len(sub))
                for ind in ("crop_exact", "init_and_norm", "compute_full", "multi_seed_ge2", "uncertainty_any", "eval_ep_gt50_any")
            },
        }

    out = {
        "n_all_rows": len(all_rows),
        "n_included": len(records),
        "url_disclosure_overall": url_disclosure_overall,
        "url_disclosure_by_venue": url_disclosure_by_venue,
        "non_yes_url_papers_with_github_com_count": len(github_url_audit),
        "non_yes_url_papers_with_github_com": github_url_audit,
        "eval_episodes_summary": eval_summary,
        "venue_comparisons": venue_comparisons,
        "by_policy_family": by_family,
        "dp_flow_vs_vla_vlm": dp_vs_vla,
        "normalized_benchmark_counts": dict(suite_counts.most_common()),
        "by_top_sim_suite": by_top_sim_suite,
    }
    (CODING_DIR / "phase3b_deep_analysis.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Render clean Markdown summary
    md: list[str] = [
        "# Phase 3B Deep Audit (Hydrogen Coder 1, n=157 Included / N=207 Total)",
        "",
        "## 1. PDF URL & Code Disclosure Breakdown",
        "",
        "| Bucket | Overall (n=157) | NeurIPS 2025 (n=57) | CoRL 2025 (n=100) |",
        "|---|---:|---:|---:|",
    ]
    for b in ("direct_code_repo_in_pdf", "project_page_only_in_pdf", "promised_no_url", "no_url_in_pdf"):
        o = url_disclosure_overall.get(b, 0)
        nv = url_disclosure_by_venue["NeurIPS2025"].get(b, 0)
        cv = url_disclosure_by_venue["CoRL2025"].get(b, 0)
        md.append(f"| `{b}` | {o} ({100*o/157:.1f}%) | {nv} ({100*nv/57:.1f}%) | {cv} ({100*cv/100:.1f}%) |")
    md.extend(
        [
            "",
            f"- Non-`yes_url` papers whose PDF text/links still contain `github.com/` URLs (external baseline repos, data links, or candidate misses): **{len(github_url_audit)}**",
            "",
            "## 2. Per-Task Eval Episodes (`n_eval_episodes_per_task`) & `eval_ep_gt50`",
            "",
            "| Scope / Env Regime | n | Reported | `max_ep` Median [IQR] | `min_ep` Median [IQR] | `<=10` (max_ep) | `11-20` (max_ep) | `21-50` (max_ep) | `>50` (`eval_ep_gt50_any`) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    rows_ep = [
        ("Overall", eval_summary["overall"]),
        ("NeurIPS 2025", eval_summary["by_venue"]["NeurIPS2025"]),
        ("CoRL 2025", eval_summary["by_venue"]["CoRL2025"]),
        ("Sim-only", eval_summary["by_env_regime"]["Sim-only"]),
        ("Sim+Real", eval_summary["by_env_regime"]["Sim+Real"]),
        ("Real-only", eval_summary["by_env_regime"]["Real-only"]),
    ]
    for label, g in rows_ep:
        mxs = g["max_ep_stats"]
        mns = g["min_ep_stats"]
        bm = g["bins_max"]
        md.append(
            f"| {label} | {g['n']} | {g['reported_n']} | {mxs['median']} [{mxs['q25']}, {mxs['q75']}] | "
            f"{mns['median']} [{mns['q25']}, {mns['q75']}] | {bm['<=10']} | {bm['11-20']} | {bm['21-50']} | "
            f"{g['gt50_any']['k']}/{g['n']} ({g['gt50_any']['pct']:.1f}%) |"
        )

    md.extend(
        [
            "",
            "## 3. Venue Comparison (Wilson 95% CI & Two-Sided Fisher Exact Test)",
            "",
            "| Indicator | Overall (n=157) | NeurIPS 2025 (n=57) | CoRL 2025 (n=100) | Fisher p |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for ind in indicators:
        vc = venue_comparisons[ind]
        md.append(
            f"| `{ind}` | {fmt_ci(vc['overall'])} | {fmt_ci(vc['NeurIPS2025'])} | {fmt_ci(vc['CoRL2025'])} | {vc['fisher_p']:.4g} |"
        )

    md.extend(
        [
            "",
            "## 4. Policy Family Cross-Tabulation (`DP/Flow` vs `VLA/VLM` Fisher Test)",
            "",
            "| Indicator | DP/Flow (n=64) | VLA/VLM (n=50) | Fisher p |",
            "|---|---:|---:|---:|",
        ]
    )
    for ind in key_fam_inds:
        c = dp_vs_vla[ind]
        md.append(f"| `{ind}` | {fmt_ci(c['g1'])} | {fmt_ci(c['g2'])} | {c['fisher_p']:.4g} |")

    md.extend(
        [
            "",
            "## 5. Top Normalized Benchmarks",
            "",
            "| Suite | Papers | `crop_exact` | `init_and_norm` | `compute_full` | `multi_seed_ge2` | `uncertainty_any` | `eval_ep_gt50_any` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sname in top_sim_suites:
        st = by_top_sim_suite[sname]
        md.append(
            f"| {sname} | {st['n']} | {st['crop_exact']['pct']:.1f}% | {st['init_and_norm']['pct']:.1f}% | "
            f"{st['compute_full']['pct']:.1f}% | {st['multi_seed_ge2']['pct']:.1f}% | "
            f"{st['uncertainty_any']['pct']:.1f}% | {st['eval_ep_gt50_any']['pct']:.1f}% |"
        )

    (CODING_DIR / "phase3b_deep_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(
        f"DEEP_AUDIT_OK: n_inc={len(records)} "
        f"url_buckets={url_disclosure_overall} "
        f"github_in_non_yes={len(github_url_audit)} "
        f"eval_gt50={eval_summary['overall']['gt50_any']['k']}/{len(records)}"
    )


if __name__ == "__main__":
    main()

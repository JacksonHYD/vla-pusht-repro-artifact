#!/usr/bin/env python3
"""Compare any two blind Phase 3B coders, compute unweighted Cohen's kappa, and export adjudication CSV."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import pathlib
import sys

CODING_DIR = pathlib.Path(__file__).resolve().parent
if str(CODING_DIR) not in sys.path:
    sys.path.insert(0, str(CODING_DIR))

from analyze_3b_deep import is_multi_seed, parse_eval_episodes  # noqa: E402

BATCH_DIR = CODING_DIR / "batches"

DISAGREE_FIELDS = [
    "stage2_decision",
    "policy_family",
    "reports_crop_aug",
    "reports_backbone_init_norm",
    "reports_compute_budget",
    "n_train_seeds",
    "n_eval_episodes_per_task",
    "reports_uncertainty_or_tests",
    "code_released",
]

ADJ_COLS = [
    "paper_id",
    "venue_year",
    "title",
    "field",
    "coder1_val",
    "coder2_val",
    "coder1_quote",
    "coder2_quote",
    "coder1_note",
    "coder2_note",
    "adjudicated_val",
    "adjudication_reason",
]


def cohen_kappa(pairs: list[tuple[object, object]]) -> dict:
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agree": 0, "percent_agreement": None, "po": None, "pe": None, "kappa": None, "note": "empty"}
    a_vals = [x for x, _ in pairs]
    b_vals = [y for _, y in pairs]
    agree = sum(1 for x, y in pairs if x == y)
    po = agree / n
    ca = Counter(a_vals)
    cb = Counter(b_vals)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    if abs(1.0 - pe) < 1e-12:
        kappa = None
        note = "degenerate_pe_1.0"
    else:
        kappa = round((po - pe) / (1.0 - pe), 4)
        note = "ok"
    return {
        "n": n,
        "agree": agree,
        "percent_agreement": round(100.0 * po, 2),
        "po": round(po, 4),
        "pe": round(pe, 4),
        "kappa": kappa,
        "note": note,
    }


def load_coder_jsonl_dir(coder_dir: pathlib.Path, title_map: dict[str, str]) -> tuple[dict[str, dict], list[str]]:
    if not coder_dir.exists():
        raise FileNotFoundError(f"Missing coder directory: {coder_dir}")
    by_id: dict[str, dict] = {}
    files_loaded: list[str] = []
    for p in sorted(coder_dir.glob("*.jsonl")):
        files_loaded.append(p.stem)
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            pid = obj["paper_id"]
            obj["title"] = title_map.get(pid, "")
            by_id[pid] = obj
    return by_id, files_loaded


def eval_gt50(val: str) -> bool:
    ep = parse_eval_episodes(val)
    return bool(ep["reported"] and ep["max_ep"] > 50)


def eval_ge50(val: str) -> bool:
    ep = parse_eval_episodes(val)
    return bool(ep["reported"] and ep["max_ep"] >= 50)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute blind inter-coder kappa and export adjudication CSV.")
    ap.add_argument("--coder1", default="hydrogen", help="Coder 1 subdir under coding/")
    ap.add_argument("--coder2", default="sol", help="Coder 2 subdir under coding/")
    ns = ap.parse_args()

    idx = json.loads((BATCH_DIR / "index.json").read_text(encoding="utf-8"))
    ordered_ids: list[str] = []
    title_map: dict[str, str] = {}
    for b in idx["batches"]:
        bf = pathlib.Path(b["batch_file"])
        if not bf.is_absolute():
            bf = CODING_DIR.parent.parent / bf
        items = json.loads(bf.read_text(encoding="utf-8"))
        for it in items:
            ordered_ids.append(it["paper_id"])
            title_map[it["paper_id"]] = it["title"]

    c1_by_id, c1_files = load_coder_jsonl_dir(CODING_DIR / ns.coder1, title_map)
    c2_by_id, c2_files = load_coder_jsonl_dir(CODING_DIR / ns.coder2, title_map)

    overlap_ids = [pid for pid in ordered_ids if pid in c1_by_id and pid in c2_by_id]
    both_inc_ids = [
        pid
        for pid in overlap_ids
        if c1_by_id[pid]["stage2_decision"] == "INCLUDE"
        and c2_by_id[pid]["stage2_decision"] == "INCLUDE"
    ]

    metrics = {
        "stage2_include": cohen_kappa(
            [(c1_by_id[pid]["stage2_decision"] == "INCLUDE", c2_by_id[pid]["stage2_decision"] == "INCLUDE") for pid in overlap_ids]
        ),
        "reports_crop_aug_4class": cohen_kappa(
            [(c1_by_id[pid]["reports_crop_aug"], c2_by_id[pid]["reports_crop_aug"]) for pid in both_inc_ids]
        ),
        "reports_crop_aug_yes_exact": cohen_kappa(
            [(c1_by_id[pid]["reports_crop_aug"] == "yes_exact", c2_by_id[pid]["reports_crop_aug"] == "yes_exact") for pid in both_inc_ids]
        ),
        "reports_backbone_init_norm_5class": cohen_kappa(
            [(c1_by_id[pid]["reports_backbone_init_norm"], c2_by_id[pid]["reports_backbone_init_norm"]) for pid in both_inc_ids]
        ),
        "reports_backbone_init_and_norm_binary": cohen_kappa(
            [
                (
                    c1_by_id[pid]["reports_backbone_init_norm"] == "init_and_norm",
                    c2_by_id[pid]["reports_backbone_init_norm"] == "init_and_norm",
                )
                for pid in both_inc_ids
            ]
        ),
        "reports_backbone_any_norm_binary": cohen_kappa(
            [
                (
                    c1_by_id[pid]["reports_backbone_init_norm"] in ("init_and_norm", "norm_only"),
                    c2_by_id[pid]["reports_backbone_init_norm"] in ("init_and_norm", "norm_only"),
                )
                for pid in both_inc_ids
            ]
        ),
        "reports_compute_budget_4class": cohen_kappa(
            [(c1_by_id[pid]["reports_compute_budget"], c2_by_id[pid]["reports_compute_budget"]) for pid in both_inc_ids]
        ),
        "reports_compute_steps_and_batch_binary": cohen_kappa(
            [
                (
                    c1_by_id[pid]["reports_compute_budget"] == "steps_and_batch",
                    c2_by_id[pid]["reports_compute_budget"] == "steps_and_batch",
                )
                for pid in both_inc_ids
            ]
        ),
        "multi_seed_ge2": cohen_kappa(
            [(is_multi_seed(c1_by_id[pid]["n_train_seeds"]), is_multi_seed(c2_by_id[pid]["n_train_seeds"])) for pid in both_inc_ids]
        ),
        "eval_ep_gt50_any": cohen_kappa(
            [(eval_gt50(c1_by_id[pid]["n_eval_episodes_per_task"]), eval_gt50(c2_by_id[pid]["n_eval_episodes_per_task"])) for pid in both_inc_ids]
        ),
        "eval_ep_ge50_any": cohen_kappa(
            [(eval_ge50(c1_by_id[pid]["n_eval_episodes_per_task"]), eval_ge50(c2_by_id[pid]["n_eval_episodes_per_task"])) for pid in both_inc_ids]
        ),
        "reports_uncertainty_any": cohen_kappa(
            [
                (
                    c1_by_id[pid]["reports_uncertainty_or_tests"] != "none",
                    c2_by_id[pid]["reports_uncertainty_or_tests"] != "none",
                )
                for pid in both_inc_ids
            ]
        ),
        "code_released_3class": cohen_kappa(
            [(c1_by_id[pid]["code_released"], c2_by_id[pid]["code_released"]) for pid in both_inc_ids]
        ),
        "code_released_yes_url": cohen_kappa(
            [(c1_by_id[pid]["code_released"] == "yes_url", c2_by_id[pid]["code_released"] == "yes_url") for pid in both_inc_ids]
        ),
    }

    disagreements: list[dict] = []
    for pid in overlap_ids:
        a = c1_by_id[pid]
        b = c2_by_id[pid]
        for f in DISAGREE_FIELDS:
            if a[f] != b[f]:
                disagreements.append(
                    {
                        "paper_id": pid,
                        "venue_year": a["venue_year"],
                        "title": a.get("title", ""),
                        "field": f,
                        f"{ns.coder1}_val": a[f],
                        f"{ns.coder2}_val": b[f],
                        "coder1_val": a[f],
                        "coder2_val": b[f],
                        "coder1_quote": a["evidence_page_quote"],
                        "coder2_quote": b["evidence_page_quote"],
                        "coder1_note": a["reviewer_note"],
                        "coder2_note": b["reviewer_note"],
                    }
                )

    report = {
        "coder1": ns.coder1,
        "coder2": ns.coder2,
        "coder1_files": c1_files,
        "coder2_files": c2_files,
        "n_overlap": len(overlap_ids),
        "n_both_include": len(both_inc_ids),
        "metrics": metrics,
        "disagreement_count": len(disagreements),
        "disagreement_by_field": dict(Counter(d["field"] for d in disagreements).most_common()),
        "disagreements": [
            {
                "paper_id": d["paper_id"],
                "venue_year": d["venue_year"],
                "title": d["title"],
                "field": d["field"],
                f"{ns.coder1}_val": d["coder1_val"],
                f"{ns.coder2}_val": d["coder2_val"],
            }
            for d in disagreements
        ],
    }

    kappa_path = CODING_DIR / f"kappa_{ns.coder1}_vs_{ns.coder2}.json"
    adj_path = CODING_DIR / f"adjudication_{ns.coder1}_vs_{ns.coder2}.csv"

    kappa_path.write_bytes((json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    with adj_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        w.writerow(ADJ_COLS)
        for d in disagreements:
            w.writerow(
                [
                    d["paper_id"],
                    d["venue_year"],
                    d["title"],
                    d["field"],
                    d["coder1_val"],
                    d["coder2_val"],
                    d["coder1_quote"],
                    d["coder2_quote"],
                    d["coder1_note"],
                    d["coder2_note"],
                    "",
                    "",
                ]
            )

    print(
        f"COMPARE_OK {ns.coder1}_vs_{ns.coder2}: overlap={len(overlap_ids)} both_inc={len(both_inc_ids)} "
        f"disagreements={len(disagreements)} eval_gt50_kappa={metrics['eval_ep_gt50_any']['kappa']}"
    )


if __name__ == "__main__":
    main()

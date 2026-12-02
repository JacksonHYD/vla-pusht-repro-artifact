#!/usr/bin/env python3
"""Export Stage-1.5 abstract triage batches and apply verified per-paper decisions."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BATCH_DIR = DATA_DIR / "triage_batches"
STAGE1_CSV = DATA_DIR / "candidates_stage1.csv"
DECISIONS_JSON = DATA_DIR / "stage1_5_decisions.json"


def export_batches() -> None:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    with STAGE1_CSV.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    neurips = [r for r in rows if r["venue"] == "NeurIPS2025"]
    corl = [r for r in rows if r["venue"] == "CoRL2025"]

    def write_txt(path: pathlib.Path, items: list[dict]) -> None:
        lines = []
        for idx, r in enumerate(items, 1):
            abst = " ".join((r.get("abstract") or "").split())
            if len(abst) > 750:
                abst = abst[:750] + " ...[TRUNC]"
            lines.append(
                f"[{idx}] {r['paper_id']} | bench={r['benchmarks_mentioned'] or '-'} | "
                f"s1={r['stage1_reason']}\n"
                f"TITLE: {r['title']}\n"
                f"ABST:  {abst}\n"
            )
        path.write_text("\n".join(lines), encoding="utf-8")
        print(f"Wrote {path.name}: {len(items)} items, {len(lines)*4} lines-approx, {path.stat().st_size} bytes")

    write_txt(BATCH_DIR / "neurips_111.txt", neurips)
    mid = len(corl) // 2
    write_txt(BATCH_DIR / "corl_part1.txt", corl[:mid])
    write_txt(BATCH_DIR / "corl_part2.txt", corl[mid:])


def apply_decisions() -> None:
    if not DECISIONS_JSON.exists():
        raise FileNotFoundError(f"Missing {DECISIONS_JSON}")
    decisions = json.loads(DECISIONS_JSON.read_text(encoding="utf-8"))

    with STAGE1_CSV.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    seen_ids = set()
    all_out = []
    eligible = []
    allowed_codes = {
        "INCLUDE_STAGE2",
        "E0_NON_ROBOTICS",
        "E1_LOCOMOTION_NAV",
        "E2_PERCEPTION_NO_POLICY",
        "E3_STATE_ONLY",
        "E4_SURVEY_THEORY_HARDWARE",
    }

    counts_by_venue: dict[str, dict[str, int]] = {"NeurIPS2025": {}, "CoRL2025": {}}
    modality_counts: dict[str, int] = {}

    for r in rows:
        pid = r["paper_id"]
        assert pid not in seen_ids, f"Duplicate paper_id: {pid}"
        seen_ids.add(pid)
        assert pid in decisions, f"Missing decision for {pid}"
        dec = decisions[pid]
        code = dec["code"]
        assert code in allowed_codes, f"Bad code {code} for {pid}"

        decision_flag = "INCLUDE_STAGE2" if code == "INCLUDE_STAGE2" else "EXCLUDE_STAGE1_5"
        modality = dec.get("modality", "unknown")
        is_bench = bool(dec.get("is_benchmark_paper", False))
        rationale = dec.get("rationale", "")

        out_row = dict(r)
        out_row.update(
            {
                "stage1_5_decision": decision_flag,
                "exclusion_code": code,
                "modality_hint": modality,
                "is_benchmark_paper": "true" if is_bench else "false",
                "rationale": rationale,
            }
        )
        all_out.append(out_row)

        vmap = counts_by_venue[r["venue"]]
        vmap[code] = vmap.get(code, 0) + 1

        if decision_flag == "INCLUDE_STAGE2":
            eligible.append(out_row)
            modality_counts[modality] = modality_counts.get(modality, 0) + 1

    assert len(all_out) == len(rows) == 337, f"Expected 337, got {len(all_out)}"

    fields = list(rows[0].keys()) + [
        "stage1_5_decision",
        "exclusion_code",
        "modality_hint",
        "is_benchmark_paper",
        "rationale",
    ]
    for path, data_rows in [
        (DATA_DIR / "stage1_5_triage_all337.csv", all_out),
        (DATA_DIR / "stage2_eligible_pool.csv", eligible),
    ]:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data_rows)
        print(f"Wrote {path}: {len(data_rows)} rows")

    summary = {
        "total_stage1_candidates": len(all_out),
        "total_include_stage2": len(eligible),
        "neurips_2025": {
            "stage1_candidates": sum(counts_by_venue["NeurIPS2025"].values()),
            "include_stage2": counts_by_venue["NeurIPS2025"].get("INCLUDE_STAGE2", 0),
            "by_code": dict(sorted(counts_by_venue["NeurIPS2025"].items())),
        },
        "corl_2025": {
            "stage1_candidates": sum(counts_by_venue["CoRL2025"].values()),
            "include_stage2": counts_by_venue["CoRL2025"].get("INCLUDE_STAGE2", 0),
            "by_code": dict(sorted(counts_by_venue["CoRL2025"].items())),
        },
        "eligible_modality_hints": dict(sorted(modality_counts.items())),
        "eligible_benchmark_papers": sum(1 for r in eligible if r["is_benchmark_paper"] == "true"),
    }
    (DATA_DIR / "stage1_5_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    if args.export:
        export_batches()
    if args.apply:
        apply_decisions()


if __name__ == "__main__":
    main()

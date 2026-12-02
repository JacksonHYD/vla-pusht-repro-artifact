#!/usr/bin/env python3
"""Validate Phase 3B JSONL batch outputs against PROTOCOL.md rubric and batch manifests."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CODING_DIR = ROOT / "coding"
BATCH_DIR = CODING_DIR / "batches"

REQUIRED_KEYS = [
    "paper_id",
    "venue_year",
    "stage2_decision",
    "benchmarks",
    "policy_family",
    "reports_crop_aug",
    "reports_backbone_init_norm",
    "reports_compute_budget",
    "n_train_seeds",
    "n_eval_episodes_per_task",
    "reports_uncertainty_or_tests",
    "code_released",
    "evidence_page_quote",
    "reviewer_note",
]
REQUIRED_KEY_SET = set(REQUIRED_KEYS)

CODING_FIELDS = [
    "benchmarks",
    "policy_family",
    "reports_crop_aug",
    "reports_backbone_init_norm",
    "reports_compute_budget",
    "n_train_seeds",
    "n_eval_episodes_per_task",
    "reports_uncertainty_or_tests",
    "code_released",
]

ALLOWED_DECISIONS = {
    "INCLUDE",
    "E1_LOCOMOTION_NAV",
    "E2_PERCEPTION_NO_POLICY",
    "E3_STATE_ONLY",
    "E4_SURVEY_THEORY_HARDWARE",
}

ENUMS = {
    "policy_family": {
        "DP/Flow",
        "ACT/Transformer",
        "VQ-BeT/BeT",
        "VLA/VLM",
        "BC-RNN/MLP",
        "Visual-RL",
        "Other",
    },
    "reports_crop_aug": {"yes_exact", "yes_vague", "no", "repo_only"},
    "reports_backbone_init_norm": {
        "init_and_norm",
        "init_only",
        "norm_only",
        "neither",
        "repo_only",
    },
    "reports_compute_budget": {"steps_and_batch", "partial", "neither", "repo_only"},
    "reports_uncertainty_or_tests": {"paired_test", "ci_or_se", "sd_only", "none"},
    "code_released": {"yes_url", "promised", "no"},
}

SEED_RE = re.compile(r"^(?:not_reported|[1-9]\d*(?:-[1-9]\d*)?)$")
PAGE_TAG_RE = re.compile(r"\[p\.(\d+)\]")


def validate_one(batch_id: str, coder: str = "astra", batch_dir: pathlib.Path = BATCH_DIR) -> tuple[bool, str]:
    batch_path = batch_dir / f"{batch_id}.json"
    jsonl_path = CODING_DIR / coder / f"{batch_id}.jsonl"
    errors: list[str] = []

    if not batch_path.exists():
        return False, f"{batch_id}: missing batch manifest {batch_path}"
    if not jsonl_path.exists():
        return False, f"{batch_id}: missing output file {jsonl_path}"

    manifest_items = json.loads(batch_path.read_text(encoding="utf-8"))
    by_id = {it["paper_id"]: it for it in manifest_items}
    expected_ids = [it["paper_id"] for it in manifest_items]

    rows: list[dict] = []
    seen_ids: list[str] = []
    dup_ids: set[str] = set()

    for lineno, raw_line in enumerate(jsonl_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception as exc:
            errors.append(f"line {lineno}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            errors.append(f"line {lineno}: expected JSON object")
            continue

        keys = set(obj.keys())
        if keys != REQUIRED_KEY_SET:
            missing = sorted(REQUIRED_KEY_SET - keys)
            extra = sorted(keys - REQUIRED_KEY_SET)
            errors.append(f"line {lineno} ({obj.get('paper_id')}): key mismatch missing={missing} extra={extra}")
            continue

        pid = obj["paper_id"]
        if pid in seen_ids:
            dup_ids.add(pid)
        seen_ids.append(pid)
        rows.append(obj)

        meta = by_id.get(pid)
        if meta is None:
            errors.append(f"line {lineno}: unknown paper_id {pid}")
            continue

        if obj["venue_year"] != meta["venue"]:
            errors.append(f"{pid}: venue_year={obj['venue_year']!r} != {meta['venue']!r}")

        dec = obj["stage2_decision"]
        if dec not in ALLOWED_DECISIONS:
            errors.append(f"{pid}: invalid stage2_decision={dec!r}")
            continue

        if dec == "INCLUDE":
            bm = obj["benchmarks"]
            if not isinstance(bm, str) or not bm.strip() or bm.strip() == "NA":
                errors.append(f"{pid}: invalid benchmarks={bm!r}")

            for field, allowed in ENUMS.items():
                val = obj[field]
                if val not in allowed:
                    errors.append(f"{pid}: invalid {field}={val!r} (allowed={sorted(allowed)})")

            seeds = obj["n_train_seeds"]
            if not isinstance(seeds, str) or not SEED_RE.match(seeds):
                errors.append(f"{pid}: invalid n_train_seeds={seeds!r}")

            neval = obj["n_eval_episodes_per_task"]
            if not isinstance(neval, str) or not neval.strip() or neval.strip() == "NA":
                errors.append(f"{pid}: invalid n_eval_episodes_per_task={neval!r}")
        else:
            for field in CODING_FIELDS:
                if obj[field] != "NA":
                    errors.append(f"{pid} ({dec}): {field} must be 'NA', got {obj[field]!r}")

        quote = obj["evidence_page_quote"]
        if not isinstance(quote, str) or not quote.strip():
            errors.append(f"{pid}: empty evidence_page_quote")
        else:
            pnums = [int(m.group(1)) for m in PAGE_TAG_RE.finditer(quote)]
            if not pnums:
                errors.append(f"{pid}: evidence_page_quote missing [p.X] page tag")
            else:
                bad_p = [p for p in pnums if p < 1 or p > meta["page_count"]]
                if bad_p:
                    errors.append(f"{pid}: page tag(s) out of range 1..{meta['page_count']}: {bad_p}")

        note = obj["reviewer_note"]
        if not isinstance(note, str) or not note.strip():
            errors.append(f"{pid}: empty reviewer_note")

    if dup_ids:
        errors.append(f"duplicate paper_ids: {sorted(dup_ids)}")
    missing_ids = [pid for pid in expected_ids if pid not in set(seen_ids)]
    if missing_ids:
        errors.append(f"missing {len(missing_ids)} paper_ids: {missing_ids}")

    if errors:
        detail = "\n  ".join(errors[:25])
        if len(errors) > 25:
            detail += f"\n  ... ({len(errors) - 25} more errors)"
        return False, f"INVALID {batch_id} ({len(errors)} errors):\n  {detail}"

    counts = Counter(r["stage2_decision"] for r in rows)
    inc = counts.get("INCLUDE", 0)
    exc = len(rows) - inc
    excl_detail = {k: v for k, v in sorted(counts.items()) if k != "INCLUDE"}
    return True, f"VALID {batch_id}: total={len(rows)} INCLUDE={inc} EXCLUDED={exc} {excl_detail}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate Phase 3B coding JSONL batches.")
    ap.add_argument("--coder", default="astra", help="Coder subdir under coding/ (default: astra)")
    ap.add_argument("--batch-dir", default=str(BATCH_DIR), help="Batch manifest directory (default: coding/batches)")
    ap.add_argument("--all", action="store_true", help="Validate all batches from <batch-dir>/index.json")
    ap.add_argument("batches", nargs="*", help="Specific batch IDs (e.g. batch_01 batch_02)")
    ns = ap.parse_args()

    if not ns.all and not ns.batches:
        ap.print_help(sys.stderr)
        sys.exit(2)

    batch_dir = pathlib.Path(ns.batch_dir)
    if ns.all:
        idx = json.loads((batch_dir / "index.json").read_text(encoding="utf-8"))
        batch_ids = [b["batch_id"] for b in idx["batches"]]
    else:
        batch_ids = ns.batches

    all_ok = True
    for bid in batch_ids:
        ok, msg = validate_one(bid, coder=ns.coder, batch_dir=batch_dir)
        print(msg)
        if not ok:
            all_ok = False
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

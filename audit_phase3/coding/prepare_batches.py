#!/usr/bin/env python3
"""Split the 198 extracted Phase-3B papers into 10 deterministic batches for Astra Coder 2."""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST_JSON = ROOT / "data" / "pdf_download_manifest.json"
CODING_DIR = ROOT / "coding"
BATCH_DIR = CODING_DIR / "batches"
ASTRA_DIR = CODING_DIR / "astra"

BATCH_DIR.mkdir(parents=True, exist_ok=True)
ASTRA_DIR.mkdir(parents=True, exist_ok=True)


def make_item(rec: dict) -> dict:
    pid = rec["paper_id"]
    pkt = ROOT / "evidence_packets" / f"{pid}.txt"
    txt_json = ROOT / "pdf_text" / f"{pid}.json"
    assert pkt.exists(), f"Missing packet: {pkt}"
    assert txt_json.exists(), f"Missing pdf_text json: {txt_json}"
    return {
        "paper_id": pid,
        "venue": rec["venue"],
        "title": rec["title"],
        "page_count": int(rec["page_count"]),
        "packet_path": str(pkt),
        "text_json_path": str(txt_json),
    }


def main() -> None:
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    ok_records = [r for r in manifest.get("records", []) if r.get("status") == "ok"]
    neurips = [make_item(r) for r in ok_records if r["venue"] == "NeurIPS2025"]
    corl = [make_item(r) for r in ok_records if r["venue"] == "CoRL2025"]

    assert len(neurips) == 73, f"Expected 73 NeurIPS, got {len(neurips)}"
    assert len(corl) == 125, f"Expected 125 CoRL, got {len(corl)}"

    specs = [
        ("batch_01", neurips[0:19]),
        ("batch_02", neurips[19:37]),
        ("batch_03", neurips[37:55]),
        ("batch_04", neurips[55:73]),
        ("batch_05", corl[0:21]),
        ("batch_06", corl[21:42]),
        ("batch_07", corl[42:63]),
        ("batch_08", corl[63:84]),
        ("batch_09", corl[84:105]),
        ("batch_10", corl[105:125]),
    ]

    seen: set[str] = set()
    index_entries: list[dict] = []
    for batch_id, items in specs:
        for it in items:
            pid = it["paper_id"]
            assert pid not in seen, f"Duplicate paper_id {pid}"
            seen.add(pid)
        out_path = BATCH_DIR / f"{batch_id}.json"
        out_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        index_entries.append(
            {
                "batch_id": batch_id,
                "count": len(items),
                "venues": sorted({it["venue"] for it in items}),
                "batch_file": str(out_path),
                "output_jsonl": str(ASTRA_DIR / f"{batch_id}.jsonl"),
                "paper_ids": [it["paper_id"] for it in items],
            }
        )
        print(f"{batch_id}: {len(items)} papers ({index_entries[-1]['venues']})")

    assert len(seen) == 198, f"Total {len(seen)} != 198"
    index_path = BATCH_DIR / "index.json"
    index_path.write_text(
        json.dumps({"total_papers": len(seen), "batches": index_entries}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"PREPARE_OK: total={len(seen)} batches={len(specs)} index={index_path}")


if __name__ == "__main__":
    main()

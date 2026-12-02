#!/usr/bin/env python3
"""Prepare the remaining 119 non-sampled PDFs into 7 venue-pure batches for Coder 2 (Sol)."""

from __future__ import annotations

import json
import pathlib

CODING_DIR = pathlib.Path(r"F:\VLA\audit_phase3\coding")
BATCH_DIR = CODING_DIR / "batches"
SAMPLE_DIR = CODING_DIR / "sol_sample_batches"
REM_BATCH_DIR = CODING_DIR / "sol_remaining_batches"
SOL_OUT_DIR = CODING_DIR / "sol"


def chunk_list(items: list[dict], sizes: list[int]) -> list[list[dict]]:
    assert sum(sizes) == len(items), f"{sum(sizes)} != {len(items)}"
    out: list[list[dict]] = []
    pos = 0
    for sz in sizes:
        out.append(items[pos : pos + sz])
        pos += sz
    return out


def main() -> None:
    full_idx = json.loads((BATCH_DIR / "index.json").read_text(encoding="utf-8"))
    sample_idx = json.loads((SAMPLE_DIR / "index.json").read_text(encoding="utf-8"))
    sampled_ids = {pid for b in sample_idx["batches"] for pid in b["paper_ids"]}
    assert len(sampled_ids) == 79

    all_ids: list[str] = []
    neurips_rem: list[dict] = []
    corl_rem: list[dict] = []

    for b in full_idx["batches"]:
        items = json.loads(pathlib.Path(b["batch_file"]).read_text(encoding="utf-8"))
        for it in items:
            pid = it["paper_id"]
            all_ids.append(pid)
            if pid in sampled_ids:
                continue
            if it["venue"] == "NeurIPS2025":
                neurips_rem.append(it)
            elif it["venue"] == "CoRL2025":
                corl_rem.append(it)
            else:
                raise ValueError(f"Unexpected venue: {it['venue']!r}")

    assert len(all_ids) == 198
    assert len(neurips_rem) == 44, f"Expected 44 NeurIPS, got {len(neurips_rem)}"
    assert len(corl_rem) == 75, f"Expected 75 CoRL, got {len(corl_rem)}"

    n_chunks = chunk_list(neurips_rem, [15, 15, 14])
    c_chunks = chunk_list(corl_rem, [19, 19, 19, 18])

    all_chunks = [
        ("sol_batch_06", "NeurIPS2025", n_chunks[0]),
        ("sol_batch_07", "NeurIPS2025", n_chunks[1]),
        ("sol_batch_08", "NeurIPS2025", n_chunks[2]),
        ("sol_batch_09", "CoRL2025", c_chunks[0]),
        ("sol_batch_10", "CoRL2025", c_chunks[1]),
        ("sol_batch_11", "CoRL2025", c_chunks[2]),
        ("sol_batch_12", "CoRL2025", c_chunks[3]),
    ]

    REM_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    SOL_OUT_DIR.mkdir(parents=True, exist_ok=True)

    rem_ids: list[str] = []
    batches_meta: list[dict] = []
    for bid, venue, items in all_chunks:
        bpath = REM_BATCH_DIR / f"{bid}.json"
        bpath.write_bytes((json.dumps(items, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        pids = [x["paper_id"] for x in items]
        rem_ids.extend(pids)
        batches_meta.append(
            {
                "batch_id": bid,
                "count": len(items),
                "venues": [venue],
                "batch_file": str(bpath),
                "output_jsonl": str(SOL_OUT_DIR / f"{bid}.jsonl"),
                "paper_ids": pids,
            }
        )

    assert len(rem_ids) == 119
    assert len(set(rem_ids)) == 119
    assert not (set(rem_ids) & sampled_ids)
    assert set(rem_ids) | sampled_ids == set(all_ids)

    out_index = {
        "design": "Remaining 119 PDFs (outside sol_sample_batches) for full 198-paper Coder 2 (Sol) completion",
        "total_papers": len(rem_ids),
        "venue_counts": {"NeurIPS2025": len(neurips_rem), "CoRL2025": len(corl_rem)},
        "batches": batches_meta,
    }
    (REM_BATCH_DIR / "index.json").write_bytes(
        (json.dumps(out_index, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )

    print(
        f"SOL_REMAINING_OK: total={len(rem_ids)} NeurIPS={len(neurips_rem)} CoRL={len(corl_rem)} "
        f"batches={len(batches_meta)} disjoint_union=198"
    )


if __name__ == "__main__":
    main()

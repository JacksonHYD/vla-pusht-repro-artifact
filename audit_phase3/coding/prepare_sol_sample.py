#!/usr/bin/env python3
"""Prepare a strictly blind 40% venue-stratified random sample (seed=20250301) for Coder 2 (Sol)."""

from __future__ import annotations

import json
import pathlib
import random

CODING_DIR = pathlib.Path(r"F:\VLA\audit_phase3\coding")
BATCH_DIR = CODING_DIR / "batches"
SOL_BATCH_DIR = CODING_DIR / "sol_sample_batches"
SOL_OUT_DIR = CODING_DIR / "sol"

SEED = 20250301
NEURIPS_SAMPLE_N = 29  # 29 / 73 = 39.7%
CORL_SAMPLE_N = 50     # 50 / 125 = 40.0%


def chunk_list(items: list[dict], sizes: list[int]) -> list[list[dict]]:
    assert sum(sizes) == len(items)
    out: list[list[dict]] = []
    pos = 0
    for sz in sizes:
        out.append(items[pos : pos + sz])
        pos += sz
    return out


def main() -> None:
    idx = json.loads((BATCH_DIR / "index.json").read_text(encoding="utf-8"))
    neurips_all: list[dict] = []
    corl_all: list[dict] = []

    for b in idx["batches"]:
        items = json.loads(pathlib.Path(b["batch_file"]).read_text(encoding="utf-8"))
        for it in items:
            if it["venue"] == "NeurIPS2025":
                neurips_all.append(it)
            elif it["venue"] == "CoRL2025":
                corl_all.append(it)
            else:
                raise ValueError(f"Unexpected venue: {it['venue']!r}")

    rng = random.Random(SEED)
    n_idx = set(rng.sample(range(len(neurips_all)), NEURIPS_SAMPLE_N))
    c_idx = set(rng.sample(range(len(corl_all)), CORL_SAMPLE_N))

    # Keep canonical manifest ordering within each sampled venue stratum
    n_sample = [it for i, it in enumerate(neurips_all) if i in n_idx]
    c_sample = [it for i, it in enumerate(corl_all) if i in c_idx]

    n_chunks = chunk_list(n_sample, [15, 14])
    c_chunks = chunk_list(c_sample, [17, 17, 16])

    SOL_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    SOL_OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks = [
        ("sol_batch_01", "NeurIPS2025", n_chunks[0]),
        ("sol_batch_02", "NeurIPS2025", n_chunks[1]),
        ("sol_batch_03", "CoRL2025", c_chunks[0]),
        ("sol_batch_04", "CoRL2025", c_chunks[1]),
        ("sol_batch_05", "CoRL2025", c_chunks[2]),
    ]

    batches_meta: list[dict] = []
    for bid, venue, items in all_chunks:
        bpath = SOL_BATCH_DIR / f"{bid}.json"
        bpath.write_bytes((json.dumps(items, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        batches_meta.append(
            {
                "batch_id": bid,
                "count": len(items),
                "venues": [venue],
                "batch_file": str(bpath),
                "output_jsonl": str(SOL_OUT_DIR / f"{bid}.jsonl"),
                "paper_ids": [x["paper_id"] for x in items],
            }
        )

    out_index = {
        "seed": SEED,
        "sampling_design": "40% venue-stratified random sample across downloaded PDFs (N=198)",
        "total_papers": len(n_sample) + len(c_sample),
        "venue_counts": {"NeurIPS2025": len(n_sample), "CoRL2025": len(c_sample)},
        "batches": batches_meta,
    }
    (SOL_BATCH_DIR / "index.json").write_bytes(
        (json.dumps(out_index, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )

    print(
        f"SOL_SAMPLE_OK: total={out_index['total_papers']} "
        f"NeurIPS={len(n_sample)}/{len(neurips_all)} "
        f"CoRL={len(c_sample)}/{len(corl_all)} "
        f"batches={len(all_chunks)}"
    )


if __name__ == "__main__":
    main()

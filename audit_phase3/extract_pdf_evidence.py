#!/usr/bin/env python3
"""Extract 1-indexed page text and <=12 KB evidence packets for downloaded Phase 3B PDFs."""

from __future__ import annotations

import csv
import json
import pathlib
import re

import fitz  # PyMuPDF

ROOT = pathlib.Path(__file__).resolve().parent
POOL_CSV = ROOT / "data" / "stage2_eligible_pool.csv"
MANIFEST_JSON = ROOT / "data" / "pdf_download_manifest.json"
SUMMARY_JSON = ROOT / "data" / "evidence_index_summary.json"

TEXT_DIR = ROOT / "pdf_text"
PKT_DIR = ROOT / "evidence_packets"
TEXT_DIR.mkdir(parents=True, exist_ok=True)
PKT_DIR.mkdir(parents=True, exist_ok=True)

MAX_PACKET_BYTES = 12_000
CAT_BUDGET_BYTES = 1_650

URL_RE = re.compile(
    r"https?://(?:github\.com|huggingface\.co|[a-zA-Z0-9\-]+\.github\.io|sites\.google\.com)[^\s<>\"'\)\]]+",
    re.IGNORECASE,
)

CATEGORIES: list[tuple[str, re.Pattern[str]]] = [
    (
        "BENCHMARKS_EVAL",
        re.compile(
            r"\b(?:success\s+rates?|rollouts?|episodes?|trials?|LIBERO|Push-?T|robomimic|RLBench|"
            r"CALVIN|Meta-?World|ManiSkill\d*|SIMPLER|SimplerEnv|RoboCasa|ALOHA|MimicGen|Adroit|"
            r"real-?world\s+(?:tasks?|robots?|experiments?|evaluations?)|real\s+robot)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "CROP_PREPROC",
        re.compile(
            r"(?:\b(?:random[- ]?crop|center[- ]?crop|resized[- _]?crop|crop_shape|crop_ratio|"
            r"RandomCrop|CenterCrop|resiz(?:e|ed|ing)|resolution|augment(?:ation|ed)?|"
            r"color\s+jitter|normaliz(?:e|ation)|ImageNet|q99|quantile)\b|"
            r"\b\d{2,3}\s*[x×]\s*\d{2,3}\b|\[-1,\s*1\]|\[0,\s*1\])",
            re.IGNORECASE,
        ),
    ),
    (
        "BACKBONE_NORM_INIT",
        re.compile(
            r"\b(?:ResNet-?\d*|ViT(?:-\w+)?|Vision\s+Transformer|SigLIP|DINO(?:v2)?|CLIP|"
            r"PaliGemma|Qwen\d*|SmolVLM|LLaMA\d*|pre-?trained|from\s+scratch|frozen|freeze|"
            r"GroupNorm|BatchNorm(?:2d)?|LayerNorm|FrozenBatchNorm(?:2d)?|SpatialSoftmax|LoRA)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "BUDGET_SEEDS_STATS",
        re.compile(
            r"(?:\b(?:batch[- ]?size|training\s+steps?|grad(?:ient)?\s+steps?|epochs?|iterations?|"
            r"learning\s+rate|seeds?|standard\s+deviation|std\b|confidence\s+intervals?|"
            r"error\s+bars?|p-?values?|McNemar|t-test|Wilcoxon|bootstrap)\b|±)",
            re.IGNORECASE,
        ),
    ),
    (
        "CODE_APPENDIX",
        re.compile(
            r"(?:github\.com|huggingface\.co|\.github\.io|\b(?:code\s+(?:is|will\s+be)\s+"
            r"(?:available|released|open[- ]sourced?|public)|project\s+(?:page|website)|"
            r"implementation\s+details|hyperparameters?|appendix)\b)",
            re.IGNORECASE,
        ),
    ),
]


def norm_page_text(raw: str) -> str:
    # De-hyphenate line breaks cleanly and collapse runs of whitespace
    s = re.sub(r"-\r?\n\s*", "", raw or "")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def truncate_utf8(text: str, max_bytes: int, suffix: str = "") -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    suf_bytes = suffix.encode("utf-8")
    limit = max(0, max_bytes - len(suf_bytes))
    sliced = raw[:limit]
    while len(sliced) > 0:
        try:
            return sliced.decode("utf-8") + suffix
        except UnicodeDecodeError:
            sliced = sliced[:-1]
    return suffix[:max_bytes]


def extract_urls(pages_norm: list[tuple[int, str]]) -> list[str]:
    found: list[str] = []
    seen_urls: set[str] = set()
    for pno, txt in pages_norm:
        for m in URL_RE.finditer(txt):
            u = m.group(0).rstrip(".,;:)]}")
            if u not in seen_urls and len(u) <= 120:
                seen_urls.add(u)
                found.append(f"[p.{pno}] {u}")
            if len(found) >= 8:
                return found
    return found


def pick_category_snippets(
    pages_norm: list[tuple[int, str]],
    pattern: re.Pattern[str],
    budget_bytes: int,
) -> list[str]:
    # Collect distinct-position hits per page
    page_hits: dict[int, list[tuple[int, int, str]]] = {}
    for pno, txt in pages_norm:
        last_center = -999
        hits: list[tuple[int, int, str]] = []
        for m in pattern.finditer(txt):
            center = (m.start() + m.end()) // 2
            if center - last_center < 180:
                continue
            last_center = center
            lo = max(0, m.start() - 105)
            hi = min(len(txt), m.end() + 145)
            frag = txt[lo:hi].strip()
            if lo > 0:
                frag = "..." + frag
            if hi < len(txt):
                frag = frag + "..."
            hits.append((pno, center, f"[p.{pno}] {frag}"))
        if hits:
            page_hits[pno] = hits

    if not page_hits:
        return []

    # Spread page order to capture intro/method, experiments, AND appendix pages cleanly
    matched_pages = sorted(page_hits.keys())
    selected: list[str] = []
    used_bytes = 0

    # Round 1: sample up to 8 spread-out pages (first, last, evenly spaced in between)
    if len(matched_pages) <= 8:
        order_r1 = matched_pages
    else:
        idxs = sorted({round(i * (len(matched_pages) - 1) / 7) for i in range(8)})
        order_r1 = [matched_pages[i] for i in idxs]

    chosen_keys: set[tuple[int, int]] = set()
    for pno in order_r1:
        pno_, center, sn = page_hits[pno][0]
        sn_b = len((sn + "\n").encode("utf-8"))
        if used_bytes + sn_b <= budget_bytes:
            selected.append(sn)
            chosen_keys.add((pno_, center))
            used_bytes += sn_b

    # Round 2: fill leftover budget from remaining hits across all matched pages
    for pno in matched_pages:
        for pno_, center, sn in page_hits[pno]:
            if (pno_, center) in chosen_keys:
                continue
            sn_b = len((sn + "\n").encode("utf-8"))
            if used_bytes + sn_b > budget_bytes:
                return selected
            selected.append(sn)
            chosen_keys.add((pno_, center))

    return selected


def main() -> None:
    with POOL_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        pool_rows = {r["paper_id"]: r for r in csv.DictReader(f)}

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    records = manifest.get("records", [])

    extracted_ok = 0
    extraction_errors: list[dict] = []
    low_text_papers: list[dict] = []
    unresolved_papers: list[dict] = []

    total_pages = 0
    total_chars_all = 0
    packet_bytes_list: list[int] = []
    category_coverage: dict[str, int] = {name: 0 for name, _ in CATEGORIES}
    venue_stats = {
        "CoRL2025": {"eligible": 0, "downloaded": 0, "extracted_ok": 0},
        "NeurIPS2025": {"eligible": 0, "downloaded": 0, "extracted_ok": 0},
    }

    for rec in records:
        pid = rec["paper_id"]
        venue = rec["venue"]
        venue_stats[venue]["eligible"] += 1

        if rec["status"] != "ok":
            unresolved_papers.append(
                {
                    "paper_id": pid,
                    "venue": venue,
                    "title": rec["title"],
                    "best_sim": rec.get("best_sim", 0.0),
                    "best_candidate_title": rec.get("best_candidate_title", ""),
                    "error": rec.get("error", ""),
                }
            )
            continue

        venue_stats[venue]["downloaded"] += 1
        pdf_path = pathlib.Path(rec["local_pdf_path"])
        try:
            with fitz.open(str(pdf_path)) as doc:
                pages_json = []
                pages_norm: list[tuple[int, str]] = []
                empty_page_nums: list[int] = []
                for idx in range(doc.page_count):
                    pno = idx + 1
                    raw_txt = doc[idx].get_text("text") or ""
                    pages_json.append({"page": pno, "chars": len(raw_txt), "text": raw_txt})
                    norm_txt = norm_page_text(raw_txt)
                    if len(norm_txt) < 20:
                        empty_page_nums.append(pno)
                    pages_norm.append((pno, norm_txt))
        except Exception as exc:
            extraction_errors.append({"paper_id": pid, "venue": venue, "error": str(exc)})
            continue

        page_count = len(pages_json)
        doc_chars = sum(p["chars"] for p in pages_json)
        total_pages += page_count
        total_chars_all += doc_chars

        text_payload = {
            "paper_id": pid,
            "venue": venue,
            "title": rec["title"],
            "pdf_path": str(pdf_path),
            "resolved_pdf_url": rec.get("resolved_pdf_url", ""),
            "source": rec.get("source", ""),
            "page_count": page_count,
            "total_chars": doc_chars,
            "empty_text_pages": len(empty_page_nums),
            "empty_page_numbers": empty_page_nums,
            "pages": pages_json,
        }
        (TEXT_DIR / f"{pid}.json").write_text(
            json.dumps(text_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        if doc_chars < 1500:
            low_text_papers.append(
                {
                    "paper_id": pid,
                    "venue": venue,
                    "title": rec["title"],
                    "page_count": page_count,
                    "total_chars": doc_chars,
                }
            )

        # Build <=12 KB evidence packet
        row_meta = pool_rows.get(pid, {})
        abstract = re.sub(r"\s+", " ", row_meta.get("abstract", "")).strip()
        abstract_short = truncate_utf8(abstract, 1500, "...")
        urls = extract_urls(pages_norm)

        sections = [
            f"=== {pid} ({venue}) ===",
            f"TITLE: {rec['title']}",
            f"PAGES: {page_count} | TOTAL_CHARS: {doc_chars} | EMPTY_PAGES: {len(empty_page_nums)}",
            f"SOURCE: {rec.get('source', '')} | URL: {rec.get('resolved_pdf_url', '')}",
            f"STAGE1_BENCHMARKS: {row_meta.get('benchmarks_mentioned', '')} | MODALITY_HINT: {row_meta.get('modality_hint', '')} | BENCHMARK_PAPER: {row_meta.get('is_benchmark_paper', '')}",
            f"ABSTRACT: {abstract_short}",
            "URLS: " + (" ; ".join(urls) if urls else "none detected"),
            "",
        ]

        for cat_name, pattern in CATEGORIES:
            snippets = pick_category_snippets(pages_norm, pattern, CAT_BUDGET_BYTES)
            if snippets:
                category_coverage[cat_name] += 1
            sections.append(f"[{cat_name}]")
            if snippets:
                sections.extend(snippets)
            else:
                sections.append("(no pattern hits in extracted text)")
            sections.append("")

        packet_text = "\n".join(sections).strip() + "\n"
        if len(packet_text.encode("utf-8")) > MAX_PACKET_BYTES:
            packet_text = truncate_utf8(packet_text, MAX_PACKET_BYTES, "\n[TRUNCATED AT 12KB]\n")

        pkt_path = PKT_DIR / f"{pid}.txt"
        pkt_bytes_raw = packet_text.encode("utf-8")
        assert len(pkt_bytes_raw) <= MAX_PACKET_BYTES, f"{pid} exceeded 12KB: {len(pkt_bytes_raw)}"
        pkt_path.write_bytes(pkt_bytes_raw)
        pkt_bytes = len(pkt_bytes_raw)
        packet_bytes_list.append(pkt_bytes)

        extracted_ok += 1
        venue_stats[venue]["extracted_ok"] += 1

    summary = {
        "eligible_total": len(records),
        "pdfs_downloaded": manifest.get("downloaded_ok", 0),
        "pdfs_unresolved": len(unresolved_papers),
        "venue_split": venue_stats,
        "extracted_ok": extracted_ok,
        "extraction_errors": extraction_errors,
        "scanned_or_low_text_count": len(low_text_papers),
        "scanned_or_low_text_papers": low_text_papers,
        "avg_pages": round(total_pages / extracted_ok, 2) if extracted_ok else 0.0,
        "avg_total_chars": round(total_chars_all / extracted_ok, 1) if extracted_ok else 0.0,
        "avg_packet_bytes": round(sum(packet_bytes_list) / len(packet_bytes_list), 1) if packet_bytes_list else 0.0,
        "max_packet_bytes": max(packet_bytes_list) if packet_bytes_list else 0,
        "category_coverage": category_coverage,
        "unresolved_papers": unresolved_papers,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"EXTRACTED: ok={extracted_ok}/{summary['pdfs_downloaded']} "
        f"(CoRL={venue_stats['CoRL2025']['extracted_ok']}/{venue_stats['CoRL2025']['eligible']}, "
        f"NeurIPS={venue_stats['NeurIPS2025']['extracted_ok']}/{venue_stats['NeurIPS2025']['eligible']}) | "
        f"low_text={len(low_text_papers)} | errors={len(extraction_errors)} | "
        f"avg_pages={summary['avg_pages']} | avg_pkt_bytes={summary['avg_packet_bytes']} | "
        f"max_pkt_bytes={summary['max_packet_bytes']}"
    )


if __name__ == "__main__":
    main()

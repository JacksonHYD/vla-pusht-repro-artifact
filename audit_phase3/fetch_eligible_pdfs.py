#!/usr/bin/env python3
"""Download and validate open-access PDFs for all 207 Stage-2 eligible papers.

Venues:
- CoRL2025 (125 papers): direct PMLR Vol. 305 PDF URLs on raw.githubusercontent.com
- NeurIPS2025 (82 papers): Tier 1 OpenAlex API -> Tier 2 arXiv Atom API (title matching)
  Strictly uses public open-access endpoints; never attempts to bypass OpenReview 403.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import difflib
import json
import pathlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import fitz  # PyMuPDF

ROOT = pathlib.Path(__file__).resolve().parent
POOL_CSV = ROOT / "data" / "stage2_eligible_pool.csv"
MANIFEST_JSON = ROOT / "data" / "pdf_download_manifest.json"
MANIFEST_CSV = ROOT / "data" / "pdf_download_manifest.csv"

CORL_DIR = ROOT / "pdfs" / "corl2025"
NEURIPS_DIR = ROOT / "pdfs" / "neurips2025"
CORL_DIR.mkdir(parents=True, exist_ok=True)
NEURIPS_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "VLA-Phase3-Audit/1.0 (mailto:vla-audit@example.org)",
    "Accept": "application/json,application/atom+xml,application/pdf,*/*",
}

ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/|arXiv:)([0-9]{4}\.[0-9]{4,5}(?:v\d+)?|[a-z\-]+/[0-9]{7})",
    re.IGNORECASE,
)


def clean_latex_title(title: str) -> str:
    # Remove LaTeX macro names like \textit while keeping enclosed text
    s = re.sub(r"\\[a-zA-Z]+\s*", " ", title or "")
    s = s.replace("$", " ").replace("{", " ").replace("}", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_title(title: str) -> str:
    s = clean_latex_title(title).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def title_sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm_title(a), norm_title(b)).ratio()


def validate_pdf(path: pathlib.Path) -> tuple[bool, int, str]:
    if not path.exists():
        return False, 0, "missing"
    try:
        size = path.stat().st_size
        if size < 10_000:
            return False, 0, f"too_small:{size}"
        with path.open("rb") as f:
            magic = f.read(5)
        if magic[:4] != b"%PDF":
            return False, 0, f"bad_magic:{magic!r}"
        with fitz.open(str(path)) as doc:
            n_pages = doc.page_count
        if n_pages < 1:
            return False, 0, "zero_pages"
        return True, n_pages, "ok"
    except Exception as exc:
        return False, 0, f"fitz_err:{exc}"


def download_pdf(url: str, dst: pathlib.Path, timeout: int = 45, retries: int = 3) -> tuple[bool, int, str]:
    tmp = dst.with_suffix(".pdf.tmp")
    last_err = ""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            tmp.write_bytes(data)
            ok, pages, msg = validate_pdf(tmp)
            if ok:
                tmp.replace(dst)
                return True, pages, "ok"
            tmp.unlink(missing_ok=True)
            last_err = f"invalid_pdf:{msg}"
        except urllib.error.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            last_err = f"http_{exc.code}"
            if exc.code in (404, 403, 410):
                break
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            last_err = f"exc:{exc}"
        if attempt < retries - 1:
            time.sleep(1.5 * (2**attempt))
    return False, 0, last_err


def http_get_text(url: str, timeout: int = 25, retries: int = 3, fail_fast_429: bool = False) -> str:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (400, 404) or (fail_fast_429 and exc.code == 429):
                raise
            time.sleep(2.0 * (2**attempt))
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def extract_arxiv_id(text: str) -> str | None:
    if not text:
        return None
    m = ARXIV_ID_RE.search(text)
    if m:
        aid = m.group(1)
        if aid.endswith(".pdf"):
            aid = aid[:-4]
        return aid
    return None


def resolve_via_openalex(title: str) -> dict:
    clean_q = re.sub(r"[^a-zA-Z0-9\s]", " ", clean_latex_title(title))
    clean_q = re.sub(r"\s+", " ", clean_q).strip()
    url = f"https://api.openalex.org/works?search={urllib.parse.quote(clean_q)}&per-page=5"
    try:
        data = json.loads(http_get_text(url, timeout=20, retries=1, fail_fast_429=True))
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            return {"error": "openalex_429", "rate_limited": True, "best_sim": 0.0, "best_title": "", "candidates": []}
        return {"error": f"openalex_api:http_{exc.code}", "best_sim": 0.0, "best_title": "", "candidates": []}
    except Exception as exc:
        return {"error": f"openalex_api:{exc}", "best_sim": 0.0, "best_title": "", "candidates": []}

    results = data.get("results") or []
    scored = []
    for work in results:
        wtitle = work.get("title") or work.get("display_name") or ""
        sim = title_sim(title, wtitle)
        scored.append((sim, wtitle, work))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return {"error": "openalex_no_results", "best_sim": 0.0, "best_title": "", "candidates": []}

    best_sim, best_title, best_work = scored[0]
    if best_sim < 0.88:
        return {
            "error": "openalex_low_sim",
            "best_sim": round(best_sim, 4),
            "best_title": best_title,
            "candidates": [],
        }

    # Collect candidate PDF URLs, preferring arXiv over non-openreview direct PDFs
    arxiv_urls: list[tuple[str, str]] = []
    other_pdf_urls: list[tuple[str, str]] = []
    seen_urls: set[str] = set()

    ids = best_work.get("ids") or {}
    for k, v in ids.items():
        if isinstance(v, str):
            aid = extract_arxiv_id(v)
            if aid:
                u = f"https://arxiv.org/pdf/{aid}.pdf"
                if u not in seen_urls:
                    seen_urls.add(u)
                    arxiv_urls.append(("openalex_arxiv", u))

    locs = []
    if best_work.get("best_oa_location"):
        locs.append(best_work["best_oa_location"])
    locs.extend(best_work.get("locations") or [])

    for loc in locs:
        if not isinstance(loc, dict):
            continue
        for key in ("pdf_url", "landing_page_url"):
            val = loc.get(key) or ""
            aid = extract_arxiv_id(val)
            if aid:
                u = f"https://arxiv.org/pdf/{aid}.pdf"
                if u not in seen_urls:
                    seen_urls.add(u)
                    arxiv_urls.append(("openalex_arxiv", u))
        pdf_url = loc.get("pdf_url") or ""
        if pdf_url and "openreview.net" not in pdf_url.lower() and pdf_url not in seen_urls:
            seen_urls.add(pdf_url)
            other_pdf_urls.append(("openalex_oa_pdf", pdf_url))

    return {
        "error": "",
        "best_sim": round(best_sim, 4),
        "best_title": best_title,
        "candidates": arxiv_urls + other_pdf_urls,
    }


class ArxivRateLimiter:
    def __init__(self, min_interval: float = 3.1) -> None:
        self.min_interval = min_interval
        self.last_call = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        delta = now - self.last_call
        if delta < self.min_interval:
            time.sleep(self.min_interval - delta)
        self.last_call = time.monotonic()


def query_arxiv(search_expr: str, max_results: int, limiter: ArxivRateLimiter) -> list[tuple[str, str]]:
    limiter.wait()
    params = urllib.parse.urlencode(
        {"search_query": search_expr, "start": 0, "max_results": max_results}
    )
    url = f"http://export.arxiv.org/api/query?{params}"
    xml_text = http_get_text(url, timeout=30)
    root = ET.fromstring(xml_text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entries = []
    for entry in root.findall("atom:entry", ns):
        eid = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        etitle = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
        etitle = re.sub(r"\s+", " ", etitle)
        aid = extract_arxiv_id(eid)
        if aid and etitle:
            entries.append((etitle, f"https://arxiv.org/pdf/{aid}.pdf"))
    return entries


def resolve_via_arxiv(title: str, limiter: ArxivRateLimiter) -> dict:
    clean_q = re.sub(r"[^a-zA-Z0-9\s]", " ", clean_latex_title(title))
    clean_q = re.sub(r"\s+", " ", clean_q).strip()
    entries: list[tuple[str, str]] = []
    err_note = ""

    try:
        entries = query_arxiv(f'ti:"{clean_q}"', 5, limiter)
    except Exception as exc:
        err_note = f"arxiv_ti_err:{exc}"

    if not entries:
        words = [w for w in clean_q.split() if len(w) >= 3]
        if not words:
            words = clean_q.split()
        fallback_words = words[:6]
        if fallback_words:
            expr = " AND ".join(f"all:{w}" for w in fallback_words)
            try:
                entries = query_arxiv(expr, 8, limiter)
            except Exception as exc:
                err_note = f"{err_note};arxiv_all_err:{exc}".strip(";")

    if not entries:
        return {
            "error": err_note or "arxiv_no_results",
            "best_sim": 0.0,
            "best_title": "",
            "candidates": [],
        }

    scored = [(title_sim(title, etitle), etitle, pdf_url) for etitle, pdf_url in entries]
    scored.sort(key=lambda x: x[0], reverse=True)
    best_sim, best_title, best_pdf = scored[0]
    if best_sim < 0.85:
        return {
            "error": "arxiv_low_sim",
            "best_sim": round(best_sim, 4),
            "best_title": best_title,
            "candidates": [],
        }
    return {
        "error": "",
        "best_sim": round(best_sim, 4),
        "best_title": best_title,
        "candidates": [("arxiv_api", best_pdf)],
    }


def load_existing_manifest() -> dict[str, dict]:
    if not MANIFEST_JSON.exists():
        return {}
    try:
        data = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
        return {r["paper_id"]: r for r in data.get("records", []) if "paper_id" in r}
    except Exception:
        return {}


def save_manifest(rows: list[dict], by_id: dict[str, dict]) -> None:
    ordered = [by_id[r["paper_id"]] for r in rows if r["paper_id"] in by_id]
    corl_ok = sum(1 for r in ordered if r["venue"] == "CoRL2025" and r["status"] == "ok")
    neurips_ok = sum(1 for r in ordered if r["venue"] == "NeurIPS2025" and r["status"] == "ok")
    corl_total = sum(1 for r in rows if r["venue"] == "CoRL2025")
    neurips_total = sum(1 for r in rows if r["venue"] == "NeurIPS2025")
    by_source: dict[str, int] = {}
    for r in ordered:
        k = f"{r['venue']}:{r['status']}:{r['source']}"
        by_source[k] = by_source.get(k, 0) + 1

    payload = {
        "eligible_total": len(rows),
        "processed": len(ordered),
        "downloaded_ok": corl_ok + neurips_ok,
        "unresolved_or_failed": len(ordered) - (corl_ok + neurips_ok),
        "corl_total": corl_total,
        "corl_ok": corl_ok,
        "neurips_total": neurips_total,
        "neurips_ok": neurips_ok,
        "breakdown": by_source,
        "records": ordered,
    }
    MANIFEST_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    cols = [
        "paper_id",
        "venue",
        "title",
        "status",
        "source",
        "resolved_pdf_url",
        "local_pdf_path",
        "page_count",
        "bytes",
        "best_sim",
        "best_candidate_title",
        "error",
    ]
    with MANIFEST_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for rec in ordered:
            w.writerow({c: rec.get(c, "") for c in cols})


def main() -> None:
    with POOL_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"Loaded {len(rows)} eligible papers from {POOL_CSV}")

    existing = load_existing_manifest()
    results_by_id: dict[str, dict] = {}

    corl_todo = []
    neurips_todo = []

    for row in rows:
        pid = row["paper_id"]
        venue = row["venue"]
        target_dir = CORL_DIR if venue == "CoRL2025" else NEURIPS_DIR
        pdf_path = target_dir / f"{pid}.pdf"

        ok, n_pages, msg = validate_pdf(pdf_path)
        prev = existing.get(pid, {})
        can_reuse = ok and (venue == "CoRL2025" or bool(prev.get("resolved_pdf_url")))
        if can_reuse:
            results_by_id[pid] = {
                "paper_id": pid,
                "venue": venue,
                "title": row["title"],
                "status": "ok",
                "source": prev.get("source") or "corl_pmlr",
                "resolved_pdf_url": prev.get("resolved_pdf_url") or row.get("pdf_url", ""),
                "local_pdf_path": str(pdf_path),
                "page_count": n_pages,
                "bytes": pdf_path.stat().st_size,
                "best_sim": prev.get("best_sim", 1.0 if venue == "CoRL2025" else ""),
                "best_candidate_title": prev.get("best_candidate_title", row["title"] if venue == "CoRL2025" else ""),
                "error": "",
            }
        else:
            if pdf_path.exists():
                pdf_path.unlink(missing_ok=True)
            if venue == "CoRL2025":
                corl_todo.append((row, pdf_path))
            elif venue == "NeurIPS2025":
                neurips_todo.append((row, pdf_path))
            else:
                raise ValueError(f"Unexpected venue: {venue}")

    print(
        f"Already valid on disk: {len(results_by_id)} | "
        f"CoRL to fetch: {len(corl_todo)} | NeurIPS to resolve/fetch: {len(neurips_todo)}"
    )

    # 1. Fetch CoRL2025 PDFs concurrently (max_workers=4)
    def fetch_corl(item: tuple[dict, pathlib.Path]) -> dict:
        row, pdf_path = item
        pid = row["paper_id"]
        url = (row.get("pdf_url") or "").strip()
        if not url:
            return {
                "paper_id": pid,
                "venue": row["venue"],
                "title": row["title"],
                "status": "failed",
                "source": "corl_pmlr",
                "resolved_pdf_url": "",
                "local_pdf_path": "",
                "page_count": 0,
                "bytes": 0,
                "best_sim": 1.0,
                "best_candidate_title": row["title"],
                "error": "missing_pdf_url",
            }
        ok, n_pages, msg = download_pdf(url, pdf_path, timeout=45, retries=3)
        return {
            "paper_id": pid,
            "venue": row["venue"],
            "title": row["title"],
            "status": "ok" if ok else "failed",
            "source": "corl_pmlr",
            "resolved_pdf_url": url,
            "local_pdf_path": str(pdf_path) if ok else "",
            "page_count": n_pages if ok else 0,
            "bytes": pdf_path.stat().st_size if ok else 0,
            "best_sim": 1.0,
            "best_candidate_title": row["title"],
            "error": "" if ok else msg,
        }

    if corl_todo:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(fetch_corl, it) for it in corl_todo]
            for idx, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                results_by_id[rec["paper_id"]] = rec
                if idx % 20 == 0 or rec["status"] != "ok":
                    print(f"[CoRL {idx}/{len(corl_todo)}] {rec['paper_id']} -> {rec['status']} ({rec['error']})")
                if idx % 10 == 0:
                    save_manifest(rows, results_by_id)
        save_manifest(rows, results_by_id)

    # 2. Resolve & fetch NeurIPS2025 PDFs cleanly (OpenAlex -> arXiv)
    arxiv_limiter = ArxivRateLimiter(min_interval=3.1)
    openalex_429_streak = 0
    openalex_disabled = False
    for idx, (row, pdf_path) in enumerate(neurips_todo, 1):
        pid = row["paper_id"]
        title = row["title"]
        best_sim = 0.0
        best_title = ""
        err_msgs: list[str] = []
        downloaded = False
        chosen_source = ""
        chosen_url = ""
        n_pages = 0

        # Tier 1: OpenAlex (circuit-breaks after 2 consecutive 429s)
        if not openalex_disabled:
            time.sleep(0.25)
            oa = resolve_via_openalex(title)
            if oa.get("rate_limited"):
                openalex_429_streak += 1
                if openalex_429_streak >= 2:
                    openalex_disabled = True
                    print("OpenAlex returned consecutive 429s; switching directly to arXiv API tier.", flush=True)
            else:
                openalex_429_streak = 0
            if oa.get("best_sim", 0.0) > best_sim:
                best_sim = oa["best_sim"]
                best_title = oa.get("best_title", "")
            if oa.get("error"):
                err_msgs.append(oa["error"])

            for src_tag, cand_url in oa.get("candidates", []):
                ok, pages, msg = download_pdf(cand_url, pdf_path, timeout=45, retries=3)
                if ok:
                    downloaded = True
                    chosen_source = src_tag
                    chosen_url = cand_url
                    n_pages = pages
                    break
                err_msgs.append(f"{src_tag}({cand_url}):{msg}")
        else:
            err_msgs.append("openalex_skipped_after_429")

        # Tier 2: arXiv Atom API
        if not downloaded:
            ax = resolve_via_arxiv(title, arxiv_limiter)
            if ax.get("best_sim", 0.0) > best_sim:
                best_sim = ax["best_sim"]
                best_title = ax.get("best_title", "")
            if ax.get("error"):
                err_msgs.append(ax["error"])

            for src_tag, cand_url in ax.get("candidates", []):
                time.sleep(0.5)
                ok, pages, msg = download_pdf(cand_url, pdf_path, timeout=45, retries=3)
                if ok:
                    downloaded = True
                    chosen_source = src_tag
                    chosen_url = cand_url
                    n_pages = pages
                    break
                err_msgs.append(f"{src_tag}({cand_url}):{msg}")

        results_by_id[pid] = {
            "paper_id": pid,
            "venue": row["venue"],
            "title": title,
            "status": "ok" if downloaded else "unresolved",
            "source": chosen_source if downloaded else "none",
            "resolved_pdf_url": chosen_url if downloaded else "",
            "local_pdf_path": str(pdf_path) if downloaded else "",
            "page_count": n_pages if downloaded else 0,
            "bytes": pdf_path.stat().st_size if downloaded else 0,
            "best_sim": best_sim,
            "best_candidate_title": best_title,
            "error": "" if downloaded else "; ".join(err_msgs),
        }
        print(
            f"[NeurIPS {idx}/{len(neurips_todo)}] {pid} -> {results_by_id[pid]['status']} "
            f"({chosen_source or results_by_id[pid]['error'][:60]}) sim={best_sim}",
            flush=True,
        )
        if idx % 10 == 0:
            save_manifest(rows, results_by_id)

    save_manifest(rows, results_by_id)
    summary = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    print(
        f"DONE: total={summary['eligible_total']} ok={summary['downloaded_ok']} "
        f"(CoRL={summary['corl_ok']}/{summary['corl_total']}, "
        f"NeurIPS={summary['neurips_ok']}/{summary['neurips_total']}) "
        f"unresolved_or_failed={summary['unresolved_or_failed']}"
    )


if __name__ == "__main__":
    main()

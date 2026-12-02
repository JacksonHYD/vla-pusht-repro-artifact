#!/usr/bin/env python3
"""Download NeurIPS 2025 & CoRL 2025 official catalogs and run transparent Stage-1 screening."""

from __future__ import annotations

import csv
import html
import json
import pathlib
import re
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

NEURIPS_URL = "https://neurips.cc/static/virtual/data/neurips-2025-orals-posters.json"
CORL_URL = "https://proceedings.mlr.press/v305/"
CORL_BIB_CANDIDATES = [
    "https://proceedings.mlr.press/v305/assets/bib/bibliography.bib",
    "https://proceedings.mlr.press/v305/bibliography.bib",
    "https://proceedings.mlr.press/v305/assets/bib/citeproc.yaml",
]

BENCH_PATTERNS = {
    "PushT": re.compile(r"\b(pusht|push-t)\b", re.I),
    "LIBERO": re.compile(r"\blibero\b", re.I),
    "Robomimic": re.compile(r"\b(robomimic|robosuite)\b", re.I),
    "RLBench": re.compile(r"\brlbench\b", re.I),
    "CALVIN": re.compile(r"\bcalvin\b", re.I),
    "ALOHA": re.compile(r"\baloha\b", re.I),
    "MetaWorld": re.compile(r"\b(metaworld|meta-world)\b", re.I),
    "ManiSkill": re.compile(r"\b(maniskill|mani-skill)\b", re.I),
    "SIMPLER": re.compile(r"\b(?:SIMPLER|SimplerEnv|simplerenv|simpler-env|SIMPLER-Env)\b"),
    "RoboCasa": re.compile(r"\brobocasa\b", re.I),
    "MimicGen": re.compile(r"\bmimicgen\b", re.I),
    "BEHAVIOR": re.compile(r"\bbehavior[- ]1k\b", re.I),
    "Adroit/Dex": re.compile(r"\b(adroit|dexart|bidexhands|bi-dexhands)\b", re.I),
    "FrankaKitchen": re.compile(r"\b(franka kitchen|d4rl kitchen)\b", re.I),
}

STRONG_MANIP_RE = re.compile(
    r"(robot\w*\s+manipul\w*|visuomotor|vision-language-action|"
    r"diffusion\s+policy|action\s+chunk\w*|bimanual\s+(?:robot|manipul|policy|imitation)|"
    r"dexterous\s+manipul\w*|robotic\s+imitation|mobile\s+manipul\w*|pick[- ]and[- ]place|"
    r"vq-bet|robomimic|lerobot|octo|openvla|\bpi0\b|\\pi_0)",
    re.I,
)
VLA_RE = re.compile(r"\bvla\b", re.I)
ROBOT_CTX_RE = re.compile(r"\b(robot|robotic|manipulat|arm|gripper|end-effector|policy|embodied|action|teleop|demonstrat)\b", re.I)
IL_RE = re.compile(r"\b(imitation learning|behavior cloning|behavioural cloning|learning from demonstrations|offline rl)\b", re.I)
EXCLUDE_NON_MANIP_RE = re.compile(
    r"\b(autonomous driving|self-driving|vehicle|traffic|uav|quadrotor|drone|aerial|quadruped|legged locomotion|"
    r"bipedal locomotion|humanoid walking|humanoid locomotion|gait|slam|odometry|underwater|surgical navigation|"
    r"protein|molecule|drug discovery|radio astronomy|very large array|eeg|mri|ct scan)\b",
    re.I,
)


def fetch_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "VLA-Phase3-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def detected_benchmarks(text: str) -> list[str]:
    return [name for name, rx in BENCH_PATTERNS.items() if rx.search(text)]


def parse_corl_bib(bib_text: str) -> tuple[dict[str, dict], dict[str, dict]]:
    by_title: dict[str, dict] = {}
    by_slug: dict[str, dict] = {}
    for block in re.split(r"\n@inproceedings\s*\{", bib_text, flags=re.I):
        if "title" not in block.lower():
            continue
        key_m = re.match(r"([^,\s]+)\s*,", block)
        title_m = re.search(r"\btitle\s*=\s*\{(.*?)\}\s*,", block, flags=re.S | re.I)
        abs_m = re.search(r"\babstract\s*=\s*\{(.*?)\}\s*(?:,|\n\})", block, flags=re.S | re.I)
        pdf_m = re.search(r"\bpdf\s*=\s*\{(.*?)\}", block, flags=re.S | re.I)
        url_m = re.search(r"\burl\s*=\s*\{(.*?)\}", block, flags=re.S | re.I)
        info = {
            "abstract": re.sub(r"\s+", " ", abs_m.group(1)).strip() if abs_m else "",
            "bib_pdf": pdf_m.group(1).strip() if pdf_m else "",
            "bib_url": url_m.group(1).strip() if url_m else "",
        }
        if key_m:
            by_slug[key_m.group(1).strip()] = info
        if title_m:
            norm_t = re.sub(r"[^a-z0-9]+", "", re.sub(r"[\{\}\$\\\\]", "", title_m.group(1)).lower())
            by_title[norm_t] = info
    return by_title, by_slug


def load_or_fetch_corl() -> list[dict]:
    html_cache = DATA_DIR / "corl_2025_v305.html"
    bib_cache = DATA_DIR / "corl_2025_v305.bib"
    html_text = html_cache.read_text(encoding="utf-8") if html_cache.exists() else fetch_text(CORL_URL, timeout=30)
    if not html_cache.exists():
        html_cache.write_text(html_text, encoding="utf-8")

    bib_by_title: dict[str, dict] = {}
    bib_by_slug: dict[str, dict] = {}
    if bib_cache.exists():
        bib_by_title, bib_by_slug = parse_corl_bib(bib_cache.read_text(encoding="utf-8"))
    else:
        bib_links = re.findall(r'href="([^"]+\.bib)"', html_text)
        for cand in [*bib_links, *CORL_BIB_CANDIDATES]:
            full = cand if cand.startswith("http") else f"https://proceedings.mlr.press/v305/{cand.lstrip('/')}"
            try:
                txt = fetch_text(full, timeout=20)
                if "@inproceedings" in txt.lower():
                    bib_by_title, bib_by_slug = parse_corl_bib(txt)
                    bib_cache.write_text(txt, encoding="utf-8")
                    print(f"Fetched CoRL 2025 BibTeX from {full}: {len(bib_by_slug)} entries")
                    break
            except Exception:
                continue

    blocks = html_text.split('<div class="paper">')[1:]

    papers = []
    for idx, blk in enumerate(blocks, 1):
        blk = blk.split("</section>")[0]
        t_m = re.search(r'<p class="title">(.*?)</p>', blk, flags=re.S)
        a_m = re.search(r'<span class="authors">(.*?)</span>', blk, flags=re.S)
        pdf_m = re.search(r'href="(https://[^"]+\.pdf)"', blk)
        abs_link_m = re.search(r'href="(https://proceedings\.mlr\.press/v305/[^"]+\.html)"', blk)
        if not t_m:
            continue
        title = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", t_m.group(1))).strip())
        authors = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", a_m.group(1))).strip()) if a_m else ""
        norm_t = re.sub(r"[^a-z0-9]+", "", re.sub(r"[\{\}\$\\\\]", "", title).lower())
        slug = ""
        if abs_link_m:
            slug = pathlib.Path(abs_link_m.group(1)).stem
        b_info = bib_by_title.get(norm_t) or bib_by_slug.get(slug, {})
        papers.append({
            "paper_id": f"CoRL2025_{idx:03d}",
            "venue": "CoRL2025",
            "title": title,
            "authors": authors,
            "abstract": b_info.get("abstract", ""),
            "paper_url": abs_link_m.group(1) if abs_link_m else b_info.get("bib_url", ""),
            "pdf_url": pdf_m.group(1) if pdf_m else b_info.get("bib_pdf", ""),
        })

    (DATA_DIR / "corl_2025_raw.json").write_text(json.dumps(papers, indent=2, ensure_ascii=False), encoding="utf-8")
    return papers


def screen_neurips(papers: list[dict]) -> tuple[list[dict], list[dict]]:
    included, excluded_log = [], []
    for r in papers:
        title = (r.get("name") or "").strip()
        abstract = (r.get("abstract") or "").strip()
        kw_field = " ".join(r.get("keywords") or []) if isinstance(r.get("keywords"), list) else str(r.get("keywords") or "")
        topic = str(r.get("topic") or "")
        text = f"{title}\n{abstract}\n{kw_field}\n{topic}"

        benches = detected_benchmarks(text)
        has_strong = bool(STRONG_MANIP_RE.search(text))
        has_vla = bool(VLA_RE.search(text) and ROBOT_CTX_RE.search(text))
        has_il_robot = bool(IL_RE.search(text) and re.search(r"\b(robot|robotic|manipulat|arm|gripper|bimanual|teleop)\b", text, re.I))

        if not (benches or has_strong or has_vla or has_il_robot):
            continue

        # Check obvious non-manipulation exclusions ONLY if no named manipulation bench & no explicit manipulation/visuomotor hit
        excl_m = EXCLUDE_NON_MANIP_RE.search(text)
        explicit_manip = bool(re.search(r"\b(manipulat\w*|visuomotor|bimanual|pick[- ]and[- ]place|diffusion policy|action chunk)\b", text, re.I))
        row = {
            "paper_id": f"NeurIPS2025_{r.get('id')}",
            "venue": "NeurIPS2025",
            "title": title,
            "decision": r.get("decision") or "",
            "topic": topic,
            "benchmarks_mentioned": ";".join(benches),
            "trigger_flags": ";".join([k for k, v in [("bench", bool(benches)), ("strong_manip", has_strong), ("vla_robot", has_vla), ("il_robot", has_il_robot)] if v]),
            "paper_url": r.get("paper_url") or r.get("virtualsite_url") or "",
            "pdf_url": r.get("paper_pdf_url") or "",
            "abstract": abstract,
        }
        if excl_m and not benches and not explicit_manip:
            row["stage1_decision"] = "exclude_stage1"
            row["stage1_reason"] = f"non_manip_keyword:{excl_m.group(0)}"
            excluded_log.append(row)
        else:
            row["stage1_decision"] = "include_candidate"
            row["stage1_reason"] = "matched_manip_or_bench"
            included.append(row)
    return included, excluded_log


def screen_corl(papers: list[dict]) -> tuple[list[dict], list[dict]]:
    all_rows, candidates = [], []
    for p in papers:
        text = f"{p['title']}\n{p['abstract']}"
        benches = detected_benchmarks(text)
        excl_m = EXCLUDE_NON_MANIP_RE.search(text)
        explicit_manip = bool(
            benches
            or STRONG_MANIP_RE.search(text)
            or re.search(r"\b(manipulat\w*|visuomotor|bimanual|grasp\w*|pick|object|tabletop|dexter\w*|vla|policy|imitation|demonstrat\w*|teleop\w*|cable|cloth|deformable|tactile|kitchen|peg|insert\w*)\b", text, re.I)
        )
        if excl_m and not benches and not re.search(r"\b(manipulat\w*|visuomotor|bimanual|diffusion policy|action chunk|imitation learning)\b", text, re.I):
            decision = "exclude_stage1"
            reason = f"non_manip_keyword:{excl_m.group(0)}"
        elif explicit_manip:
            decision = "include_candidate"
            reason = "matched_corl_manip_or_policy"
        else:
            # Never silently exclude ambiguous CoRL titles in Stage 1
            decision = "include_candidate"
            reason = "stage1_ambiguous_need_pdf"

        row = {
            "paper_id": p["paper_id"],
            "venue": "CoRL2025",
            "title": p["title"],
            "decision": "CoRL2025",
            "topic": "Robot Learning",
            "benchmarks_mentioned": ";".join(benches),
            "trigger_flags": "corl_full_venue",
            "paper_url": p["paper_url"],
            "pdf_url": p["pdf_url"],
            "abstract": p["abstract"],
            "stage1_decision": decision,
            "stage1_reason": reason,
        }
        all_rows.append(row)
        if decision == "include_candidate":
            candidates.append(row)
    return all_rows, candidates


def write_csv(path: pathlib.Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> None:
    neurips_cache = DATA_DIR / "neurips_2025_raw.json"
    if neurips_cache.exists():
        print("Loading cached NeurIPS 2025 JSON...")
        neurips_raw = json.loads(neurips_cache.read_text(encoding="utf-8"))
    else:
        print("Fetching NeurIPS 2025 JSON...")
        neurips_raw = json.loads(fetch_text(NEURIPS_URL, timeout=40))
        neurips_cache.write_text(json.dumps(neurips_raw, ensure_ascii=False), encoding="utf-8")
    n_list = neurips_raw.get("results", [])
    print(f"NeurIPS 2025 count={neurips_raw.get('count')} results_len={len(n_list)}")

    print("Fetching CoRL 2025 PMLR v305...")
    corl_list = load_or_fetch_corl()
    print(f"CoRL 2025 total={len(corl_list)}")

    n_inc, n_exc = screen_neurips(n_list)
    c_all, c_inc = screen_corl(corl_list)
    combined = n_inc + c_inc

    fields = [
        "paper_id", "venue", "title", "decision", "topic",
        "benchmarks_mentioned", "trigger_flags", "stage1_decision", "stage1_reason",
        "paper_url", "pdf_url", "abstract",
    ]
    write_csv(DATA_DIR / "candidates_stage1.csv", combined, fields)
    write_csv(DATA_DIR / "neurips_2025_excluded_log.csv", n_exc, fields)
    write_csv(DATA_DIR / "corl_2025_screen.csv", c_all, fields)

    bench_counts: dict[str, int] = {}
    for row in combined:
        for b in filter(None, row["benchmarks_mentioned"].split(";")):
            bench_counts[b] = bench_counts.get(b, 0) + 1

    summary = {
        "neurips_2025": {
            "total_papers": len(n_list),
            "stage1_keyword_hits": len(n_inc) + len(n_exc),
            "stage1_excluded_logged": len(n_exc),
            "stage1_candidates": len(n_inc),
        },
        "corl_2025": {
            "total_papers": len(corl_list),
            "stage1_excluded_logged": len(c_all) - len(c_inc),
            "stage1_candidates": len(c_inc),
            "stage1_ambiguous_kept": sum(1 for r in c_inc if r["stage1_reason"] == "stage1_ambiguous_need_pdf"),
            "has_abstract_count": sum(1 for r in c_all if r["abstract"]),
        },
        "total_stage1_candidates": len(combined),
        "benchmark_mentions_in_candidates": dict(sorted(bench_counts.items(), key=lambda kv: -kv[1])),
    }
    (DATA_DIR / "screening_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

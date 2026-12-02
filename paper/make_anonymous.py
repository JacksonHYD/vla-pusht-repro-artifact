r"""Generate double-blind anonymous NeurIPS E&D PDF without modifying main.tex.

Switches \usepackage[preprint, nonatbib]{neurips_2026} -> [eandd, nonatbib],
strips author/affiliation and public repository/DOI identifiers, compiles
main_anonymous.pdf via two pdflatex passes, and verifies zero leaks in both
source tex and extracted PDF text + metadata.

Usage:
    python make_anonymous.py
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

PAPER_DIR = Path(__file__).resolve().parent
SRC = PAPER_DIR / "main.tex"
OUT_PDF = PAPER_DIR / "main_anonymous.pdf"
PDFLATEX = os.environ.get("PDFLATEX", "pdflatex")

REPLACEMENTS = [
    (
        r"\usepackage[preprint, nonatbib]{neurips_2026}",
        r"\usepackage[eandd, nonatbib]{neurips_2026}",
    ),
    ("Yandong Huang", "Anonymous Author(s)"),
    ("Beijing Information Science and Technology University", "Affiliation withheld for review"),
    (
        r"\url{https://github.com/JacksonHYD/vla-pusht-repro-artifact}",
        "the anonymized supplementary repository",
    ),
    (
        r"archived at \href{https://doi.org/10.5281/zenodo.24738145}{DOI~\nolinkurl{10.5281/zenodo.24738145}}",
        "archived in an anonymized persistent repository",
    ),
    (
        r"\url{https://huggingface.co/JacksonHYD/pusht-repro-checkpoints}",
        "an anonymized model repository",
    ),
]

LEAKS = [
    "yandong",
    "jacksonhyd",
    "beijing information",
    "24738145",
    "24034427",
    "vla-pusht-repro-artifact",
    "pusht-repro-checkpoints",
]


def main() -> None:
    src = SRC.read_text(encoding="utf-8")
    hits = 0
    for old, new in REPLACEMENTS:
        if old in src:
            src = src.replace(old, new)
            hits += 1

    if "[eandd" not in src:
        raise SystemExit("Failed to switch neurips_2026 option to [eandd, nonatbib].")

    left = [k for k in LEAKS if k in src.casefold()]
    if left:
        raise SystemExit(f"Source leak tokens remain after anonymization: {', '.join(left)}")

    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "main.tex").write_bytes(src.encode("utf-8"))
        sty = PAPER_DIR / "neurips_2026.sty"
        if not sty.exists():
            raise SystemExit(f"Missing style file: {sty}")
        shutil.copy2(sty, tmp / "neurips_2026.sty")
        figs_dir = PAPER_DIR / "figs"
        if figs_dir.is_dir():
            shutil.copytree(figs_dir, tmp / "figs")

        for _ in range(2):
            r = subprocess.run(
                [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                cwd=tmp, capture_output=True, text=True, errors="replace",
            )
            if r.returncode != 0:
                print((r.stdout or "")[-2000:])
                raise SystemExit("pdflatex compilation failed for anonymous build")

        out_tmp = tmp / "main.pdf"
        # Scan compiled PDF text and metadata for leaks via PyMuPDF (mandatory)
        try:
            import fitz
        except ImportError as exc:
            raise SystemExit(
                "PyMuPDF (fitz) is required to audit compiled PDF text/metadata for anonymity leaks."
            ) from exc

        doc = fitz.open(out_tmp)
        meta_txt = " ".join(str(v) for v in (doc.metadata or {}).values())
        body_txt = "\n".join(pg.get_text("text") for pg in doc)
        doc.close()
        full_lower = (meta_txt + "\n" + body_txt).casefold()
        pdf_leaks = [k for k in LEAKS if k in full_lower]
        if pdf_leaks:
            raise SystemExit(f"Compiled PDF leak detected: {', '.join(pdf_leaks)}")

        shutil.copy2(out_tmp, OUT_PDF)
        print(f"Replaced {hits} items; compiled {OUT_PDF.name}; source & PDF leak audit PASSED.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

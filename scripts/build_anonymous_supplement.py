#!/usr/bin/env python3
"""Build and check an anonymous reviewer ZIP with the Python standard library."""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent.parent
REBUILD = Path("scripts/rebuild_tables_from_artifact.py")
TREES = ("results/eval", "patches", "audit_phase3")
EXCLUDED = {"readme.md", "citation.cff", ".zenodo.json", "__pycache__", ".git",
            "main.pdf", "main.tex", "make_anonymous.py"}
TOKENS = ("yandong", "jacksonhyd", "beijing information", "24034427", "24738145",
          "vla-pusht-repro", "pusht-repro-checkpoints", "c:/users", "f:/vla")
# Remove only the known machine prefix on archived audit, checkout and video paths.
# Consume doubled JSON separators as well as single Windows/POSIX separators.
LOCAL_ROOT = re.compile(rb"(?:f:[/\\]+vla|/mnt/f/vla)[/\\]+(?=(?:audit_phase3|lerobot|outputs)\b)",
                        re.IGNORECASE)


def inputs():
    for tree in TREES:
        directory = ROOT / tree
        if not directory.is_dir():
            raise ValueError(f"Missing required directory: {tree}")
        for path in sorted(directory.rglob("*")):
            rel = path.relative_to(ROOT)
            if any(p.lower() in EXCLUDED or p.startswith(".") for p in rel.parts):
                continue
            if path.is_symlink() or path.resolve() != path:
                raise ValueError(f"Unexpected link: {rel}")
            if path.is_file():
                yield rel
    yield REBUILD
    optional = Path("scripts/repro_audit.py")
    if (ROOT / optional).is_file():
        yield optional


def build(archive_path):
    with ZipFile(archive_path, "w") as archive:
        for rel in inputs():
            source = ROOT / rel
            if source.resolve() != source:
                raise ValueError(f"Unexpected link: {rel}")
            data = source.read_bytes()
            if rel.parts[0] in ("results", "audit_phase3") and rel.suffix.lower() in (
                ".json", ".csv", ".py", ".tex", ".md", ".jsonl",
            ):
                data = LOCAL_ROOT.sub(b"", data)
            # Stable ordering, permissions and timestamp; omit host metadata.
            info = ZipInfo(rel.as_posix())
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)


def scan(archive_path):
    def inspect(name, content):
        # Also catches doubled separators in JSON strings and POSIX path spellings.
        normalized = re.sub(r"[/\\]+", "/", content.casefold())
        for token in TOKENS:
            if token in normalized:
                raise ValueError(f"Identity leak in {name}: matched {token!r}")

    with ZipFile(archive_path) as archive:
        for member in archive.infolist():
            inspect(member.filename, member.filename)
            data = archive.read(member)  # validates the member's CRC as well
            # Latin-1 preserves all ASCII token bytes, even in unknown encodings
            # and binary metadata. Check wide-character encodings independently.
            inspect(member.filename, data.decode("latin-1"))
            if b"\0" in data:
                for encoding in ("utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"):
                    inspect(member.filename, data.decode(encoding, errors="replace"))
            if member.filename.endswith((".json", ".jsonl")) and b"\\u" in data:
                # Check JSON-escaped identity strings as well as their stored bytes.
                if member.filename.endswith(".jsonl"):
                    records = (json.loads(line) for line in data.splitlines() if line.strip())
                else:
                    records = [json.loads(data)]
                for record in records:
                    inspect(member.filename, json.dumps(record, ensure_ascii=False))
        print(f"Scanned {len(archive.infolist())} ZIP members: 0 identity-token leaks.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "anonymous_supplement.zip",
                        help="destination ZIP (default: anonymous_supplement.zip in the system temp directory)")
    parser.add_argument("--verify-extract", action="store_true",
                        help="run the offline table rebuild in a fresh extraction (default: scan only)")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.suffix.lower() != ".zip" or any(ROOT / tree in out.parents for tree in TREES):
        parser.error("--out must be a .zip file outside the bundled input directories")
    # Publish atomically only after all requested checks pass.
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        pending = Path(staging) / "supplement.zip"
        build(pending)
        scan(pending)
        if args.verify_extract:
            with tempfile.TemporaryDirectory() as temp:
                with ZipFile(pending) as archive:
                    archive.extractall(temp)
                subprocess.run([sys.executable, "-I", "-S", "-B", str(REBUILD)],
                               cwd=temp, check=True)
            print("Standalone offline rebuild: PASS.")
        os.replace(pending, out)
    print(f"Verified archive: {out}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
        sys.exit(f"FAIL: {error}")

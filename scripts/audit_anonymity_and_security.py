#!/usr/bin/env python3
"""Automated double-blind anonymity, privacy, and security hygiene auditor.

Scans every file in the repository — including decompressed `.jsonl.gz` archives,
`.npz` key names, and PDF document metadata — and exits non-zero if any violation is found.

Optionally pass `--terms-file path/to/private_terms.txt` (newline-separated terms kept
outside the repository) to verify zero occurrences of custom identity or affiliation strings.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# Generic hygiene patterns (local machine paths, credentials, deprecated internal IDs)
GENERIC_FORBIDDEN = re.compile(
    r"("
    r"/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|C:\\\\Users\\\\|"
    r"sk-or-v1-|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
    r"univ_org_emails|2024_02_04|ind333"
    r")",
    re.I,
)

# Corpora whose raw email texts must NEVER be present in this repository
PRIVATE_PREFIXES = ("promo:", "real_org_", "jericho:")
PRIVATE_CORPORA = {
    "real_mailbox",
    "real_org_mail",
    "jericho",
    "spaphish",
    "spearphishmx",
    "ephishllm",
    "bulk_phish",
    "bulk_benign",
    "archival_cal",
    "archival_test",
}


def iter_repo_files() -> list[Path]:
    files = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT)
        if any(part in {".git", "__pycache__", ".pytest_cache", ".venv"} for part in rel.parts):
            continue
        files.append(p)
    return files


def scan_text(rel_str: str, text: str, custom_re: re.Pattern[str] | None, errors: list[str]) -> None:
    if rel_str != "scripts/audit_anonymity_and_security.py":
        for m in GENERIC_FORBIDDEN.finditer(text):
            snippet = text[max(0, m.start() - 25) : min(len(text), m.end() + 25)].replace("\n", " ")
            errors.append(f"[FORBIDDEN MATCH] {rel_str}: matched '{m.group(0)}' in ...{snippet}...")
            break
    if custom_re is not None:
        for m in custom_re.finditer(text):
            snippet = text[max(0, m.start() - 25) : min(len(text), m.end() + 25)].replace("\n", " ")
            errors.append(f"[CUSTOM TERM MATCH] {rel_str}: matched '{m.group(0)}' in ...{snippet}...")
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit repository for privacy, credential, and anonymity hygiene.")
    parser.add_argument(
        "--terms-file",
        type=Path,
        default=None,
        help="Optional newline-separated file of custom terms to verify absent from every file.",
    )
    args = parser.parse_args()

    custom_re: re.Pattern[str] | None = None
    if args.terms_file is not None:
        terms = [ln.strip() for ln in args.terms_file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if terms:
            custom_re = re.compile("|".join(re.escape(t) for t in terms), re.I)

    errors: list[str] = []
    scanned = 0

    for p in iter_repo_files():
        rel = p.relative_to(REPO_ROOT).as_posix()
        scanned += 1
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
                content = fh.read()
            scan_text(rel, content, custom_re, errors)
            if rel.endswith(".jsonl.gz"):
                for ln in content.splitlines():
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    if "text" in obj:
                        eid = str(obj.get("email_id", ""))
                        corp = str(obj.get("corpus", ""))
                        if eid.startswith(PRIVATE_PREFIXES) or corp in PRIVATE_CORPORA:
                            errors.append(f"[PRIVATE TEXT LEAK] {rel}: raw 'text' present for email_id={eid}, corpus={corp}")
                            break
        elif p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                for k in z.files:
                    scan_text(f"{rel}::{k}", k, custom_re, errors)
                    if z[k].dtype.kind in ("U", "S", "O"):
                        errors.append(f"[NPZ STRING DATA] {rel}::{k}: expected numeric scores only, got dtype={z[k].dtype}")
        elif p.suffix == ".pdf":
            raw = p.read_bytes().decode("latin1", errors="ignore")
            scan_text(rel, raw, custom_re, errors)
            for tag in ("/Author", "/Title"):
                m = re.search(rf"{tag}\s*\(([^)]+)\)", raw)
                if m and m.group(1).strip():
                    errors.append(f"[PDF METADATA] {rel}: non-empty {tag}=({m.group(1)})")
        else:
            txt = p.read_text(encoding="utf-8", errors="replace")
            scan_text(rel, txt, custom_re, errors)

    mf_path = REPO_ROOT / "manifests/dataset_manifest.jsonl.gz"
    if not mf_path.exists():
        errors.append("[MISSING] manifests/dataset_manifest.jsonl.gz")
    else:
        with gzip.open(mf_path, "rt", encoding="utf-8") as fh:
            mf = [json.loads(l) for l in fh if l.strip()]
        if len(mf) != 45888:
            errors.append(f"[MANIFEST COUNT] expected 45888, got {len(mf)}")
        if len({r["email_id"] for r in mf}) != 45888:
            errors.append("[MANIFEST DUP] duplicate email_id found")
        if any("text" in r for r in mf):
            errors.append("[MANIFEST TEXT] raw 'text' field found in dataset_manifest.jsonl.gz")

    print(f"Audited {scanned} files (including decompressed .gz archives, .npz keys, and PDF metadata).")
    if errors:
        print(f"[FAIL] Found {len(errors)} violation(s):")
        for e in errors[:30]:
            print("  -", e)
        sys.exit(1)
    print("[PASS] 0 anonymity, privacy, credential, or security hygiene violations found.")


if __name__ == "__main__":
    main()

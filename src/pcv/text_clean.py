"""Symmetric, non-destructive email canonicalization and Format-Only shortcut features."""

from __future__ import annotations

import re
import unicodedata
import warnings

import numpy as np
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

HTML_DETECT_RE = re.compile(r"<\s*(?:html|body|div|p|br|a|table|span|tr|td|ul|li|h[1-6]|font|img)\b", re.I)
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'()\[\]{}]+", re.I)
EXAMPLE_SUB_STREAMVIBE = re.compile(r"(?i)\b([a-z0-9.-]*streamvibe)\.example(?:\.com)?\b")
EXAMPLE_SUB_ALDERWICK = re.compile(r"(?i)\b([a-z0-9.-]*alderwick(?:[-_]?xl)?)\.example(?:\.com)?\b")
EXAMPLE_SUB_GENERIC = re.compile(r"(?i)\b([a-z0-9-]+)\.example(?:\.com)?\b")
EXAMPLE_BARE = re.compile(r"(?i)\bexample\.com\b")


def html_to_text_preserve_links(raw: str) -> str:
    """Convert HTML to plain text while preserving inline <a href> link targets."""
    if not raw or not HTML_DETECT_RE.search(raw):
        return raw or ""
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "head", "meta", "noscript"]):
        tag.decompose()
    for a in soup.find_all("a"):
        href = (a.get("href") or "").strip()
        txt = a.get_text(" ", strip=True)
        if href and not href.lower().startswith("javascript:"):
            clean_href = href[7:] if href.lower().startswith("mailto:") else href
            if clean_href and clean_href.lower() not in txt.lower():
                a.replace_with(f"{txt} ({clean_href})" if txt else clean_href)
            else:
                a.replace_with(txt)
        else:
            a.replace_with(txt)
    return soup.get_text(separator="\n")


def deplaceholder_example_domains(text: str) -> str:
    """Map RFC-2606 .example placeholders to realistic domains without altering prose."""
    if not text or "example" not in text.lower():
        return text or ""
    t = EXAMPLE_SUB_STREAMVIBE.sub(r"\1.com", text)
    t = EXAMPLE_SUB_ALDERWICK.sub(r"\1.com", t)
    t = EXAMPLE_SUB_GENERIC.sub(r"\1-portal.com", t)
    t = EXAMPLE_BARE.sub("workspace-docs.com", t)
    return t


def clean_email_symmetric(
    subject: str | None,
    body: str | None,
    max_chars: int = 6000,
    fix_example_domains: bool = True,
) -> str:
    """Identical non-destructive normalization applied across all positive and negative corpora."""
    subj = unicodedata.normalize("NFKC", subject or "")
    subj = re.sub(r"(?i)^\s*subject:\s*", "", subj)
    subj = re.sub(r"\s+", " ", subj).strip()

    b = unicodedata.normalize("NFKC", body or "")
    b = b.replace("\x00", "")
    b = html_to_text_preserve_links(b)
    if fix_example_domains:
        subj = deplaceholder_example_domains(subj)
        b = deplaceholder_example_domains(b)
    b = b.replace("\r\n", "\n").replace("\r", "\n")
    b = re.sub(r"[ \t\f\v]+", " ", b)
    b = re.sub(r"(?m)^ +| +$", "", b)
    b = re.sub(r"\n{3,}", "\n\n", b).strip()
    full = f"Subject: {subj}\n\n{b}" if subj else f"Subject: (none)\n\n{b}"
    return full[:max_chars]


def has_http_url(text: str) -> bool:
    return bool(URL_RE.search(text or ""))


def extract_format_features(texts: list[str]) -> np.ndarray:
    """12-D surface/formatting feature vector for the Format-Only shortcut sanity check."""
    feats = np.zeros((len(texts), 12), dtype=np.float64)
    for i, t in enumerate(texts):
        n = max(1, len(t))
        lines = t.split("\n")
        n_lines = max(1, len(lines))
        upper = sum(1 for c in t if c.isupper())
        lower = sum(1 for c in t if c.islower())
        digits = sum(1 for c in t if c.isdigit())
        spaces = sum(1 for c in t if c.isspace())
        non_ascii = sum(1 for c in t if ord(c) >= 128)
        exclam = t.count("!")
        quest = t.count("?")
        commas = t.count(",")
        apost = t.count("'")
        hy = t.count("-")
        feats[i] = [
            np.log1p(len(t)),
            np.log1p(n_lines),
            len(t) / n_lines,
            upper / n,
            lower / n,
            digits / n,
            spaces / n,
            non_ascii / n,
            exclam / n,
            quest / n,
            commas / n,
            (apost + hy) / n,
        ]
    return feats

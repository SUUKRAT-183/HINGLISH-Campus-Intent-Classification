"""Small text helpers shared by the Stage-1 scripts (standard library only).

Design note: ingest-time cleaning is deliberately minimal (NFC + whitespace). Lowercasing,
punctuation/emoji handling, repeated-character collapse etc. belong to the *preprocessing*
pipeline (Stage 2), so the dataset keeps the text exactly as users wrote it. That matters for
the robustness study (casing/typo behaviour is something we want to measure, not erase).
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

# Devanagari letters + matras (U+0900-U+097F) minus danda/double-danda/digits handled separately.
DEV_RE = re.compile(r"[\u0900-\u0963\u0971-\u097F]+")
LAT_RE = re.compile(r"[A-Za-z]+")
WORD_RE = re.compile(r"[\u0900-\u0963\u0971-\u097F]+|[A-Za-z]+")

_DROP_CHARS = {"\u200b", "\ufeff"}  # zero-width space, BOM. ZWJ/ZWNJ are kept (meaningful in Devanagari).


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def clean_surface(text) -> str:
    """NFC, replace control chars with space, collapse whitespace, strip. Nothing else."""
    if text is None:
        return ""
    t = nfc(str(text))
    out = []
    for ch in t:
        if ch in _DROP_CHARS:
            continue
        if unicodedata.category(ch) in ("Cc", "Cf") and ch not in ("\u200c", "\u200d"):
            out.append(" ")
        else:
            out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _char_script(ch: str):
    o = ord(ch)
    if 0x0900 <= o <= 0x097F:
        if o in (0x0964, 0x0965) or 0x0966 <= o <= 0x096F:  # danda, double danda, Devanagari digits
            return None
        return "dev"
    if ch.isalpha():
        return "lat" if unicodedata.name(ch, "").startswith("LATIN") else "other"
    return None


def script_profile(text: str):
    """Return (script_type, has_other_script).

    script_type is one of devanagari / romanized / mixed_script / none (no letters at all).
    Rule (documented in the annotation guide): based on LETTERS only; digits, punctuation and
    emoji are ignored. 'romanized' = Latin letters only (this includes plain English).
    """
    dev = lat = other = 0
    for ch in text:
        s = _char_script(ch)
        if s == "dev":
            dev += 1
        elif s == "lat":
            lat += 1
        elif s == "other":
            other += 1
    if dev and lat:
        st = "mixed_script"
    elif dev:
        st = "devanagari"
    elif lat:
        st = "romanized"
    else:
        st = "none"
    return st, other > 0


def dedupe_key(text: str) -> str:
    """Key for EXACT-duplicate detection: NFC, casefold, punctuation removed, whitespace collapsed.
    (Near-duplicate clustering is a separate, Stage-2 step.)"""
    t = nfc(str(text)).casefold()
    t = re.sub(r"[^\w\u0900-\u0963\u0971-\u097F]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def stable_id(prefix: str, *parts: str, n: int = 8) -> str:
    """Deterministic short id: the same inputs always give the same id (safe to re-run scripts)."""
    h = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:n]
    return f"{prefix}{h}"


# ---- PII screening -----------------------------------------------------------
# Regexes can only catch the obvious (contact details / long ID numbers). They CANNOT catch
# names or other free-text identifiers, so a manual read-through is still required.
PII_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "url": re.compile(r"https?://|www\.", re.I),
    "phone": re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)"),
    "long_number": re.compile(r"(?<!\d)\d{7,}(?!\d)"),  # roll no., Aadhaar, account numbers
    "handle": re.compile(r"(?<!\w)@\w{3,}"),
}


def pii_hits(text: str) -> list[str]:
    return [name for name, rx in PII_PATTERNS.items() if rx.search(text)]

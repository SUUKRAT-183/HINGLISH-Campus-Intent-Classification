"""Hinglish lexicon: Devanagari <-> Roman forms, Romanized spelling variants, language tag.

File: data/lexicon/hinglish_lexicon.csv   columns: roman, devanagari, variants, lang
  roman       canonical Romanized spelling (lowercase)
  devanagari  one or more Devanagari spellings separated by '|' (first = preferred output)
  variants    other Romanized spellings of the SAME word, separated by '|'
  lang        hi (Hindi-origin) or en (English-origin loanword)

The same file is reused in Stage 2 as the Romanized spelling-variant normalisation map
(variant -> canonical), so the translit helper and the preprocessing stay consistent.

This is a STARTER lexicon (~300 entries) written for campus-helpdesk vocabulary. It is not
exhaustive: run `python src/translit.py gaps` to list the most frequent words in YOUR data that
are missing, then add them.

    python src/lexicon.py check      # prints size and any collisions
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from schema import DATA
from textutils import nfc

DEFAULT_PATH = DATA / "lexicon" / "hinglish_lexicon.csv"

# Romanized tokens that are genuinely ambiguous between a Hindi word and an English word.
# They are never auto-converted Roman->Devanagari (row is flagged for manual completion).
AMBIGUOUS_ROMAN = {"is", "do", "me", "us", "he", "main", "to", "so", "a", "i"}

# Common English function words, used ONLY to suggest mix_type (never for transliteration).
EN_FUNCTION = {
    "the", "is", "are", "was", "what", "when", "where", "which", "who", "how", "why", "can", "could",
    "do", "does", "will", "would", "should", "i", "my", "me", "we", "you", "your", "for", "of", "to",
    "in", "on", "at", "and", "or", "if", "there", "any", "this", "that", "about", "with", "from",
    "be", "have", "has", "need", "want", "get", "much", "many", "tell", "give", "after", "before",
}


class Lexicon:
    def __init__(self, path: Path | str = DEFAULT_PATH):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        self.dev2rom: dict[str, str] = {}
        self.rom2dev: dict[str, str] = {}
        self.dev_lang: dict[str, str] = {}
        self.rom_lang: dict[str, str] = {}
        self.forms_of: dict[str, list[str]] = {}
        self.collisions: list[tuple] = []
        self.ambiguous = set(AMBIGUOUS_ROMAN)
        self.n_entries = 0

        for _, r in df.iterrows():
            roman = r["roman"].strip().lower()
            if not roman:
                continue
            self.n_entries += 1
            devs = [nfc(x.strip()) for x in r["devanagari"].split("|") if x.strip()]
            variants = [x.strip().lower() for x in r["variants"].split("|") if x.strip()]
            lang = r["lang"].strip() or "hi"
            forms = [roman] + variants
            for d in devs:
                if d in self.dev2rom and self.dev2rom[d] != roman:
                    self.collisions.append(("devanagari", d, self.dev2rom[d], roman))
                else:
                    self.dev2rom[d] = roman
                    self.dev_lang[d] = lang
            for f in forms:
                if f in self.rom_lang and f in self.forms_of and self.forms_of[f][0] != roman:
                    self.collisions.append(("roman", f, self.forms_of[f][0], roman))
                    self.ambiguous.add(f)
                    continue
                if devs:
                    self.rom2dev[f] = devs[0]
                self.rom_lang[f] = lang
                self.forms_of[f] = forms

    # -- lookups -------------------------------------------------------------
    def lang_of(self, token: str):
        """'hi' / 'en' / None (unknown or ambiguous)."""
        if any("\u0900" <= c <= "\u097F" for c in token):
            return self.dev_lang.get(nfc(token))
        low = token.lower()
        if low in self.ambiguous:
            return None
        return self.rom_lang.get(low)

    def alternatives(self, low: str) -> list[str]:
        """Other Romanized spellings of the same word (for spelling-variant generation)."""
        return [f for f in self.forms_of.get(low, []) if f != low]

    def known(self, token: str) -> bool:
        if any("\u0900" <= c <= "\u097F" for c in token):
            return nfc(token) in self.dev2rom
        low = token.lower()
        return low in self.rom2dev and low not in self.ambiguous


def suggest_mix_type(text: str, lex: Lexicon) -> str:
    """HEURISTIC suggestion only; a human confirms. hindi / english / code_mixed / unknown."""
    from textutils import WORD_RE

    hi = en = 0
    for tok in WORD_RE.findall(text):
        lang = lex.lang_of(tok)
        if lang is None and tok.isascii() and tok.lower() in EN_FUNCTION:
            lang = "en"
        if lang == "hi":
            hi += 1
        elif lang == "en":
            en += 1
    if hi and en:
        return "code_mixed"
    if hi:
        return "hindi"
    if en:
        return "english"
    return "unknown"


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        lx = Lexicon()
        print(f"entries: {lx.n_entries} | devanagari forms: {len(lx.dev2rom)} | roman forms: {len(lx.rom2dev)}")
        print(f"ambiguous roman tokens (never auto-converted): {sorted(lx.ambiguous)}")
        if lx.collisions:
            print(f"COLLISIONS ({len(lx.collisions)}) - fix these in the CSV:")
            for c in lx.collisions:
                print("  ", c)
        else:
            print("no collisions")
    else:
        print(__doc__)

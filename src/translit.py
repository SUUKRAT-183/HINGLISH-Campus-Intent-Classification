#!/usr/bin/env python
"""Script-variant and spelling-variant helper. EVERYTHING it produces is synthetic and flagged.

Sub-commands
  generate           make auto variants of REVIEWED seeds (label + annotator filled)
  spotcheck-sheet    export a sample for YOU to verify by hand (partial rows: 100%)
  spotcheck-report   read your verdicts, compute error rates (Wilson 95% CI), write checked file
  gaps               list the most frequent words in your data that the lexicon does not know

Typical run order:
  python src/translit.py generate --input data/annotation/seeds_reviewed.csv --out data/interim/auto_variants.csv
  python src/translit.py spotcheck-sheet --variants data/interim/auto_variants.csv --out data/annotation/translit_spotcheck.csv
  ... you fill the `verdict` (ok / fix / drop) and `corrected_text` columns ...
  python src/translit.py spotcheck-report --sheet data/annotation/translit_spotcheck.csv \
        --variants data/interim/auto_variants.csv --out data/interim/auto_variants_checked.csv

Output conventions (all auto rows): is_synthetic=True, generation_method in {translit_auto, spellvar_auto},
translit_status in {lexicon, rule_based, partial_needs_manual, spellvar}, translit_checked starts 'unchecked'.

Honest limits:
  * Devanagari->Roman: whole-word lexicon lookup first; otherwise a rule-based fallback (schwa-deletion
    heuristic). Roman Hinglish spelling is not standardised, so output is ONE plausible spelling.
  * Roman->Devanagari: lexicon-only. Any unknown/ambiguous word is left as-is and the row is flagged
    `partial_needs_manual`; you must complete it by hand (it is never used as-is).
  * mixed_script rows and English-only rows are not converted.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from lexicon import Lexicon
from schema import SEED_METHODS, ALL_COLUMNS, DATA, RANDOM_SEED, RESULTS
from textutils import DEV_RE, LAT_RE, WORD_RE, clean_surface, dedupe_key, nfc, script_profile, stable_id

# ----------------------------------------------------------------------------- rule-based Devanagari -> Roman
_CONS = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
         "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
         "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
         "ष": "sh", "स": "s", "ह": "h"}
_NUKTA_MAP = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f"}
_VOW = {"अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri", "ए": "e", "ऐ": "ai",
        "ओ": "o", "औ": "au", "ऑ": "o"}
_MATRA = {"ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri", "े": "e", "ै": "ai",
          "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e"}
_VIRAMA, _NUKTA = "\u094d", "\u093c"


def rule_based_roman(word: str) -> str:
    """Heuristic Devanagari->Roman for words missing from the lexicon (always flagged rule_based)."""
    word = nfc(word)
    units, i, n = [], 0, len(word)
    while i < n:
        ch = word[i]
        if word.startswith("ज्ञ", i):
            c, i = "gy", i + 3
        elif ch in _CONS:
            c, i = _CONS[ch], i + 1
            if i < n and word[i] == _NUKTA:
                c, i = _NUKTA_MAP.get(ch, c), i + 1
        elif ch in _VOW:
            units.append({"c": "", "v": _VOW[ch], "schwa": False, "tail": ""})
            i += 1
            continue
        elif ch in ("ं", "ँ", "ः"):
            if units:
                units[-1]["tail"] += "h" if ch == "ः" else "n"
            i += 1
            continue
        else:
            i += 1
            continue
        u = {"c": c, "v": "", "schwa": False, "tail": ""}
        if i < n and word[i] == _VIRAMA:
            i += 1                                   # consonant without vowel (cluster)
        elif i < n and word[i] in _MATRA:
            u["v"], i = _MATRA[word[i]], i + 1
        else:
            u["v"], u["schwa"] = "a", True           # inherent vowel, may be deleted below
        units.append(u)
    # schwa deletion: final first, then medial (V C(a) C V -> V C C V)
    m = len(units)
    if m:
        last = units[-1]
        if last["schwa"] and m > 1:
            keep = units[-2]["v"] == "" and last["c"] in ("y", "r")      # satya, mitra
            if not keep:
                last["v"] = ""
        for j in range(1, m - 1):
            u = units[j]
            if u["schwa"] and units[j - 1]["v"] != "" and units[j + 1]["v"] != "":
                u["v"] = ""
    return "".join(u["c"] + u["v"] + u["tail"] for u in units)


# ----------------------------------------------------------------------------- phrase tables (dotted degrees)
_PH_R2D = [(re.compile(p, re.I), d) for p, d in [
    (r"\bb\.?\s?tech\b", "बी.टेक"), (r"\bm\.?\s?tech\b", "एम.टेक"), (r"\bb\.?\s?sc\b", "बी.एससी"),
    (r"\bm\.?\s?sc\b", "एम.एससी"), (r"\bb\.?\s?com\b", "बी.कॉम"), (r"\bm\.?\s?com\b", "एम.कॉम")]]
_PH_D2R = [(re.compile(p), r) for p, r in [
    (r"बी\.?\s?टेक", "B.Tech"), (r"एम\.?\s?टेक", "M.Tech"), (r"बी\.?\s?एससी", "B.Sc"),
    (r"एम\.?\s?एससी", "M.Sc"), (r"बी\.?\s?कॉम", "B.Com"), (r"एम\.?\s?कॉम", "M.Com")]]


def dev_to_roman(text: str, lex: Lexicon):
    """-> (roman_text, status, unknown_words). status: lexicon | rule_based."""
    text = nfc(text)
    for rx, rep in _PH_D2R:
        text = rx.sub(rep, text)
    unknown = []

    def repl(m):
        w = m.group()
        if w in lex.dev2rom:
            return lex.dev2rom[w]
        unknown.append(w)
        return rule_based_roman(w)

    out = DEV_RE.sub(repl, text)
    return out, ("rule_based" if unknown else "lexicon"), unknown


def _make_roman_to_dev(lex: Lexicon):
    """Bind a lexicon and return fn(text) -> (devanagari_text, status, unresolved_tokens).
    status: lexicon | partial_needs_manual (some token unknown/ambiguous and left as Latin)."""
    def fn(text: str):
        text = nfc(text)
        for rx, rep in _PH_R2D:
            text = rx.sub(rep, text)
        unresolved = []

        def repl(m):
            w = m.group()
            low = w.lower()
            if low in lex.ambiguous or low not in lex.rom2dev:
                unresolved.append(w)
                return w
            return lex.rom2dev[low]

        out = LAT_RE.sub(repl, text)
        return out, ("partial_needs_manual" if unresolved else "lexicon"), unresolved
    return fn


def _match_case(src: str, new: str) -> str:
    if src.isupper() and len(src) > 1:
        return new.upper()
    if src[:1].isupper():
        return new.capitalize()
    return new


def spelling_variant(text: str, lex: Lexicon, rng: random.Random):
    """Replace 1-2 words by another attested Romanized spelling. Returns new text or None."""
    toks = [(m.start(), m.end(), m.group()) for m in LAT_RE.finditer(text)
            if lex.alternatives(m.group().lower())]
    if not toks:
        return None
    chosen = rng.sample(toks, rng.randint(1, min(2, len(toks))))
    out = text
    for s, e, w in sorted(chosen, reverse=True):
        out = out[:s] + _match_case(w, rng.choice(lex.alternatives(w.lower()))) + out[e:]
    return out if out != text else None


# ----------------------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


# ----------------------------------------------------------------------------- sub-commands
def _read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def cmd_generate(a):
    lex = Lexicon(a.lexicon)
    r2d = _make_roman_to_dev(lex)
    df = _read(a.input)
    for col in ALL_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    if a.allow_unreviewed:
        # PROVISIONAL mode: label := author's intended label, annotator stays empty (not human-reviewed yet)
        df.loc[df["label"] == "", "label"] = df["label_intended"]
        eligible = df[(df["label"] != "") & (df["generation_method"].isin(SEED_METHODS))]
    else:
        eligible = df[(df["label"] != "") & (df["annotator"] != "") &
                      (df["generation_method"].isin(SEED_METHODS))]
    print(f"input rows: {len(df)} | reviewed seeds eligible: {len(eligible)} "
          f"| skipped (no label/annotator yet): {len(df) - len(eligible)}")
    rng = random.Random(a.seed)
    seen = set(df["text"].map(dedupe_key))
    today = dt.date.today().isoformat()
    rows, skipped = [], Counter()

    def emit(par, text, method, status):
        key = dedupe_key(text)
        if a.drop_partial and status == "partial_needs_manual":
            skipped["partial_dropped"] += 1
            return
        if not text or key in seen:
            skipped["duplicate_or_empty"] += 1
            return
        seen.add(key)
        sc, _ = script_profile(text)
        rows.append({**{c: par[c] for c in ALL_COLUMNS}, "text": text, "script_type": sc,
                     "row_id": stable_id("R", par["row_id"], method, key), "source": a.source_id,
                     "date": today, "is_synthetic": "True", "generation_method": method,
                     "translit_status": status, "translit_checked": "unchecked", "parent_row_id": par["row_id"]})

    for _, par in eligible.iterrows():
        par = par.to_dict()
        sc = par["script_type"]
        if "dev2rom" in a.directions and sc == "devanagari":
            out, status, _ = dev_to_roman(par["text"], lex)
            emit(par, out, "translit_auto", status)
        if "rom2dev" in a.directions and sc == "romanized" and par["mix_type"] != "english":
            out, status, _ = r2d(par["text"])
            if out != par["text"]:
                emit(par, out, "translit_auto", status)
            else:
                skipped["rom2dev_nothing_converted"] += 1
        if "spellvar" in a.directions and sc == "romanized":
            made = 0
            for _ in range(a.n_spellvar):
                v = spelling_variant(par["text"], lex, rng)
                if v is None:
                    skipped["spellvar_no_variant_available"] += 1
                    break
                before = len(rows)
                emit(par, v, "spellvar_auto", "spellvar")
                made += len(rows) - before
        if sc == "mixed_script":
            skipped["mixed_script_not_converted"] += 1

    out_df = pd.DataFrame(rows, columns=ALL_COLUMNS)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(a.out, index=False, encoding="utf-8")
    print(f"auto variants written: {len(out_df)} -> {a.out}")
    if len(out_df):
        print(out_df.groupby(["generation_method", "translit_status"]).size().to_string())
    print("skipped:", dict(skipped))
    print("ALL of these rows are is_synthetic=True and translit_checked='unchecked'. "
          "Run spotcheck-sheet next.")


def cmd_spotcheck_sheet(a):
    v = _read(a.variants)
    rng = random.Random(a.seed)
    parents = _read(a.parents).set_index("row_id")["text"].to_dict() if a.parents else {}
    picks = []
    for (m, s), g in v.groupby(["generation_method", "translit_status"]):
        if s == "partial_needs_manual":
            k = len(g)                                        # 100%: these cannot be used unedited
        else:
            frac = max(a.frac, 0.5) if s == "rule_based" else a.frac
            k = min(len(g), max(a.min_per_group, math.ceil(frac * len(g))))
        idx = rng.sample(list(g.index), k)
        picks.extend(idx)
        print(f"{m:14s} {s:21s} total={len(g):5d} sampled={k}")
    s = v.loc[sorted(picks)]
    sheet = pd.DataFrame({"row_id": s["row_id"], "parent_text": s["parent_row_id"].map(parents).fillna(""),
                          "auto_text": s["text"], "generation_method": s["generation_method"],
                          "translit_status": s["translit_status"], "verdict": "", "corrected_text": "", "note": ""})
    sheet.to_csv(a.out, index=False, encoding="utf-8")
    print(f"spot-check sheet: {len(sheet)} rows -> {a.out}\n"
          "Fill `verdict` = ok | fix | drop.  For fix: write the correct text in corrected_text. "
          "A row is 'fix' if the script/spelling is wrong OR unnatural enough that a real student would not write it; "
          "'drop' if the meaning/label no longer holds.")


def cmd_spotcheck_report(a):
    v = _read(a.variants)
    sh = _read(a.sheet)
    sh["verdict"] = sh["verdict"].str.strip().str.lower()
    bad = sh[~sh["verdict"].isin(["ok", "fix", "drop"])]
    if len(bad):
        sys.exit(f"ERROR: {len(bad)} sheet row(s) have no valid verdict (ok/fix/drop). First: {bad['row_id'].iloc[0]}")
    fixes = sh[sh["verdict"] == "fix"]
    if (fixes["corrected_text"].str.strip() == "").any():
        sys.exit("ERROR: some verdict=fix rows have an empty corrected_text")
    stats, warn = {}, []
    for (m, s), g in sh.groupby(["generation_method", "translit_status"]):
        n = len(g)
        k = int((g["verdict"] != "ok").sum())
        lo, hi = wilson(k, n)
        stats[f"{m}|{s}"] = dict(n_checked=n, n_ok=n - k, n_fix=int((g.verdict == 'fix').sum()),
                                 n_drop=int((g.verdict == 'drop').sum()), error_rate=k / n,
                                 wilson95_low=lo, wilson95_high=hi)
        if s != "partial_needs_manual" and k / n > a.max_error:
            warn.append(f"{m}|{s}: error rate {k / n:.0%} > {a.max_error:.0%} -> review EVERY row of this group")
    drop_ids = set(sh.loc[sh.verdict == "drop", "row_id"])
    fix_map = dict(zip(fixes["row_id"], fixes["corrected_text"].map(clean_surface)))
    ok_ids = set(sh.loc[sh.verdict == "ok", "row_id"])
    # partial rows that were never completed cannot be used
    partial_unfixed = set(v.loc[(v.translit_status == "partial_needs_manual") &
                                ~v.row_id.isin(fix_map) & ~v.row_id.isin(ok_ids), "row_id"])
    v = v[~v.row_id.isin(drop_ids | partial_unfixed)].copy()
    for i, r in v.iterrows():
        rid = r["row_id"]
        if rid in fix_map:
            v.at[i, "text"] = fix_map[rid]
            v.at[i, "script_type"] = script_profile(fix_map[rid])[0]
            v.at[i, "translit_checked"] = ("manual_completed" if r["translit_status"] == "partial_needs_manual"
                                           else "spot_corrected")
        elif rid in ok_ids:
            v.at[i, "translit_checked"] = "spot_ok"
    v.to_csv(a.out, index=False, encoding="utf-8")
    RESULTS.mkdir(exist_ok=True)
    summary = dict(by_group=stats, dropped=len(drop_ids), partial_never_completed=len(partial_unfixed),
                   rows_out=len(v), still_unchecked=int((v.translit_checked == "unchecked").sum()))
    Path(a.stats_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for w in warn:
        print("WARNING:", w)
    print(f"checked variants -> {a.out}\nstats -> {a.stats_out}")


def cmd_gaps(a):
    lex = Lexicon(a.lexicon)
    df = _read(a.input)
    cnt = Counter()
    for t in df["text"]:
        for tok in WORD_RE.findall(nfc(t)):
            if not lex.known(tok) and not (tok.lower() in lex.ambiguous):
                cnt[tok.lower() if tok.isascii() else tok] += 1
    top = cnt.most_common(a.top)
    pd.DataFrame(top, columns=["token", "count"]).to_csv(a.out, index=False, encoding="utf-8")
    print(f"{len(cnt)} distinct unknown tokens. Top {len(top)} (add the useful ones to the lexicon):")
    for t, c in top:
        print(f"  {c:4d}  {t}")
    print(f"-> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lexp = str(DATA / "lexicon" / "hinglish_lexicon.csv")

    g = sub.add_parser("generate")
    g.add_argument("--input", default=str(DATA / "annotation" / "seeds_reviewed.csv"))
    g.add_argument("--out", default=str(DATA / "interim" / "auto_variants.csv"))
    g.add_argument("--lexicon", default=lexp)
    g.add_argument("--directions", nargs="+", default=["dev2rom", "rom2dev", "spellvar"],
                   choices=["dev2rom", "rom2dev", "spellvar"])
    g.add_argument("--n-spellvar", type=int, default=1)
    g.add_argument("--source-id", default="SRC06")
    g.add_argument("--allow-unreviewed", action="store_true",
                   help="use label_intended as label for seeds not yet reviewed (provisional; annotator stays empty)")
    g.add_argument("--drop-partial", action="store_true",
                   help="discard Roman->Devanagari rows with unresolved tokens instead of keeping them for manual completion")
    g.add_argument("--seed", type=int, default=RANDOM_SEED)
    g.set_defaults(fn=cmd_generate)

    s = sub.add_parser("spotcheck-sheet")
    s.add_argument("--variants", default=str(DATA / "interim" / "auto_variants.csv"))
    s.add_argument("--parents", default=str(DATA / "annotation" / "seeds_reviewed.csv"),
                   help="file with the parent rows (to show the source text); optional")
    s.add_argument("--out", default=str(DATA / "annotation" / "translit_spotcheck.csv"))
    s.add_argument("--frac", type=float, default=0.2)
    s.add_argument("--min-per-group", type=int, default=30)
    s.add_argument("--seed", type=int, default=RANDOM_SEED)
    s.set_defaults(fn=cmd_spotcheck_sheet)

    r = sub.add_parser("spotcheck-report")
    r.add_argument("--sheet", default=str(DATA / "annotation" / "translit_spotcheck.csv"))
    r.add_argument("--variants", default=str(DATA / "interim" / "auto_variants.csv"))
    r.add_argument("--out", default=str(DATA / "interim" / "auto_variants_checked.csv"))
    r.add_argument("--stats-out", default=str(RESULTS / "translit_spotcheck.json"))
    r.add_argument("--max-error", type=float, default=0.10)
    r.set_defaults(fn=cmd_spotcheck_report)

    p = sub.add_parser("gaps")
    p.add_argument("--input", default=str(DATA / "interim" / "seeds_merged.csv"))
    p.add_argument("--lexicon", default=lexp)
    p.add_argument("--top", type=int, default=60)
    p.add_argument("--out", default=str(DATA / "interim" / "lexicon_gaps.csv"))
    p.set_defaults(fn=cmd_gaps)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

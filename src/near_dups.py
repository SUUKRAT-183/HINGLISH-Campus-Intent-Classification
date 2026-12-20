#!/usr/bin/env python
"""Near-duplicate screen for seeds (run before variants are generated).

Texts are mapped to a canonical Romanized token form (Devanagari -> Roman via the lexicon / rule-based
fallback, Roman spelling variants -> canonical spelling), then pairs are flagged when token-set Jaccard or
difflib ratio is high. Cross-script pairs (a Devanagari seed and its Roman twin) are caught this way too.

  python src/near_dups.py report                 # write data/interim/near_dup_pairs.csv
  python src/near_dups.py prune                  # drop one seed of each same-label pair -> seeds_pruned.csv
"""
import argparse, re, sys
from difflib import SequenceMatcher
from itertools import combinations
import pandas as pd
from lexicon import Lexicon
from schema import DATA
from textutils import WORD_RE, nfc
from translit import dev_to_roman

lex = Lexicon()

def canon_tokens(text):
    toks = []
    for t in WORD_RE.findall(nfc(text)):
        if re.match(r"[\u0900-\u097F]", t):
            r = lex.dev2rom.get(t) or dev_to_roman(t, lex)[0]
        else:
            low = t.lower()
            r = lex.forms_of[low][0] if low in lex.forms_of else low
        toks.append(r)
    return toks

def pairs(df, jac_thr, ratio_thr):
    toks = [canon_tokens(t) for t in df["text"]]
    sets = [set(t) for t in toks]
    out = []
    for i, j in combinations(range(len(df)), 2):
        a, b = sets[i], sets[j]
        if len(a) < 2 or len(b) < 2:
            if toks[i] != toks[j]:
                continue
        inter = len(a & b)
        if not inter:
            continue
        jac = inter / len(a | b)
        if jac < 0.5:
            continue
        ratio = SequenceMatcher(None, " ".join(toks[i]), " ".join(toks[j])).ratio()
        if jac >= jac_thr or ratio >= ratio_thr:
            out.append((i, j, round(jac, 2), round(ratio, 2)))
    return out, toks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["report", "prune"])
    ap.add_argument("--seeds", default=str(DATA / "interim" / "seeds_merged.csv"))
    ap.add_argument("--jac", type=float, default=0.6)      # candidate threshold for the report
    ap.add_argument("--ratio", type=float, default=0.82)
    a = ap.parse_args()
    df = pd.read_csv(a.seeds, dtype=str, keep_default_na=False).reset_index(drop=True)
    pr, toks = pairs(df, a.jac, a.ratio)
    rows = [dict(seed_a=df.seed_id[i], text_a=df.text[i], label_a=df.label_intended[i],
                 seed_b=df.seed_id[j], text_b=df.text[j], label_b=df.label_intended[j],
                 jaccard=jc, ratio=r, same_label=df.label_intended[i] == df.label_intended[j],
                 cross_script=df.script_type[i] != df.script_type[j]) for i, j, jc, r in pr]
    rep = pd.DataFrame(rows)
    rep.to_csv(DATA / "interim" / "near_dup_pairs.csv", index=False, encoding="utf-8")
    print(f"seeds: {len(df)} | flagged pairs: {len(rep)} | same-label: {int(rep.same_label.sum()) if len(rep) else 0} "
          f"| cross-label: {int((~rep.same_label).sum()) if len(rep) else 0} | cross-script: {int(rep.cross_script.sum()) if len(rep) else 0}")
    if a.cmd == "prune":
        drop = set()
        for i, j, jc, r in pr:
            if df.label_intended[i] != df.label_intended[j] or i in drop or j in drop:
                continue
            if df.script_type[i] != df.script_type[j]:
                # cross-script twin (same question in Devanagari and Roman): drop the Roman one, Devanagari is scarcer
                if r >= 0.82:
                    drop.add(i if df.script_type[i] == "romanized" else j)
            elif jc >= 0.75 or r >= 0.9:
                drop.add(j)                       # same script: keep the earlier-listed seed
        # cross-label pairs are NOT auto-dropped: they are label-conflict candidates for manual review
        kept = df.drop(index=sorted(drop))
        kept.to_csv(DATA / "interim" / "seeds_pruned.csv", index=False, encoding="utf-8")
        df.loc[sorted(drop), ["seed_id", "text", "label_intended"]].to_csv(
            DATA / "interim" / "near_dup_dropped.csv", index=False, encoding="utf-8")
        print(f"dropped {len(drop)} -> kept {len(kept)}  (interim/seeds_pruned.csv, near_dup_dropped.csv)")

if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Cap class sizes after near-duplicate pruning and fill the few mix_type values the lexicon heuristic could not.

  python src/finalize_seeds.py     # data/interim/seeds_pruned.csv -> data/interim/seeds_final.csv

Capping drops only Romanized, non-tricky, unflagged seeds, sampled with the fixed seed, so Devanagari share
and the hard cases are untouched. Every dropped seed is listed in data/interim/cap_dropped.csv.
"""
import random
import pandas as pd
from schema import DATA, LABELS, RANDOM_SEED

CAP = 165
# mix_type for tokens the lexicon does not know (author decision, recorded as mix_type_source=author)
MIX_OVERRIDE = {
    "good morning": "english", "suprabhat": "hindi", "राम राम": "hindi", "sat sri akal": "hindi",
    "जय हिंद": "hindi", "गुड मॉर्निंग": "english", "tumhe kisne banaya": "hindi", "एक चुटकुला सुनाओ": "hindi",
    "gaana gao": "hindi", "latest Bollywood songs": "english", "bitcoin price today": "english",
    "IRCTC password bhool gaya": "code_mixed", "best mobile under 20000": "english", "confuse hu": "code_mixed",
    "hmm": "english", "asap": "english", "test": "english", "testing 123": "english", "asdfgh": "english",
    "aaaa": "english", "admissin dates 2027": "english", "accommodation available?": "english",
    "packages?": "english", "plcement record 2026": "english",
    "शुभ संध्या": "hindi", "हैलो": "english", "सुनिए": "hindi",
}

def main():
    df = pd.read_csv(DATA / "interim" / "seeds_pruned.csv", dtype=str, keep_default_na=False)
    rng = random.Random(RANDOM_SEED)
    drop = []
    for l in LABELS:
        sub = df[df.label_intended == l]
        excess = len(sub) - CAP
        if excess > 0:
            pool = sub[(sub.script_type == "romanized") & (sub.tricky == "") & (sub.flag == "")].index.tolist()
            drop += rng.sample(pool, excess)
    df.loc[drop, ["seed_id", "text", "label_intended"]].to_csv(DATA / "interim" / "cap_dropped.csv", index=False, encoding="utf-8")
    df = df.drop(index=drop)
    m = df.mix_type == ""
    for i in df[m].index:
        t = df.at[i, "text"]
        if t in MIX_OVERRIDE:
            df.at[i, "mix_type"], df.at[i, "mix_type_source"] = MIX_OVERRIDE[t], "author"
    left = int((df.mix_type == "").sum())
    df.to_csv(DATA / "interim" / "seeds_final.csv", index=False, encoding="utf-8")
    print(f"dropped by cap: {len(drop)} | seeds kept: {len(df)} | mix_type still empty: {left}")
    print(df.label_intended.value_counts().to_dict())

if __name__ == "__main__":
    main()

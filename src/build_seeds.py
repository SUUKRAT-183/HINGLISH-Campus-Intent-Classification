#!/usr/bin/env python
"""Turn the compact seed drafts in seeds_src/<label>.txt into data/raw/seeds/seeds_llm.csv.

Line format:  text ## attrs   (T=tricky, M=multi_intent, A=ambiguous, U=uncertain;
for out_of_scope one subtype letter: g greeting, s smalltalk, c campus_other, o offtopic, v vague)
All rows: source SRC07 (LLM-drafted, synthetic), author "LLM".
"""
import csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FILES = {"admission": "admission", "fees": "fees", "hostel": "hostel", "exams": "exams",
         "placement": "placement", "scholarships": "scholarships", "out_of_scope": "oos"}
OOS = dict(g="greeting", s="smalltalk", c="campus_other", o="offtopic", v="vague")
DATE = "2026-12-20"

def main(out=ROOT / "data/raw/seeds/seeds_llm.csv"):
    rows = []
    for label, stem in FILES.items():
        for ln in (ROOT / "seeds_src" / f"{stem}.txt").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            text, _, attrs = ln.rpartition("##")
            attrs = attrs.strip()
            text = text.strip()
            sub = next((OOS[c] for c in attrs if c in OOS), "") if label == "out_of_scope" else ""
            flag = "multi_intent" if "M" in attrs else "ambiguous" if "A" in attrs else "uncertain" if "U" in attrs else ""
            rows.append(dict(text=text, label_intended=label, author="LLM", source_id="SRC07", date=DATE,
                             mix_type="", tricky="Y" if "T" in attrs else "", oos_subtype=sub, flag=flag, notes=""))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} drafted lines -> {out}")

if __name__ == "__main__":
    main()

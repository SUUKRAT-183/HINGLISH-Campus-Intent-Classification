#!/usr/bin/env python
"""Create annotation sheets.

  kappa-sheets   two BLIND sheets (annotator A and B) + a key, for the agreement study
  review         single review sheet of ALL seeds (label prefilled from author's intended label)

Examples
  # pilot (50 seeds, used to debug the guide; reported separately)
  python src/make_annotation_sheets.py kappa-sheets --stage pilot --n 50
  # main study (200 DISTINCT seeds, excludes pilot seeds)
  python src/make_annotation_sheets.py kappa-sheets --stage main --n 200 --exclude-authors F1a2b3,Fresp001
  # review sheet for all seeds
  python src/make_annotation_sheets.py review

Design choices
  * One row per seed (never several paraphrases of one seed) so agreement is not inflated by near-copies.
  * Stratified by the AUTHOR-INTENDED label (~n/7 per class), so rare classes are covered. Because of that the
    sample is class-balanced, which differs from the natural distribution - state this in the report.
  * >=15% of each class quota comes from rows the author marked `tricky=y` (if available) so the sample
    contains hard boundary cases and kappa is not trivially high.
  * Annotator sheets contain NO intended label and are shuffled differently for A and B.
  * Fixed seed -> reproducible sample.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import pandas as pd

from schema import SEED_METHODS, DATA, LABELS, RANDOM_SEED


def alloc_quota(n: int, avail: dict, rng: random.Random) -> dict:
    base = {l: n // len(LABELS) for l in LABELS}
    for l in rng.sample(LABELS, n - sum(base.values())):
        base[l] += 1
    quota = {l: min(base[l], avail[l]) for l in LABELS}
    deficit = n - sum(quota.values())
    while deficit > 0:
        open_ = [l for l in LABELS if quota[l] < avail[l]]
        if not open_:
            break
        for l in open_:
            if deficit == 0:
                break
            quota[l] += 1
            deficit -= 1
    return quota


def cmd_kappa_sheets(a):
    rng = random.Random(a.seed)
    df = pd.read_csv(a.seeds, dtype=str, keep_default_na=False)
    df = df[df["generation_method"].isin(SEED_METHODS)]
    excluded = set()
    if a.stage == "main":
        pk = DATA / "annotation" / "kappa_pilot_key.csv"
        if pk.exists():
            excluded |= set(pd.read_csv(pk, dtype=str)["seed_id"])
            print(f"excluding {len(excluded)} pilot seeds")
    if a.exclude_authors:
        bad = set(a.exclude_authors.split(","))
        df = df[~df["author"].isin(bad)]
    df = df[~df["seed_id"].isin(excluded)].drop_duplicates("seed_id")
    avail = {l: int((df["label_intended"] == l).sum()) for l in LABELS}
    quota = alloc_quota(a.n, avail, rng)
    if sum(quota.values()) < a.n:
        print(f"WARNING: only {sum(quota.values())} eligible seeds, fewer than requested {a.n}")
    chosen = []
    for l in LABELS:
        pool = df[df["label_intended"] == l]
        tricky = list(pool[pool["tricky"] == "y"].index)
        n_tr = min(len(tricky), math.ceil(0.15 * quota[l]))
        pick = rng.sample(tricky, n_tr)
        rest = [i for i in pool.index if i not in pick]
        pick += rng.sample(rest, quota[l] - n_tr)
        chosen += pick
    sample = df.loc[chosen].sample(frac=1, random_state=a.seed).reset_index(drop=True)
    sample["item_id"] = [f"K{a.stage[0].upper()}{i + 1:04d}" for i in range(len(sample))]

    outdir = DATA / "annotation"
    outdir.mkdir(parents=True, exist_ok=True)
    key_cols = ["item_id", "seed_id", "row_id", "label_intended", "author", "script_type", "mix_type", "tricky"]
    sample[key_cols].to_csv(outdir / f"kappa_{a.stage}_key.csv", index=False, encoding="utf-8")
    for who, rs in (("A", a.seed + 1), ("B", a.seed + 2)):
        sh = sample[["item_id", "text"]].sample(frac=1, random_state=rs).copy()
        sh["label"], sh["flag"], sh["note"] = "", "", ""
        sh.to_csv(outdir / f"kappa_{a.stage}_sheet_{who}.csv", index=False, encoding="utf-8")
    print(f"stage={a.stage}: {len(sample)} items | quota per class: {quota}")
    print("script_type in sample:", sample["script_type"].value_counts().to_dict())
    print("tricky rows in sample:", int((sample["tricky"] == "y").sum()))
    print(f"files in {outdir}: kappa_{a.stage}_sheet_A.csv, _sheet_B.csv, _key.csv")
    print("Annotators: fill `label` (one of the 7), optional `flag` (multi_intent|ambiguous|uncertain), `note`. "
          "Do NOT open the key file and do NOT discuss items until both sheets are finished.")


def cmd_review(a):
    out = Path(a.out)
    if out.exists() and not a.force:
        sys.exit(f"{out} already exists (it may contain your review work). Use --force to overwrite.")
    df = pd.read_csv(a.seeds, dtype=str, keep_default_na=False)
    df["label"] = df["label_intended"]   # prefilled; reviewer corrects and sets `annotator`
    df["annotator"] = ""                 # empty = NOT reviewed yet
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"review sheet: {len(df)} rows -> {out}")
    print("Reviewer: check `label` against the guide, correct `mix_type` (set mix_type_source=human), set `flag` if needed, "
          "then put your code (A or B) in `annotator`. Rows with empty `annotator` are treated as unreviewed.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kappa-sheets")
    k.add_argument("--stage", choices=["pilot", "main"], required=True)
    k.add_argument("--n", type=int, required=True)
    k.add_argument("--seeds", default=str(DATA / "interim" / "seeds_merged.csv"))
    k.add_argument("--exclude-authors", default="", help="comma-separated author codes (e.g. the annotators' own)")
    k.add_argument("--seed", type=int, default=RANDOM_SEED)
    k.set_defaults(fn=cmd_kappa_sheets)
    r = sub.add_parser("review")
    r.add_argument("--seeds", default=str(DATA / "interim" / "seeds_merged.csv"))
    r.add_argument("--out", default=str(DATA / "annotation" / "seeds_reviewed.csv"))
    r.add_argument("--force", action="store_true")
    r.set_defaults(fn=cmd_review)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

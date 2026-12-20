#!/usr/bin/env python
"""Validate a dataset CSV against the schema. Exit code 1 if any ERROR is found.

  python src/validate_dataset.py data/interim/seeds_merged.csv            # intermediate file (labels may be empty)
  python src/validate_dataset.py data/processed/dataset.csv --final       # strict: labels/annotator/mix_type required

Checks: required columns, empty/whitespace text, controlled vocabularies, script_type == recomputed script,
ISO date, is_synthetic vs generation_method, auto rows unchecked/flagged, unique row_id, source present in
source_log.csv, PII patterns, seed groups label-pure (needed for grouped splitting), identical text with different
labels, exact duplicates across seed groups, rare classes.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

import pandas as pd

from schema import (ANNOTATOR_IDS, AUTO_METHODS, CORE_COLUMNS, DATA, FLAGS, GENERATION_METHODS, LABELS,
                    MIN_ROWS_PER_CLASS_WARN, MIX_TYPES, OOS_SUBTYPES, SCRIPT_TYPES, TRANSLIT_CHECKED)
from textutils import dedupe_key, pii_hits, script_profile

ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def validate(df: pd.DataFrame, source_ids: set | None = None, final: bool = False):
    issues = []

    def add(sev, check, n, detail=""):
        if n:
            issues.append((sev, check, int(n), detail))

    missing_cols = [c for c in CORE_COLUMNS if c not in df.columns]
    if missing_cols:
        return [("ERROR", "missing_columns", len(missing_cols), str(missing_cols))]
    df = df.fillna("").astype(str)
    g = lambda c, default="": df[c] if c in df.columns else pd.Series([default] * len(df), index=df.index)

    txt = df["text"]
    add("ERROR", "empty_or_whitespace_text", (txt.str.strip() == "").sum())
    lab = df["label"]
    if final:
        add("ERROR", "label_empty", (lab == "").sum())
        add("ERROR", "annotator_empty_or_invalid", (~df["annotator"].isin(ANNOTATOR_IDS)).sum(), f"allowed {sorted(ANNOTATOR_IDS)}")
        add("ERROR", "mix_type_empty", (df["mix_type"] == "").sum())
    add("ERROR", "label_not_in_vocab", ((lab != "") & ~lab.isin(LABELS)).sum())
    add("ERROR", "script_type_not_in_vocab", (~df["script_type"].isin(SCRIPT_TYPES)).sum())
    add("ERROR", "mix_type_not_in_vocab", ((df["mix_type"] != "") & ~df["mix_type"].isin(MIX_TYPES)).sum())
    add("ERROR", "seed_id_empty", (df["seed_id"] == "").sum())
    add("ERROR", "source_empty", (df["source"] == "").sum())
    if source_ids is not None:
        add("ERROR", "source_not_in_source_log", (~df["source"].isin(source_ids)).sum(),
            f"known: {sorted(source_ids)}")
    bad_date = ~df["date"].map(lambda d: bool(ISO.match(d)) and _valid_date(d))
    add("ERROR", "date_not_iso", bad_date.sum())
    add("ERROR", "is_synthetic_not_bool", (~df["is_synthetic"].isin(["True", "False"])).sum())

    # script_type must equal the script recomputed from the text
    recomputed = txt.map(lambda t: script_profile(t)[0])
    add("ERROR", "script_type_mismatch", (recomputed != df["script_type"]).sum())

    gm = g("generation_method")
    if (gm != "").any():
        add("ERROR", "generation_method_not_in_vocab", ((gm != "") & ~gm.isin(GENERATION_METHODS)).sum())
        add("ERROR", "auto_row_not_marked_synthetic", (gm.isin(AUTO_METHODS) & (df["is_synthetic"] != "True")).sum())
        tc = g("translit_checked")
        add("ERROR", "translit_checked_not_in_vocab", ((tc != "") & ~tc.isin(TRANSLIT_CHECKED)).sum())
        add("ERROR", "auto_row_without_check_status", (gm.isin(AUTO_METHODS) & ~tc.isin(TRANSLIT_CHECKED[1:])).sum())
        add("WARN", "auto_rows_still_unchecked", (gm.isin(AUTO_METHODS) & (tc == "unchecked")).sum(),
            "report this share; only sampled rows were verified")
        add("ERROR", "partial_translit_never_completed",
            ((g("translit_status") == "partial_needs_manual") & (tc == "unchecked")).sum())
    add("ERROR", "flag_not_in_vocab", ((g("flag") != "") & ~g("flag").isin(FLAGS)).sum())
    add("ERROR", "oos_subtype_not_in_vocab", ((g("oos_subtype") != "") & ~g("oos_subtype").isin(OOS_SUBTYPES)).sum())
    if "row_id" in df.columns:
        add("ERROR", "row_id_not_unique", df["row_id"].duplicated().sum())

    pii = txt.map(lambda t: bool(pii_hits(t)))
    add("ERROR", "possible_PII_in_text", pii.sum(), "run merge_sources.py / redact raw file")

    labelled = df[lab != ""].copy()
    if len(labelled):
        nun = labelled.groupby("seed_id")["label"].nunique()
        add("ERROR", "seed_group_has_multiple_labels", (nun > 1).sum(),
            f"e.g. {list(nun[nun > 1].index[:3])} (groups must be label-pure for grouped splitting)")
        labelled["_k"] = labelled["text"].map(dedupe_key)
        kn = labelled.groupby("_k")["label"].nunique()
        add("ERROR", "identical_text_different_labels", (kn > 1).sum(), f"e.g. {list(kn[kn > 1].index[:3])}")
        sg = labelled.groupby("_k")["seed_id"].nunique()
        add("WARN", "same_text_in_multiple_seed_groups", (sg > 1).sum(), "will be merged by near-duplicate grouping (Stage 2)")
        counts = labelled["label"].value_counts()
        for l in LABELS:
            if counts.get(l, 0) < MIN_ROWS_PER_CLASS_WARN:
                add("WARN", f"rare_class:{l}", 1, f"{counts.get(l, 0)} rows (< {MIN_ROWS_PER_CLASS_WARN})")
    return issues


def _valid_date(s):
    try:
        dt.date.fromisoformat(s)
        return True
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--source-log", default=str(DATA / "raw" / "source_log.csv"))
    args = ap.parse_args()
    df = pd.read_csv(args.path, dtype=str, keep_default_na=False)
    src = None
    if Path(args.source_log).exists():
        sl = pd.read_csv(args.source_log, dtype=str, keep_default_na=False)
        src = set(sl["source_id"])
    issues = validate(df, src, args.final)
    print(f"file: {args.path} | rows: {len(df)} | seeds: {df['seed_id'].nunique() if 'seed_id' in df else 'NA'}")
    for col in ("label", "script_type", "mix_type", "is_synthetic"):
        if col in df:
            print(f"  {col}: {df[col].replace('', 'EMPTY').value_counts().to_dict()}")
    n_err = sum(1 for i in issues if i[0] == "ERROR")
    for sev, check, n, detail in sorted(issues):
        print(f"[{sev}] {check}: {n} {detail}")
    print(f"\n{n_err} error type(s), {len(issues) - n_err} warning type(s)")
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()

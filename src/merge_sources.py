#!/usr/bin/env python
"""Merge hand-written seed sheets and the Google Form export into one schema-conformant file.

Inputs (never modified):
  data/raw/seeds/*.csv          hand-written seeds (see data/raw/seeds/seeds_template.csv)
  data/raw/form_responses.csv   Google Form export (header names are parsed, see docs/collection_plan.md)

Outputs:
  data/interim/seeds_merged.csv   kept seeds (label is EMPTY: labels are assigned in the annotation step)
  data/interim/dropped_rows.csv   every rejected record with a reason (nothing is silently discarded)
  data/interim/pii_review.csv     records that look like they contain personal data (LOCAL ONLY, never submit)
  data/interim/merge_report.json  counts for the report

Usage:
  python src/merge_sources.py                       # defaults
  python src/merge_sources.py --dayfirst            # if your Form timestamps are DD/MM/YYYY
  python src/merge_sources.py --default-date 2026-12-20   # for seed rows with an empty date column

What it does NOT do: it does not label, lowercase, strip punctuation or near-dedupe (see Stage 2).
It does: NFC + whitespace cleaning, exact-duplicate removal, script_type from Unicode,
mix_type suggestion from the lexicon (a HUMAN confirms), PII screening, consent check.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from lexicon import Lexicon, suggest_mix_type
from schema import ALL_COLUMNS, DATA, FLAGS, LABELS, MIX_TYPES, OOS_SUBTYPES
from textutils import clean_surface, dedupe_key, pii_hits, script_profile, stable_id

FORM_Q = re.compile(r"^\s*\[(" + "|".join(LABELS) + r")-(\d+)\]")
SEED_REQUIRED = {"text", "label_intended", "author", "source_id"}


def parse_date(value: str, dayfirst: bool = False):
    """Return ISO date string or None. Tolerates Google's 'GMT+5:30' suffix."""
    v = re.sub(r"\s*(GMT|UTC)\s*[+-]\d{1,2}(:\d{2})?\s*$", "", str(value).strip())
    if not v:
        return None
    ts = pd.to_datetime(v, errors="coerce", dayfirst=dayfirst)
    return None if pd.isna(ts) else ts.date().isoformat()


def collect_seed_records(seeds_dir: Path) -> list[dict]:
    recs = []
    for p in sorted(seeds_dir.glob("*.csv")):
        if "template" in p.name.lower() or p.name.startswith("_"):
            continue
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        missing = SEED_REQUIRED - set(df.columns)
        if missing:
            sys.exit(f"ERROR: {p.name} is missing columns {sorted(missing)}")
        for i, r in df.iterrows():
            recs.append(dict(
                text_raw=r["text"], label_intended=r["label_intended"].strip().lower(),
                author=r["author"].strip(), source_id=r["source_id"].strip(),
                date_raw=r.get("date", ""), mix_hint=r.get("mix_type", "").strip().lower(),
                tricky="y" if r.get("tricky", "").strip().lower() in ("y", "yes", "1", "true") else "",
                oos_subtype=r.get("oos_subtype", "").strip().lower(), flag=r.get("flag", "").strip().lower(),
                generation_method=("llm_drafted_seed" if r["source_id"].strip() == "SRC07" else "manual_seed"),
                ref=f"{p.name}:{i + 2}"))  # +2 = spreadsheet row number
    return recs


def collect_form_records(path: Path, source_id: str, consent_prefix: str) -> list[dict]:
    if not path.exists():
        print(f"note: {path} not found - skipping Google Form source")
        return []
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = list(df.columns)
    consent_cols = [c for c in cols if c.strip().lower().startswith("[consent]")]
    code_cols = [c for c in cols if c.strip().lower().startswith("[code]")]
    ts_cols = [c for c in cols if c.strip().lower() == "timestamp"]
    qcols = [c for c in cols if FORM_Q.match(c)]
    if not consent_cols or not ts_cols or not qcols:
        sys.exit("ERROR: form export must contain 'Timestamp', a '[consent]...' column and '[label-N]...' columns "
                 "(see docs/collection_plan.md, section Google Form).")
    recs = []
    for i, r in df.iterrows():
        consented = r[consent_cols[0]].strip().lower().startswith(consent_prefix.lower())
        code = r[code_cols[0]].strip().lower() if code_cols else ""
        author = stable_id("F", code, n=6) if code else f"Fresp{i + 1:03d}"
        for c in qcols:
            val = r[c]
            if not str(val).strip():
                continue
            lab = FORM_Q.match(c).group(1)
            recs.append(dict(
                text_raw=val if consented else "", label_intended=lab, author=author, source_id=source_id,
                date_raw=r[ts_cols[0]], mix_hint="", tricky="", oos_subtype="", flag="",
                generation_method="form_contribution", ref=f"{path.name}:{i + 2}:{c.strip()[:18]}",
                no_consent=not consented))
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds-dir", default=str(DATA / "raw" / "seeds"))
    ap.add_argument("--form", default=str(DATA / "raw" / "form_responses.csv"))
    ap.add_argument("--form-source-id", default="SRC03")
    ap.add_argument("--consent-prefix", default="i agree")
    ap.add_argument("--lexicon", default=str(DATA / "lexicon" / "hinglish_lexicon.csv"))
    ap.add_argument("--out", default=str(DATA / "interim" / "seeds_merged.csv"))
    ap.add_argument("--dropped", default=str(DATA / "interim" / "dropped_rows.csv"))
    ap.add_argument("--pii-review", default=str(DATA / "interim" / "pii_review.csv"))
    ap.add_argument("--report", default=str(DATA / "interim" / "merge_report.json"))
    ap.add_argument("--default-date", default="", help="ISO date for seed rows whose date cell is empty")
    ap.add_argument("--dayfirst", action="store_true", help="parse Form timestamps as DD/MM/YYYY")
    ap.add_argument("--max-chars", type=int, default=300)
    args = ap.parse_args()

    lex = Lexicon(args.lexicon)
    records = collect_seed_records(Path(args.seeds_dir)) + \
        collect_form_records(Path(args.form), args.form_source_id, args.consent_prefix)
    if not records:
        sys.exit("No input records found (put seed CSVs in data/raw/seeds/ and/or the Form export in data/raw/).")

    kept, dropped, pii_rows = [], [], []
    seen: dict[str, str] = {}          # dedupe_key -> seed_id of the kept copy
    date_examples = []

    for rec in records:
        text = clean_surface(rec["text_raw"])
        reason, detail = None, ""
        script = "none"
        if rec.get("no_consent"):
            reason = "no_consent"
        elif not text:
            reason = "empty_text"
        elif rec["label_intended"] not in LABELS:
            reason, detail = "bad_label", rec["label_intended"]
        elif len(text) > args.max_chars:
            reason = "too_long"
        else:
            script, other = script_profile(text)
            if other:
                reason = "unexpected_script"
            elif script == "none":
                reason = "no_letters"
        date_iso = None
        if reason is None:
            date_iso = parse_date(rec["date_raw"], args.dayfirst) or args.default_date or None
            if date_iso is None:
                reason = "missing_date"
            elif len(date_examples) < 3 and rec["generation_method"] == "form_contribution":
                date_examples.append((rec["date_raw"], date_iso))
        if reason is None:
            hits = pii_hits(text)
            if hits:
                reason, detail = "pii_suspected", ",".join(hits)
                pii_rows.append(dict(ref=rec["ref"], source_id=rec["source_id"], patterns=detail, text=text))
        key = dedupe_key(text) if reason is None else ""
        if reason is None and key in seen:
            reason, detail = "exact_duplicate", f"duplicate_of={seen[key]}"
        if reason is not None:
            withheld = reason in ("pii_suspected", "no_consent")
            dropped.append(dict(ref=rec["ref"], source_id=rec["source_id"], author=rec["author"],
                                label_intended=rec["label_intended"], reason=reason, detail=detail,
                                text="[withheld]" if withheld else text))
            continue

        seed_id = stable_id("S", rec["source_id"], key)
        seen[key] = seed_id
        suggestion = suggest_mix_type(text, lex)
        if rec["mix_hint"] in MIX_TYPES:
            mix, mix_src = rec["mix_hint"], "author"
        elif suggestion in MIX_TYPES:
            mix, mix_src = suggestion, "heuristic"
        else:
            mix, mix_src = "", ""
        lab = rec["label_intended"]
        kept.append(dict(
            text=text, label="", script_type=script, mix_type=mix, seed_id=seed_id, source=rec["source_id"],
            annotator="", date=date_iso, is_synthetic="False",
            row_id=stable_id("R", seed_id, rec["generation_method"]),
            generation_method=rec["generation_method"], translit_status="", translit_checked="not_applicable",
            parent_row_id="", label_intended=lab,
            flag=rec["flag"] if rec["flag"] in FLAGS else "",
            oos_subtype=rec["oos_subtype"] if (lab == "out_of_scope" and rec["oos_subtype"] in OOS_SUBTYPES) else "",
            mix_type_source=mix_src, tricky=rec["tricky"], author=rec["author"], seed_source=rec["source_id"]))

    out_df = pd.DataFrame(kept, columns=ALL_COLUMNS)
    for p in (args.out, args.dropped, args.pii_review, args.report):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False, encoding="utf-8")
    pd.DataFrame(dropped).to_csv(args.dropped, index=False, encoding="utf-8")
    if pii_rows:
        pd.DataFrame(pii_rows).to_csv(args.pii_review, index=False, encoding="utf-8")

    report = dict(
        generated_on=dt.date.today().isoformat(),
        n_input_records=len(records), n_kept=len(out_df), n_dropped=len(dropped),
        dropped_by_reason=dict(Counter(d["reason"] for d in dropped)),
        kept_by_source=dict(Counter(out_df["source"])),
        kept_by_label_intended=dict(Counter(out_df["label_intended"])),
        kept_by_script_type=dict(Counter(out_df["script_type"])),
        kept_by_mix_type=dict(Counter(out_df["mix_type"].replace("", "UNSET"))),
        mix_type_from_heuristic=int((out_df["mix_type_source"] == "heuristic").sum()),
        pii_suspected=len(pii_rows),
    )
    Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("== merge summary ==")
    print(f"input records : {report['n_input_records']}")
    print(f"kept seeds    : {report['n_kept']}")
    print(f"dropped       : {report['n_dropped']}  {report['dropped_by_reason']}")
    print(f"by label (intended): {report['kept_by_label_intended']}")
    print(f"by script_type     : {report['kept_by_script_type']}")
    print(f"by mix_type        : {report['kept_by_mix_type']}")
    if date_examples:
        print("Form timestamp parsing (CHECK day/month order!):")
        for raw, iso in date_examples:
            print(f"   {raw!r} -> {iso}")
    if pii_rows:
        print(f"\n!! {len(pii_rows)} record(s) look like personal data -> {args.pii_review} (local only).")
        print("   Redact them IN THE RAW FILE (replace with [REDACTED]), update the manifest, and re-run.")
    print(f"\nwritten: {args.out}\n         {args.dropped}\n         {args.report}")


if __name__ == "__main__":
    main()

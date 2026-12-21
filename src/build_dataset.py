#!/usr/bin/env python
"""Combine reviewed seeds and auto variants into data/processed/dataset.csv (+ a one-page stats json).

  python src/build_dataset.py [--variants data/interim/auto_variants_checked.csv]

Seeds that have no `annotator` yet are kept with label := label_intended and annotator empty
(PROVISIONAL). `validate_dataset.py --final` fails until every row has a human annotator code, on purpose.
"""
import argparse, json
import pandas as pd
from schema import ALL_COLUMNS, DATA, RESULTS, SEED_METHODS

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=str(DATA / "annotation" / "seeds_reviewed.csv"))
    ap.add_argument("--variants", default=str(DATA / "interim" / "auto_variants.csv"))
    ap.add_argument("--out", default=str(DATA / "processed" / "dataset.csv"))
    a = ap.parse_args()
    s = pd.read_csv(a.seeds, dtype=str, keep_default_na=False)
    s.loc[s["label"] == "", "label"] = s["label_intended"]
    v = pd.read_csv(a.variants, dtype=str, keep_default_na=False)
    # Propagate any human-reviewed seed label/oos_subtype/flag to child variants so seed groups stay label-pure
    s_idx = s.set_index("row_id")
    matched = v["parent_row_id"].isin(s_idx.index)
    for col in ("label", "oos_subtype", "flag"):
        v.loc[matched, col] = v.loc[matched, "parent_row_id"].map(s_idx[col])
    df = pd.concat([s[ALL_COLUMNS], v[ALL_COLUMNS]], ignore_index=True)
    df.to_csv(a.out, index=False, encoding="utf-8")
    is_var = df["parent_row_id"] != ""
    st = dict(rows=len(df), seed_groups=int(df.seed_id.nunique()), seed_rows=int((~is_var).sum()),
              variant_rows=int(is_var.sum()), variant_share=round(float(is_var.mean()), 4),
              rows_per_seed=round(len(df) / df.seed_id.nunique(), 2),
              unreviewed_seed_rows=int(((~is_var) & (df.annotator == "")).sum()),
              by_label_rows=df.label.value_counts().to_dict(),
              by_label_seeds=df[~is_var].label.value_counts().to_dict(),
              by_script_type_rows=df.script_type.value_counts().to_dict(),
              by_script_type_seeds=df[~is_var].script_type.value_counts().to_dict(),
              by_generation_method=df.generation_method.value_counts().to_dict(),
              by_seed_source=df.seed_source.value_counts().to_dict(),
              tricky_seeds=int((df[~is_var].tricky == "Y").sum()) + int((df[~is_var].tricky == "y").sum()),
              flagged_seeds=df[~is_var].flag.replace("", "none").value_counts().to_dict())
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "dataset_stats.json").write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(st, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()

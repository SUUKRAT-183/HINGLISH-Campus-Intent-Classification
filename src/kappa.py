#!/usr/bin/env python
"""Inter-annotator agreement (Cohen's kappa) and adjudication.

  compute  read both filled sheets + key -> kappa, observed agreement, bootstrap 95% CI, confusion matrix,
           per-annotator agreement with the author-intended label, and a disagreements file to adjudicate
  apply    after you fill `adjudicated_label` in the disagreements file, write the final labels into
           seeds_reviewed.csv (annotator = 'A+B')

  python src/kappa.py compute --stage pilot
  python src/kappa.py compute --stage main
  python src/kappa.py apply   --stage main

Kappa is UNWEIGHTED (nominal labels), computed BEFORE adjudication. Reported numbers come only from this
script's output; nothing is hard-coded. NumPy only (no sklearn needed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from schema import DATA, FLAGS, LABELS, RANDOM_SEED, RESULTS

IDX = {l: i for i, l in enumerate(LABELS)}


def confusion(a_idx: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
    cm = np.zeros((len(LABELS), len(LABELS)), dtype=float)
    np.add.at(cm, (a_idx, b_idx), 1)
    return cm


def kappa_from_cm(cm: np.ndarray):
    n = cm.sum()
    po = np.trace(cm) / n
    pe = float(cm.sum(1) @ cm.sum(0)) / n ** 2
    if np.isclose(pe, 1.0):
        return float("nan"), po
    return (po - pe) / (1 - pe), po


def bootstrap_ci(a_idx, b_idx, n_boot=2000, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    n = len(a_idx)
    ks = []
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        k, _ = kappa_from_cm(confusion(a_idx[s], b_idx[s]))
        if not np.isnan(k):
            ks.append(k)
    return (float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))) if ks else (float("nan"),) * 2


def landis_koch(k: float) -> str:
    """Landis & Koch (1977) verbal labels - a rough convention, not a significance test."""
    if np.isnan(k):
        return "undefined"
    if k < 0:
        return "poor"
    for hi, name in [(0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")]:
        if k < hi:
            return name
    return "almost perfect"


def _load_sheet(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["label"] = df["label"].str.strip().str.lower()
    df["flag"] = df["flag"].str.strip().str.lower()
    bad = df[~df["label"].isin(LABELS)]
    if len(bad):
        sys.exit(f"ERROR: {path.name}: {len(bad)} row(s) with empty/invalid label, first item_id={bad['item_id'].iloc[0]!r}. "
                 f"Allowed: {LABELS}")
    badf = df[(df["flag"] != "") & ~df["flag"].isin(FLAGS)]
    if len(badf):
        sys.exit(f"ERROR: {path.name}: invalid flag {badf['flag'].iloc[0]!r}; allowed {FLAGS} or empty")
    return df.set_index("item_id")


def cmd_compute(a):
    ad = DATA / "annotation"
    A = _load_sheet(Path(a.a or ad / f"kappa_{a.stage}_sheet_A.csv"))
    B = _load_sheet(Path(a.b or ad / f"kappa_{a.stage}_sheet_B.csv"))
    key = pd.read_csv(ad / f"kappa_{a.stage}_key.csv", dtype=str, keep_default_na=False).set_index("item_id")
    if set(A.index) != set(B.index) or set(A.index) != set(key.index):
        sys.exit("ERROR: item_ids differ between sheet A, sheet B and the key")
    ids = sorted(A.index)
    a_lab, b_lab = A.loc[ids, "label"], B.loc[ids, "label"]
    auth = key.loc[ids, "label_intended"]
    ai, bi, ci = (np.array([IDX[x] for x in s]) for s in (a_lab, b_lab, auth))
    cm = confusion(ai, bi)
    k, po = kappa_from_cm(cm)
    lo, hi = bootstrap_ci(ai, bi)
    ka, poa = kappa_from_cm(confusion(ai, ci))
    kb, pob = kappa_from_cm(confusion(bi, ci))
    per_class = {l: dict(n_A=int(cm[i].sum()), n_B=int(cm[:, i].sum()), both=int(cm[i, i]))
                 for l, i in IDX.items()}
    top_conf = sorted(((LABELS[i], LABELS[j], int(cm[i, j])) for i in range(7) for j in range(7)
                       if i != j and cm[i, j] > 0), key=lambda t: -t[2])[:8]
    res = dict(stage=a.stage, n_items=len(ids), cohen_kappa=k, kappa_bootstrap95=[lo, hi], observed_agreement=po,
               interpretation_landis_koch=landis_koch(k), kappa_A_vs_author=ka, kappa_B_vs_author=kb,
               agreement_A_vs_author=poa, agreement_B_vs_author=pob,
               flag_rate_A=float((A.loc[ids, "flag"] != "").mean()), flag_rate_B=float((B.loc[ids, "flag"] != "").mean()),
               uncertain_rate_A=float((A.loc[ids, "flag"] == "uncertain").mean()),
               uncertain_rate_B=float((B.loc[ids, "flag"] == "uncertain").mean()),
               per_class=per_class, top_confusions_A_to_B=top_conf, bootstrap="2000 resamples of items, seed 42")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"kappa_{a.stage}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.DataFrame(cm.astype(int), index=[f"A:{l}" for l in LABELS], columns=[f"B:{l}" for l in LABELS]) \
        .to_csv(RESULTS / f"kappa_{a.stage}_confusion.csv", encoding="utf-8")
    dis = pd.DataFrame({"item_id": ids, "seed_id": key.loc[ids, "seed_id"].values,
                        "text": A.loc[ids, "text"].values, "label_A": a_lab.values, "label_B": b_lab.values,
                        "flag_A": A.loc[ids, "flag"].values, "flag_B": B.loc[ids, "flag"].values,
                        "note_A": A.loc[ids, "note"].values, "note_B": B.loc[ids, "note"].values,
                        "label_intended": auth.values})
    dis = dis[dis["label_A"] != dis["label_B"]].copy()
    dis["adjudicated_label"] = ""   # fill with one of the 7 labels, or DROP if no defensible label exists
    dis.to_csv(ad / f"kappa_{a.stage}_disagreements.csv", index=False, encoding="utf-8")

    print(f"== Cohen's kappa ({a.stage}, n={len(ids)}) ==")
    print(f"kappa = {k:.3f}  (bootstrap 95% CI {lo:.3f} to {hi:.3f})   observed agreement = {po:.3f}")
    print(f"kappa A vs author-intended = {ka:.3f} | B vs author-intended = {kb:.3f}")
    print(f"disagreements: {len(dis)} -> {ad / f'kappa_{a.stage}_disagreements.csv'}")
    print("top A->B confusions:", top_conf[:5])
    print(f"saved: results/kappa_{a.stage}.json, results/kappa_{a.stage}_confusion.csv")
    print("Next: discuss each disagreement, fill `adjudicated_label`, update the guide's revision log, "
          f"then: python src/kappa.py apply --stage {a.stage}")


def cmd_apply(a):
    ad = DATA / "annotation"
    reviewed_path = Path(a.reviewed)
    rv = pd.read_csv(reviewed_path, dtype=str, keep_default_na=False)
    key = pd.read_csv(ad / f"kappa_{a.stage}_key.csv", dtype=str, keep_default_na=False)
    A = _load_sheet(ad / f"kappa_{a.stage}_sheet_A.csv")
    B = _load_sheet(ad / f"kappa_{a.stage}_sheet_B.csv")
    dis = pd.read_csv(ad / f"kappa_{a.stage}_disagreements.csv", dtype=str, keep_default_na=False)
    adj = dict(zip(dis["item_id"], dis["adjudicated_label"].str.strip()))
    bad = [i for i, v in adj.items() if v != "DROP" and v.lower() not in LABELS]
    if bad:
        sys.exit(f"ERROR: {len(bad)} disagreement(s) lack a valid adjudicated_label (or DROP), e.g. {bad[0]}")
    final, drops = {}, []
    for _, r in key.iterrows():
        iid = r["item_id"]
        if iid in adj:
            v = adj[iid]
            if v == "DROP":
                drops.append(r["row_id"])
                continue
            final[r["row_id"]] = v.lower()
        else:
            final[r["row_id"]] = A.loc[iid, "label"]
    pos = {rid: i for i, rid in enumerate(rv["row_id"])}
    changed = 0
    for rid, lab in final.items():
        if rid not in pos:
            print(f"warning: row_id {rid} not in reviewed file")
            continue
        i = pos[rid]
        changed += rv.at[i, "label"] != lab
        rv.at[i, "label"], rv.at[i, "annotator"] = lab, "A+B"
    dropped_df = rv[rv["row_id"].isin(drops)]
    rv = rv[~rv["row_id"].isin(drops)]
    reviewed_path.with_suffix(".bak.csv").write_text(Path(reviewed_path).read_text(encoding="utf-8"), encoding="utf-8")
    rv.to_csv(reviewed_path, index=False, encoding="utf-8")
    if len(dropped_df):
        p = ad / "dropped_after_annotation.csv"
        dropped_df.to_csv(p, mode="a", header=not p.exists(), index=False, encoding="utf-8")
    print(f"applied {len(final)} final labels ({changed} differ from the prefilled label); dropped {len(drops)}; "
          f"backup: {reviewed_path.with_suffix('.bak.csv').name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute")
    c.add_argument("--stage", choices=["pilot", "main"], required=True)
    c.add_argument("--a", default="")
    c.add_argument("--b", default="")
    c.set_defaults(fn=cmd_compute)
    p = sub.add_parser("apply")
    p.add_argument("--stage", choices=["pilot", "main"], required=True)
    p.add_argument("--reviewed", default=str(DATA / "annotation" / "seeds_reviewed.csv"))
    p.set_defaults(fn=cmd_apply)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

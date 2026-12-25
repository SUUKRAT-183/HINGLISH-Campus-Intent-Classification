"""Grouped, stratified 70/15/15 split and the leakage checks."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from schema import DATA, RANDOM_SEED
from textutils import dedupe_key
from preprocess import normalize

N_FOLDS = 20           # 3 folds test (15%), 3 folds val (15%), 14 folds train (70%)
SPLIT_OF_FOLD = {**{k: "test" for k in range(0, 3)}, **{k: "val" for k in range(3, 6)}}


def assign_splits(df, seed=RANDOM_SEED):
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for k, (_, te) in enumerate(cv.split(df, df["label"], df["seed_id"])):
        fold[te] = k
    return pd.Series([SPLIT_OF_FOLD.get(k, "train") for k in fold], index=df.index)


def load_dataset(path=None):
    """dataset.csv + split + is_variant + normalised text (spell_map off).

    Uses the saved data/processed/splits.csv when present so splits stay identical across scikit-learn versions.
    """
    df = pd.read_csv(path or DATA / "processed" / "dataset.csv", dtype=str, keep_default_na=False)
    df["is_variant"] = df["parent_row_id"] != ""
    sp_path = DATA / "processed" / "splits.csv"
    if path is None and sp_path.exists():
        sp = pd.read_csv(sp_path, dtype=str, keep_default_na=False)
        if len(sp) == len(df) and (sp["row_id"].values == df["row_id"].values).all():
            df["split"] = sp["split"].values
        else:
            split_map = dict(zip(sp["row_id"], sp["split"]))
            missing = set(df["row_id"]) - set(split_map)
            if missing:
                raise ValueError(f"splits.csv does not cover {len(missing)} row_id(s); regenerate splits.csv")
            df["split"] = df["row_id"].map(split_map)
    else:
        df["split"] = assign_splits(df)
    df["text_norm"] = df["text"].map(normalize)
    return df


def leakage_report(df):
    rep = {}
    g = df.groupby("seed_id")["split"].nunique()
    rep["seed_ids_in_more_than_one_split"] = int((g > 1).sum())
    # exact duplicates of normalised text across splits
    key = df["text_norm"]
    sp = df.groupby(key)["split"].nunique()
    rep["normalised_texts_in_more_than_one_split"] = int((sp > 1).sum())
    lab = df.groupby(key)["label"].nunique()
    rep["normalised_texts_with_conflicting_labels"] = int((lab > 1).sum())
    # variants whose parent is in a different split
    par = df.set_index("row_id")["split"]
    v = df[df.is_variant]
    rep["variants_with_parent_in_other_split"] = int((v["split"].values != par.loc[v["parent_row_id"]].values).sum())
    # nearest neighbour: test seeds vs train rows, char 3-4gram cosine
    tr, te = df[df.split == "train"], df[(df.split == "test") & (~df.is_variant)]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4)).fit(tr["text_norm"])
    sim = (vec.transform(te["text_norm"]) @ vec.transform(tr["text_norm"]).T).toarray()
    best = sim.max(1)
    rep["test_seed_max_cosine_to_train"] = dict(mean=float(best.mean()), p95=float(np.quantile(best, .95)),
                                                n_ge_0_9=int((best >= 0.9).sum()), n_test_seeds=int(len(te)))
    rows = te.assign(nn_cos=best, nn_text=tr["text"].values[sim.argmax(1)], nn_label=tr["label"].values[sim.argmax(1)])
    return rep, rows.sort_values("nn_cos", ascending=False)

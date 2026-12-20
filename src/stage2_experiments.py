"""Stage-2 experiments (preprocessing ablation, class-weight check, Task 3 feature comparison).

All fitting uses TRAIN rows only; scoring uses VAL rows only. The test split is never touched here.
Results are cached as CSV in results/cache/ so the notebook can be re-executed quickly; pass force=True to recompute.
"""
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from schema import RESULTS, RANDOM_SEED
from preprocess import normalize, remove_stopwords
from textutils import clean_surface
from features import make_vectorizer, make_reducer
from evaluation import metrics, group_bootstrap_ci, paired_bootstrap_diff

CACHE = RESULTS / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
N_BOOT = 200
TOK = r"[\u0900-\u0963\u0971-\u097FA-Za-z0-9]+"      # case-preserving token pattern for the ablation only


def lr(**kw):
    return LogisticRegression(C=10, max_iter=1000, random_state=RANDOM_SEED, **kw)


def svc():
    return LinearSVC(C=1.0, dual="auto", max_iter=10000, random_state=RANDOM_SEED)


# ----------------------------------------------------------------------------- preprocessing ablation
ABLATIONS = {   # name -> (normalize kwargs, stopwords removed?, LogisticRegression kwargs)
    "full (default)":          (dict(), False, {}),
    "raw text (no normalise)": (None, False, {}),
    "no lowercasing":          (dict(lower=False), False, {}),
    "no number->num":          (dict(numbers=False), False, {}),
    "no repeat-collapse":      (dict(repeats=False), False, {}),
    "no currency->rupee":      (dict(currency=False), False, {}),
    "no emoji removal":        (dict(emoji=False), False, {}),
    "+ stopword removal":      (dict(), True, {}),
    "+ spell_map (CIRCULAR)":  (dict(spell_map=True), False, {}),
    "class_weight=balanced":   (dict(), False, dict(class_weight="balanced")),
}


def _prep(texts, kw, stop):
    out = [clean_surface(t) for t in texts] if kw is None else [normalize(t, **kw) for t in texts]
    if stop:
        out = [remove_stopwords(t) for t in out]
    return out


def run_ablation(df, level, force=False):
    f = CACHE / f"ablation_{level}.csv"
    if f.exists() and not force:
        return pd.read_csv(f)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    rows, ref_pred = [], None
    for name, (kw, stop, mkw) in ABLATIONS.items():
        t0 = time.perf_counter()
        a, b = _prep(tr["text"], kw, stop), _prep(va["text"], kw, stop)
        vec = (TfidfVectorizer(lowercase=False, token_pattern=TOK, ngram_range=(1, 2), min_df=2, dtype=np.float32) if level == "word"
               else TfidfVectorizer(lowercase=False, analyzer="char_wb", ngram_range=(2, 5), min_df=2, dtype=np.float32))
        Xa = vec.fit_transform(a)
        clf = lr(**mkw).fit(Xa, tr["label"])
        pred = clf.predict(vec.transform(b))
        sec = time.perf_counter() - t0
        if ref_pred is None:
            ref_pred = pred
        m = metrics(va["label"], pred)
        lo, hi = group_bootstrap_ci(va["label"], pred, va["seed_id"], n_boot=N_BOOT)
        d, dlo, dhi = paired_bootstrap_diff(va["label"], pred, ref_pred, va["seed_id"], n_boot=N_BOOT)
        seed_mask = ~va["is_variant"].values
        rows.append(dict(level=level, config=name, n_features=Xa.shape[1], val_macro_f1=m["macro_f1"], ci_lo=lo, ci_hi=hi,
                         val_accuracy=m["accuracy"], val_seed_macro_f1=metrics(va["label"][seed_mask], pred[seed_mask])["macro_f1"],
                         diff_vs_full=d, diff_lo=dlo, diff_hi=dhi, diff_is_noise=bool(dlo <= 0 <= dhi), seconds=sec))
    out = pd.DataFrame(rows)
    out.to_csv(f, index=False)
    return out


# ----------------------------------------------------------------------------- Task 3
REDUCERS = [("none", 0)] + [("chi2", k) for k in (500, 2000, 5000)] + [("mi", k) for k in (500, 2000)] + [("svd", k) for k in (100, 300)]
MODELS = {"LogReg": lr, "LinearSVC": svc}


def run_feature_rep(df, kind, level, force=False):
    f = CACHE / f"feat_{kind}_{level}.csv"
    if f.exists() and not force:
        return pd.read_csv(f)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    t0 = time.perf_counter()
    vec = make_vectorizer(kind, level)
    Xtr = vec.fit_transform(tr["text_norm"])
    t_vec = time.perf_counter() - t0
    Xva = vec.transform(va["text_norm"])
    nfeat = Xtr.shape[1]
    seed_mask = ~va["is_variant"].values
    rows, base_pred = [], {}
    for method, k in REDUCERS:
        if method in ("chi2", "mi") and k >= nfeat:
            continue                                   # would keep every column = identical to 'none'
        if method == "svd" and k >= nfeat:
            continue
        t0 = time.perf_counter()
        red = make_reducer(method, k)
        if red is None:
            A, B = Xtr, Xva
        else:
            A = red.fit(Xtr, tr["label"]).transform(Xtr) if method != "svd" else red.fit_transform(Xtr)
            B = red.transform(Xva)
        t_red = time.perf_counter() - t0
        for mname, mk in MODELS.items():
            t0 = time.perf_counter(); clf = mk().fit(A, tr["label"]); t_fit = time.perf_counter() - t0
            t0 = time.perf_counter(); pred = clf.predict(B); t_pred = time.perf_counter() - t0
            m = metrics(va["label"], pred)
            lo, hi = group_bootstrap_ci(va["label"], pred, va["seed_id"], n_boot=N_BOOT)
            if method == "none":
                base_pred[mname] = pred
            d, dlo, dhi = paired_bootstrap_diff(va["label"], pred, base_pred[mname], va["seed_id"], n_boot=N_BOOT)
            rows.append(dict(kind=kind, level=level, reducer=method, k=k, model=mname, n_features_in=nfeat, n_features_out=A.shape[1],
                             val_accuracy=m["accuracy"], val_macro_f1=m["macro_f1"], ci_lo=lo, ci_hi=hi, val_weighted_f1=m["weighted_f1"],
                             val_seed_macro_f1=metrics(va["label"][seed_mask], pred[seed_mask])["macro_f1"],
                             diff_vs_none=d, diff_lo=dlo, diff_hi=dhi, diff_is_noise=bool(dlo <= 0 <= dhi),
                             t_vectorize_s=t_vec, t_reduce_s=t_red, t_fit_s=t_fit, t_predict_s=t_pred))
    out = pd.DataFrame(rows)
    out.to_csv(f, index=False)
    return out

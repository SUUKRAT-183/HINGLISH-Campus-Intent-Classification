"""Task 4: traditional ML models + cross-validated hyper-parameter search (train split only).

* Features: the representation chosen in Stage 2 (results/feature_config.json), as the first step of a Pipeline, so the
  vectorizer is re-fitted on the TRAIN part of every CV fold (no leakage through vocabulary/IDF).
* CV: StratifiedGroupKFold(5, shuffle, seed 42), groups = seed_id, run on the train split only. Selection metric: macro-F1.
* Val split is used once per model for reporting (with group-bootstrap CI). The TEST split is never touched in this module.
* CLI:  python ml_search.py "Naive Bayes"   (results cached under results/ml/)
"""
import json, sys, time
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from schema import RESULTS, RANDOM_SEED
from features import make_vectorizer
from evaluation import metrics, group_bootstrap_ci

OUT = RESULTS / "ml"; OUT.mkdir(parents=True, exist_ok=True)
N_FOLDS_CV = 5
SEED = RANDOM_SEED


def feature_cfg():
    return json.load(open(RESULTS / "feature_config.json"))["ml"]


def pipe(clf):
    c = feature_cfg()
    return Pipeline([("vec", make_vectorizer(c["kind"], c["level"], min_df=c["min_df"])), ("clf", clf)])


# name -> (estimator, search space, n_iter or None for exhaustive grid)
SPACES = {
    "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=SEED), {"clf__C": [0.3, 1, 3, 10, 30, 100, 300]}, None),
    # reduced from 26 to 10 candidates: the full grid needs about 400 s of fitting on 1 CPU (tool limit 300 s per call)
    "SVM": (SVC(random_state=SEED), [{"clf__kernel": ["linear"], "clf__C": [0.3, 1, 3, 10]},
                                      {"clf__kernel": ["rbf"], "clf__C": [3, 10, 30], "clf__gamma": [0.3, 1]}], None),
    "KNN": (KNeighborsClassifier(metric="cosine", algorithm="brute"), {"clf__n_neighbors": [1, 3, 5, 7, 11, 15, 21, 31, 51, 75], "clf__weights": ["uniform", "distance"]}, None),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED), {"clf__criterion": ["gini", "entropy"], "clf__max_depth": [None, 5, 10, 20, 40],
                                                                  "clf__min_samples_leaf": [1, 2, 5, 10], "clf__max_features": [None, "sqrt"]}, 20),
    "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=1), {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 20, 40],
                                                                             "clf__max_features": ["sqrt", "log2", 0.05], "clf__min_samples_leaf": [1, 2, 4]}, 10),
    "Naive Bayes": (MultinomialNB(), [{"clf": [MultinomialNB()], "clf__alpha": [0.01, 0.03, 0.1, 0.3, 1, 3]},
                                       {"clf": [ComplementNB()], "clf__alpha": [0.01, 0.03, 0.1, 0.3, 1, 3]}], None),
}
DEFAULTS = {"Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED), "SVM": SVC(random_state=SEED), "KNN": KNeighborsClassifier(),
            "Decision Tree": DecisionTreeClassifier(random_state=SEED), "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=1), "Naive Bayes": MultinomialNB()}
SCORING = {"macro_f1": "f1_macro", "accuracy": "accuracy"}


def _slug(n):
    return n.lower().replace(" ", "_")


def _eval_val(model, va, fit_s=None):
    t0 = time.perf_counter(); pred = model.predict(va["text_norm"]); inf_s = time.perf_counter() - t0
    m = metrics(va["label"], pred); lo, hi = group_bootstrap_ci(va["label"], pred, va["seed_id"])
    seed = ~va["is_variant"].values
    ms = metrics(va["label"][seed], pred[seed])
    return pred, dict(val_accuracy=m["accuracy"], val_macro_f1=m["macro_f1"], val_macro_f1_ci_lo=lo, val_macro_f1_ci_hi=hi, val_weighted_f1=m["weighted_f1"],
                      val_precision_macro=m["precision_macro"], val_recall_macro=m["recall_macro"],
                      val_clean_macro_f1=ms["macro_f1"], val_clean_accuracy=ms["accuracy"], inference_s_val=inf_s, inference_ms_per_query=1000 * inf_s / len(va))


def run_model(name, df, force=False):
    f = OUT / f"best_{_slug(name)}.json"
    if f.exists() and not force:
        return json.load(open(f))
    tr, va = df[df.split == "train"], df[df.split == "val"]
    est, space, n_iter = SPACES[name]
    cv = StratifiedGroupKFold(n_splits=N_FOLDS_CV, shuffle=True, random_state=SEED)
    kw = dict(scoring=SCORING, refit="macro_f1", cv=cv, n_jobs=1, error_score="raise", return_train_score=True)
    s = (GridSearchCV(pipe(est), space, **kw) if n_iter is None else RandomizedSearchCV(pipe(est), space, n_iter=n_iter, random_state=SEED, **kw))
    t0 = time.perf_counter(); s.fit(tr["text_norm"], tr["label"], groups=tr["seed_id"]); wall = time.perf_counter() - t0
    res = pd.DataFrame(s.cv_results_); res.drop(columns=["params"]).to_csv(OUT / f"cv_{_slug(name)}.csv", index=False)
    pred, val = _eval_val(s.best_estimator_, va)
    pd.DataFrame({"row_id": va["row_id"].values, "y_true": va["label"].values, "y_pred": pred}).to_csv(OUT / f"valpred_{_slug(name)}.csv", index=False)
    # untuned default, same features, same train/val
    d = pipe(DEFAULTS[name]); t0 = time.perf_counter(); d.fit(tr["text_norm"], tr["label"]); d_fit = time.perf_counter() - t0
    _, dval = _eval_val(d, va)
    best_params = {k: (v if isinstance(v, (int, float, str, type(None))) else repr(v)) for k, v in s.best_params_.items()}
    out = dict(model=name, best_params=best_params, n_candidates=int(len(res)), cv_folds=N_FOLDS_CV, n_fits=int(len(res) * N_FOLDS_CV), search="grid" if n_iter is None else f"random(n_iter={n_iter})",
               cv_macro_f1_mean=float(res.loc[s.best_index_, "mean_test_macro_f1"]), cv_macro_f1_std=float(res.loc[s.best_index_, "std_test_macro_f1"]),
               cv_accuracy_mean=float(res.loc[s.best_index_, "mean_test_accuracy"]), cv_train_macro_f1_mean=float(res.loc[s.best_index_, "mean_train_macro_f1"]),
               search_wall_s=wall, train_fit_s=float(s.refit_time_), default_val_macro_f1=dval["val_macro_f1"], default_train_fit_s=d_fit, seed=SEED, **val)
    json.dump(out, open(f, "w"), indent=1)
    return out


def run_dummy(df, force=False):
    f = OUT / "best_dummy.json"
    if f.exists() and not force:
        return json.load(open(f))
    tr, va = df[df.split == "train"], df[df.split == "val"]
    out = {}
    for strat in ("most_frequent", "stratified"):
        m = DummyClassifier(strategy=strat, random_state=SEED).fit(tr["text_norm"], tr["label"])
        p = m.predict(va["text_norm"]); out[strat] = metrics(va["label"], p)
    json.dump(out, open(f, "w"), indent=1)
    return out


if __name__ == "__main__":
    from splits import load_dataset
    df = load_dataset()
    for n in sys.argv[1:]:
        t0 = time.perf_counter(); r = run_model(n, df, force=True)
        print(n, f"cv {r['cv_macro_f1_mean']:.3f}+-{r['cv_macro_f1_std']:.3f} | val {r['val_macro_f1']:.3f} [{r['val_macro_f1_ci_lo']:.3f},{r['val_macro_f1_ci_hi']:.3f}] | default val {r['default_val_macro_f1']:.3f} | {r['n_fits']} fits, search {r['search_wall_s']:.0f}s | {r['best_params']}", flush=True)

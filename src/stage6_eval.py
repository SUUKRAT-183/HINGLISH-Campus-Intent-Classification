"""Stage 6 (Task 9): Final untouched test evaluation, robustness study (a-e + SRC08), and error analysis.

Test set policy:
- All hyper-parameters and feature pipelines come from earlier validation-only stages:
  - results/feature_config.json (ML: tfidf char_wb 2-5 min_df=2; DNN: chi2 top-2000 on that matrix)
  - results/ml/best_*.json (6 traditional ML models)
  - results/tuning/best_config.json (pre-registered DNN-Best: highest 3-seed mean final val macro-F1)
  - results/regularization/reg_selected.json (supplementary DNN-Adam-Reg: L2=0.001, p=0.1, ES patience=3)
- Models are refit on train only (ES monitors val only for DNN-Adam-Reg), then test is scored ONCE.
- No hyper-parameter or feature decision is changed after viewing test results.

Run from src/:  python stage6_eval.py
Outputs in results/stage6/
"""
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import dnn
import features as F
import optimizers as O
from evaluation import group_bootstrap_ci, metrics, paired_bootstrap_diff
from preprocess import normalize, tokenize
from schema import DATA, LABELS, RANDOM_SEED, RESULTS
from splits import load_dataset

OUT = RESULTS / "stage6"
OUT.mkdir(parents=True, exist_ok=True)
LAB2IDX = {l: i for i, l in enumerate(LABELS)}
N_CLASSES = len(LABELS)
SEEDS = [42, 43, 44]
MIN_GROUPS_CONFIRMATORY = 50


def _slug(name):
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "").replace("+", "_")


def _align_proba(scores, classes):
    """Reorder columns from sklearn's sorted classes_ to LABELS order."""
    out = np.zeros((scores.shape[0], N_CLASSES), dtype=np.float64)
    for j, c in enumerate(classes):
        out[:, LAB2IDX[c]] = scores[:, j]
    return out


def _ovr_auc(y_idx, scores, label_indices=None):
    """Macro and per-class OvR ROC-AUC (works for both probabilities and SVM decision margins)."""
    idxs = list(range(N_CLASSES)) if label_indices is None else list(label_indices)
    per = {}
    for c in idxs:
        yb = (y_idx == c).astype(int)
        if yb.sum() == 0 or yb.sum() == len(yb):
            per[LABELS[c]] = float("nan")
        else:
            per[LABELS[c]] = float(roc_auc_score(yb, scores[:, c]))
    vals = [v for v in per.values() if np.isfinite(v)]
    return (float(np.mean(vals)) if vals else float("nan")), per


def _make_ml_estimator(name):
    """Instantiate tuned ML estimator directly from results/ml/best_*.json."""
    bp = json.load(open(RESULTS / "ml" / f"best_{name.lower().replace(' ', '_')}.json"))["best_params"]
    if name == "Logistic Regression":
        return LogisticRegression(C=bp["clf__C"], max_iter=2000, random_state=RANDOM_SEED), bp
    if name == "SVM":
        kw = dict(C=bp["clf__C"], kernel=bp["clf__kernel"], random_state=RANDOM_SEED)
        if "clf__gamma" in bp:
            kw["gamma"] = bp["clf__gamma"]
        return SVC(**kw), bp
    if name == "KNN":
        return KNeighborsClassifier(metric="cosine", algorithm="brute",
                                    n_neighbors=bp["clf__n_neighbors"], weights=bp["clf__weights"]), bp
    if name == "Decision Tree":
        return DecisionTreeClassifier(criterion=bp["clf__criterion"], max_depth=bp["clf__max_depth"],
                                      min_samples_leaf=bp["clf__min_samples_leaf"],
                                      max_features=bp["clf__max_features"], random_state=RANDOM_SEED), bp
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=bp["clf__n_estimators"], max_depth=bp["clf__max_depth"],
                                      max_features=bp["clf__max_features"], min_samples_leaf=bp["clf__min_samples_leaf"],
                                      random_state=RANDOM_SEED, n_jobs=1), bp
    if name == "Naive Bayes":
        cls_name = str(bp["clf"])
        cls = ComplementNB if "ComplementNB" in cls_name else MultinomialNB
        return cls(alpha=bp["clf__alpha"]), bp
    raise ValueError(f"Unknown ML model: {name}")


def _ml_pipe(clf, level=None, kind=None, min_df=None):
    fc = json.load(open(RESULTS / "feature_config.json"))["ml"]
    return Pipeline([
        ("vec", F.make_vectorizer(kind or fc["kind"], level or fc["level"], min_df=fc["min_df"] if min_df is None else min_df)),
        ("clf", clf),
    ])


def _get_scores(model, texts):
    """Return aligned (N, 7) score matrix and score_type ('proba' or 'decision_function')."""
    if hasattr(model, "predict_proba"):
        return _align_proba(model.predict_proba(texts), model.classes_), "proba"
    dec = model.decision_function(texts)
    return _align_proba(dec, model.classes_), "decision_function"


def _dnn_specs():
    """Return all DNN configurations to evaluate, with validation evidence recorded before test."""
    best_t7 = json.load(open(RESULTS / "tuning" / "best_config.json"))["config"]
    reg_sel = json.load(open(RESULTS / "regularization" / "reg_selected.json"))["selected"]
    l2_val = float(reg_sel["l2"]["setting"].split("=")[1])
    p_val = float(reg_sel["dropout"]["setting"].split("=")[1])
    pat_val = int(reg_sel["early_stopping"]["setting"].split("=")[1])
    # Stage-4 lr choices came from validation-only lr sweep (results/dnn/sweep_*.csv)
    return [
        dict(name="DNN-Mini-Batch GD", group="dnn_s4", hidden=(64, 32), activation="relu", init="he",
             optimizer="Mini-Batch GD", lr=0.1, batch_size=32, epochs=50, momentum=None,
             l1=0.0, l2=0.0, dropout=0.0, es=None, val_f1_ref=0.7692,
             note="Stage-4 50ep, lr selected on val"),
        dict(name="DNN-Momentum", group="dnn_s4", hidden=(64, 32), activation="relu", init="he",
             optimizer="Momentum", lr=0.01, batch_size=32, epochs=50, momentum=0.9,
             l1=0.0, l2=0.0, dropout=0.0, es=None, val_f1_ref=0.7874,
             note="Stage-4 50ep, beta=0.9, lr selected on val"),
        dict(name="DNN-RMSProp", group="dnn_s4", hidden=(64, 32), activation="relu", init="he",
             optimizer="RMSProp", lr=0.001, batch_size=32, epochs=50, momentum=None,
             l1=0.0, l2=0.0, dropout=0.0, es=None, val_f1_ref=0.7510,
             note="Stage-4 50ep, rho=0.9, lr selected on val"),
        dict(name="DNN-Adam", group="dnn_s4", hidden=(64, 32), activation="relu", init="he",
             optimizer="Adam", lr=0.001, batch_size=32, epochs=50, momentum=None,
             l1=0.0, l2=0.0, dropout=0.0, es=None, val_f1_ref=0.7487,
             note="Stage-4 50ep, lr selected on val"),
        dict(name="DNN-Best", group="dnn_best",
             hidden=tuple([int(best_t7["neurons"])] * int(best_t7["layers"])),
             activation=best_t7["activation"], init=best_t7["init"],
             optimizer=best_t7["optimizer"], lr=float(best_t7["lr"]),
             batch_size=int(best_t7["batch_size"]), epochs=int(best_t7["epochs"]),
             momentum=best_t7["momentum"], l1=0.0, l2=0.0, dropout=0.0, es=None,
             val_f1_ref=0.7894,
             note="Task-7 winner: highest 3-seed mean final val macro-F1 (pre-registered rule)"),
        dict(name="DNN-Adam-Reg (supp.)", group="dnn_supp", hidden=(64, 32), activation="relu", init="he",
             optimizer="Adam", lr=0.001, batch_size=32, epochs=50, momentum=None,
             l1=0.0, l2=l2_val, dropout=p_val,
             es=dict(patience=pat_val, min_delta=0.0, monitor="val_loss", restore_best=True),
             val_f1_ref=0.7835,
             note=f"Task-8 combined: L2={l2_val:g}, dropout={p_val:g}, ES patience={pat_val} (val loss only)"),
    ]


def _fast_group_counts(y_idx, p_idx, groups, n_classes=N_CLASSES):
    """Per-group, per-class (tp, fp, fn) counts -> (n_groups, 3, C)."""
    _, gi = np.unique(groups, return_inverse=True)
    ng = int(gi.max()) + 1
    out = np.zeros((ng, 3, n_classes), dtype=np.float64)
    for c in range(n_classes):
        np.add.at(out[:, 0, c], gi, (p_idx == c) & (y_idx == c))
        np.add.at(out[:, 1, c], gi, (p_idx == c) & (y_idx != c))
        np.add.at(out[:, 2, c], gi, (p_idx != c) & (y_idx == c))
    return out


def _macro_f1_boot(weights, counts):
    t = np.einsum("bg,gkc->bkc", weights, counts)
    tp, fp, fn = t[:, 0], t[:, 1], t[:, 2]
    d = 2.0 * tp + fp + fn
    return np.where(d == 0.0, 0.0, 2.0 * tp / np.where(d == 0.0, 1.0, d)).mean(axis=1)


def fast_group_bootstrap_ci(y_true_str, y_pred_str, groups, n_boot=2000, seed=RANDOM_SEED, alpha=0.05):
    """Vectorised group-bootstrap 95% CI for 7-class macro-F1 (same definition as evaluation.group_bootstrap_ci)."""
    y_i = np.array([LAB2IDX[c] for c in y_true_str])
    p_i = np.array([LAB2IDX[c] for c in y_pred_str])
    G = _fast_group_counts(y_i, p_i, groups)
    ng = G.shape[0]
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng) for _ in range(n_boot)]).astype(np.float64)
    vals = _macro_f1_boot(w, G)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def fast_paired_bootstrap_diff(y_true_str, p_new_str, p_ref_str, groups, n_boot=2000, seed=RANDOM_SEED, alpha=0.05):
    """Vectorised paired group-bootstrap difference macro-F1(new) - macro-F1(ref)."""
    y_i = np.array([LAB2IDX[c] for c in y_true_str])
    pn = np.array([LAB2IDX[c] for c in p_new_str])
    pr = np.array([LAB2IDX[c] for c in p_ref_str])
    Gn = _fast_group_counts(y_i, pn, groups)
    Gr = _fast_group_counts(y_i, pr, groups)
    ng = Gn.shape[0]
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng) for _ in range(n_boot)]).astype(np.float64)
    dn = _macro_f1_boot(w, Gn) - _macro_f1_boot(w, Gr)
    ones = np.ones((1, ng), dtype=np.float64)
    obs = float(_macro_f1_boot(ones, Gn)[0] - _macro_f1_boot(ones, Gr)[0])
    return obs, float(np.quantile(dn, alpha / 2)), float(np.quantile(dn, 1 - alpha / 2))


def _eval_subset(y_true_str, y_pred_str, scores, groups, n_boot=2000, label_indices=None):
    y_idx = np.array([LAB2IDX[c] for c in y_true_str])
    m = metrics(y_true_str, y_pred_str)
    lo, hi = fast_group_bootstrap_ci(y_true_str, y_pred_str, groups, n_boot=n_boot, seed=RANDOM_SEED)
    auc_macro, auc_per = _ovr_auc(y_idx, scores, label_indices=label_indices)
    return dict(**m, macro_f1_ci95_lo=lo, macro_f1_ci95_hi=hi, ovr_roc_auc_macro=auc_macro,
                ovr_roc_auc_per_class=auc_per, n_rows=int(len(y_true_str)), n_seed_groups=int(len(np.unique(groups))))


# ------------------------------------------------------------ synthetic perturbations (no spell_map)
_LATIN_VOWELS = set("aeiouAEIOU")
_DEV_MATRAS = set("\u093e\u093f\u0940\u0941\u0942\u0947\u0948\u094b\u094c")
_KB_NEIGHBORS = {
    "a": "sqwz", "b": "vghn", "c": "xdfv", "d": "serfcx", "e": "wrsdf", "f": "drtgvc",
    "g": "ftyhbv", "h": "gyujnb", "i": "uojkl", "j": "huikmn", "k": "jiolm", "l": "kop",
    "m": "njk", "n": "bhjm", "o": "iklp", "p": "ol", "q": "wa", "r": "edft",
    "s": "awedxz", "t": "rfgy", "u": "yhji", "v": "cfgb", "w": "qase", "x": "zsdc",
    "y": "tghu", "z": "asx",
}


def perturb_typos(text, rate=0.2, rng=None):
    """Apply character-level typos (swap, delete, or keyboard neighbor) to ~rate of tokens >= 3 chars."""
    rng = rng or np.random.default_rng(0)
    out = []
    for tok in text.split():
        chars = list(tok)
        alpha_pos = [i for i, ch in enumerate(chars) if ch.isalpha() or ("\u0905" <= ch <= "\u0939")]
        if len(alpha_pos) >= 3 and rng.random() < rate:
            idx = int(rng.choice(alpha_pos))
            ch = chars[idx]
            lo = ch.lower()
            op = int(rng.integers(0, 3))
            if op == 0 and idx + 1 < len(chars) and chars[idx + 1].isalpha():
                chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
            elif op == 1 and len(chars) >= 4:
                chars.pop(idx)
            elif lo in _KB_NEIGHBORS:
                rep = rng.choice(list(_KB_NEIGHBORS[lo]))
                chars[idx] = rep.upper() if ch.isupper() else rep
            elif idx + 1 < len(chars):
                chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        out.append("".join(chars))
    return " ".join(out)


def perturb_drop_vowels(text, rate=0.5, rng=None):
    """Drop internal ASCII vowels (words >= 4 chars, preserving first char) or Devanagari matras."""
    rng = rng or np.random.default_rng(0)
    out = []
    for tok in text.split():
        if rng.random() < rate:
            chars = list(tok)
            if len(chars) >= 4 and any(ch.isascii() and ch.isalpha() for ch in chars):
                kept = [chars[0]]
                for ch in chars[1:]:
                    if ch in _LATIN_VOWELS and len(kept) >= 1:
                        continue
                    kept.append(ch)
                tok = "".join(kept) if len(kept) >= 2 else tok
            elif any(ch in _DEV_MATRAS for ch in chars):
                kept = [ch for i, ch in enumerate(chars) if not (i > 0 and ch in _DEV_MATRAS)]
                tok = "".join(kept) if len(kept) >= 2 else tok
        out.append(tok)
    return " ".join(out)


def perturb_random_casing(text, rng=None):
    """Randomly flip casing of ASCII letters."""
    rng = rng or np.random.default_rng(0)
    return "".join((ch.upper() if rng.random() < 0.5 else ch.lower()) if ch.isascii() and ch.isalpha() else ch
                   for ch in text)


def make_perturbation_suite(clean_df, seed=RANDOM_SEED):
    """Create evaluation-only synthetic perturbation sets from clean test seeds."""
    specs = [
        ("clean", lambda t, r: t),
        ("typos_mild_20pct", lambda t, r: perturb_typos(t, rate=0.20, rng=r)),
        ("typos_strong_40pct", lambda t, r: perturb_typos(t, rate=0.40, rng=r)),
        ("vowel_drop_50pct", lambda t, r: perturb_drop_vowels(t, rate=0.50, rng=r)),
        ("vowel_drop_100pct", lambda t, r: perturb_drop_vowels(t, rate=1.00, rng=r)),
        ("random_casing", lambda t, r: perturb_random_casing(t, rng=r)),
        ("combined_mild", lambda t, r: perturb_random_casing(perturb_drop_vowels(perturb_typos(t, rate=0.25, rng=r), rate=0.40, rng=r), rng=r)),
    ]
    rows = []
    for k, (pname, fn) in enumerate(specs):
        rng = np.random.default_rng(seed + 1000 * (k + 1))
        for _, r in clean_df.iterrows():
            raw_p = fn(r["text"], rng)
            norm_p = normalize(raw_p)
            if not norm_p:
                norm_p = normalize(r["text"])
            rows.append(dict(perturbation=pname, row_id=r["row_id"], seed_id=r["seed_id"], label=r["label"],
                             script_type=r["script_type"], text_raw=r["text"], text_perturbed=raw_p, text_norm=norm_p))
    return pd.DataFrame(rows)


def main():
    t_all = time.perf_counter()
    df = load_dataset()
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    te_clean_mask = ~te["is_variant"].to_numpy()
    te_clean = te[te_clean_mask].reset_index(drop=True)

    # Record pre-registered split facts
    split_summary = dict(
        env=f"python {platform.python_version()} numpy {np.__version__} 1 CPU",
        selection_rule="DNN-Best = highest 3-seed mean final-epoch val macro-F1 across Stage 4/5 candidates (Task 7 winner: 0.7894 vs Stage 4 Momentum 0.7874 vs Task 8 combined 0.7835)",
        train_rows=len(tr), train_seeds=int(tr.seed_id.nunique()),
        val_rows=len(va), val_seeds=int(va.seed_id.nunique()),
        test_rows=len(te), test_seeds=int(te.seed_id.nunique()),
        test_clean_rows=len(te_clean),
        test_variant_share=float(te.is_variant.mean()),
        test_label_rows=te.label.value_counts().to_dict(),
        test_label_clean=te_clean.label.value_counts().to_dict(),
        test_script_rows=te.script_type.value_counts().to_dict(),
        test_script_clean=te_clean.script_type.value_counts().to_dict(),
        test_mix_rows=te.mix_type.value_counts().to_dict(),
        test_mix_clean=te_clean.mix_type.value_counts().to_dict(),
    )
    json.dump(split_summary, open(OUT / "test_split_summary.json", "w"), indent=2)
    print(f"Loaded canonical splits: train={len(tr)} ({tr.seed_id.nunique()} seeds), val={len(va)} ({va.seed_id.nunique()} seeds), "
          f"test={len(te)} ({len(te_clean)} clean seeds)")

    # Check train vocabulary for unseen-vocabulary subgroup analysis later
    train_vocab = set()
    for t in tr["text_norm"]:
        train_vocab.update(tokenize(t))

    # Build DNN feature matrix (fit on train only; val & test only transformed)
    feat_dnn = F.build_features(df, "tfidf", "char", "chi2", 2000)
    Xtr = feat_dnn["train"].toarray().astype(np.float32)
    Xva = feat_dnn["val"].toarray().astype(np.float32)
    Xte = feat_dnn["test"].toarray().astype(np.float32)
    ytr_i = tr.label.map(LAB2IDX).to_numpy()
    yva_i = va.label.map(LAB2IDX).to_numpy()
    yte_i = te.label.map(LAB2IDX).to_numpy()
    vec_dnn, red_dnn = feat_dnn["vectorizer"], feat_dnn["reducer"]

    def dnn_transform(texts):
        return red_dnn.transform(vec_dnn.transform(texts)).toarray().astype(np.float32)

    # ------------------------------------------------------------ 1. Traditional ML models
    ml_names = ["Logistic Regression", "KNN", "Decision Tree", "Random Forest", "Naive Bayes", "SVM"]
    ml_models = {}
    summary_rows = []
    seed_rows = []
    pred_store = {}     # name -> dict(val_proba, test_proba, val_pred, test_pred, score_type)
    auc_per_class_rows = []
    cm_store = {}

    for name in ml_names:
        clf, bp = _make_ml_estimator(name)
        model = _ml_pipe(clf)
        t0 = time.perf_counter()
        model.fit(tr["text_norm"], tr["label"])
        fit_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        te_pred = model.predict(te["text_norm"])
        inf_s = time.perf_counter() - t1

        va_scores, score_type = _get_scores(model, va["text_norm"])
        te_scores, _ = _get_scores(model, te["text_norm"])
        va_pred = model.predict(va["text_norm"])

        m_pert = _eval_subset(te["label"].values, te_pred, te_scores, te["seed_id"].values, n_boot=2000)
        m_clean = _eval_subset(te_clean["label"].values, te_pred[te_clean_mask], te_scores[te_clean_mask],
                               te_clean["seed_id"].values, n_boot=2000)
        m_val = _eval_subset(va["label"].values, va_pred, va_scores, va["seed_id"].values, n_boot=500)

        ml_models[name] = model
        pred_store[name] = dict(val_scores=va_scores, test_scores=te_scores, val_pred=va_pred,
                                test_pred=te_pred, score_type=score_type)
        cm_store[name] = dict(
            clean=confusion_matrix(te_clean["label"].values, te_pred[te_clean_mask], labels=LABELS).tolist(),
            perturbed=confusion_matrix(te["label"].values, te_pred, labels=LABELS).tolist(),
        )
        for split_tag, adict in [("clean", m_clean["ovr_roc_auc_per_class"]), ("perturbed", m_pert["ovr_roc_auc_per_class"])]:
            auc_per_class_rows.append(dict(model=name, eval_set=split_tag, score_type=score_type,
                                           macro_auc=m_clean["ovr_roc_auc_macro"] if split_tag == "clean" else m_pert["ovr_roc_auc_macro"],
                                           **adict))

        summary_rows.append(dict(
            model=name, family="ml", n_seeds=1, score_type=score_type,
            val_macro_f1_mean=m_val["macro_f1"],
            clean_accuracy=m_clean["accuracy"], clean_precision_macro=m_clean["precision_macro"],
            clean_recall_macro=m_clean["recall_macro"], clean_macro_f1=m_clean["macro_f1"],
            clean_macro_f1_std=0.0, clean_ci95_lo=m_clean["macro_f1_ci95_lo"], clean_ci95_hi=m_clean["macro_f1_ci95_hi"],
            clean_weighted_f1=m_clean["weighted_f1"], clean_ovr_auc=m_clean["ovr_roc_auc_macro"],
            pert_accuracy=m_pert["accuracy"], pert_precision_macro=m_pert["precision_macro"],
            pert_recall_macro=m_pert["recall_macro"], pert_macro_f1=m_pert["macro_f1"],
            pert_macro_f1_std=0.0, pert_ci95_lo=m_pert["macro_f1_ci95_lo"], pert_ci95_hi=m_pert["macro_f1_ci95_hi"],
            pert_weighted_f1=m_pert["weighted_f1"], pert_ovr_auc=m_pert["ovr_roc_auc_macro"],
            train_time_s=fit_s, train_time_std=0.0,
            inference_s_test=inf_s, inference_ms_per_query=1000.0 * inf_s / len(te),
            config_note=json.dumps(bp),
        ))
        print(f"  {name:20s} | val F1 {m_val['macro_f1']:.3f} | clean F1 {m_clean['macro_f1']:.3f} | "
              f"pert F1 {m_pert['macro_f1']:.3f} | AUC(p) {m_pert['ovr_roc_auc_macro']:.3f} | fit {fit_s:.2f}s inf {1000*inf_s/len(te):.3f}ms/q")

    # Dummy baselines (reference only)
    for strat in ("most_frequent", "stratified"):
        dm = DummyClassifier(strategy=strat, random_state=RANDOM_SEED).fit(tr["text_norm"], tr["label"])
        te_p = dm.predict(te["text_norm"])
        te_s, _ = _get_scores(dm, te["text_norm"])
        mc = _eval_subset(te_clean["label"].values, te_p[te_clean_mask], te_s[te_clean_mask], te_clean["seed_id"].values, n_boot=500)
        mp = _eval_subset(te["label"].values, te_p, te_s, te["seed_id"].values, n_boot=500)
        summary_rows.append(dict(
            model=f"Dummy ({strat})", family="dummy", n_seeds=1, score_type="proba",
            val_macro_f1_mean=np.nan,
            clean_accuracy=mc["accuracy"], clean_precision_macro=mc["precision_macro"],
            clean_recall_macro=mc["recall_macro"], clean_macro_f1=mc["macro_f1"], clean_macro_f1_std=0.0,
            clean_ci95_lo=mc["macro_f1_ci95_lo"], clean_ci95_hi=mc["macro_f1_ci95_hi"],
            clean_weighted_f1=mc["weighted_f1"], clean_ovr_auc=mc["ovr_roc_auc_macro"],
            pert_accuracy=mp["accuracy"], pert_precision_macro=mp["precision_macro"],
            pert_recall_macro=mp["recall_macro"], pert_macro_f1=mp["macro_f1"], pert_macro_f1_std=0.0,
            pert_ci95_lo=mp["macro_f1_ci95_lo"], pert_ci95_hi=mp["macro_f1_ci95_hi"],
            pert_weighted_f1=mp["weighted_f1"], pert_ovr_auc=mp["ovr_roc_auc_macro"],
            train_time_s=0.0, train_time_std=0.0, inference_s_test=0.0, inference_ms_per_query=0.0,
            config_note=f"DummyClassifier({strat})",
        ))

    # ------------------------------------------------------------ 2. Scratch DNN models (3 seeds each)
    dnn_trained = {}    # name -> list of (seed, net)
    for spec in _dnn_specs():
        name = spec["name"]
        s_clean, s_pert, s_val, fit_ts, inf_ts = [], [], [], [], []
        va_probs_all, te_probs_all = [], []
        dnn_trained[name] = []
        for seed in SEEDS:
            net = dnn.DNN(Xtr.shape[1], N_CLASSES, spec["hidden"], spec["activation"], spec["init"],
                          l1=spec["l1"], l2=spec["l2"], dropout=spec["dropout"], seed=seed)
            kw = dict(beta=spec["momentum"]) if spec["optimizer"] == "Momentum" and spec["momentum"] is not None else {}
            opt = O.make_optimizer(spec["optimizer"], spec["lr"], batch_size=spec["batch_size"], **kw)
            H = dnn.fit(net, Xtr, ytr_i, Xva, yva_i, opt, spec["epochs"], seed=seed, early_stopping=spec["es"])
            fit_s = H["meta"]["train_time_s"]

            t1 = time.perf_counter()
            te_prob = net.predict_proba(Xte)
            inf_s = time.perf_counter() - t1
            va_prob = net.predict_proba(Xva)
            te_pred_i = te_prob.argmax(axis=1)
            va_pred_i = va_prob.argmax(axis=1)
            te_pred_s = np.array([LABELS[i] for i in te_pred_i])
            va_pred_s = np.array([LABELS[i] for i in va_pred_i])

            mc = _eval_subset(te_clean["label"].values, te_pred_s[te_clean_mask], te_prob[te_clean_mask],
                              te_clean["seed_id"].values, n_boot=300)
            mp = _eval_subset(te["label"].values, te_pred_s, te_prob, te["seed_id"].values, n_boot=300)
            mv = _eval_subset(va["label"].values, va_pred_s, va_prob, va["seed_id"].values, n_boot=200)

            s_clean.append(mc); s_pert.append(mp); s_val.append(mv)
            fit_ts.append(fit_s); inf_ts.append(inf_s)
            va_probs_all.append(va_prob); te_probs_all.append(te_prob)
            dnn_trained[name].append((seed, net))
            seed_rows.append(dict(
                model=name, seed=seed, epochs_run=H["meta"]["epochs_run"], best_epoch=H["meta"]["best_epoch"],
                n_updates=H["meta"]["n_updates"], val_macro_f1=mv["macro_f1"],
                clean_accuracy=mc["accuracy"], clean_macro_f1=mc["macro_f1"], clean_weighted_f1=mc["weighted_f1"], clean_ovr_auc=mc["ovr_roc_auc_macro"],
                pert_accuracy=mp["accuracy"], pert_macro_f1=mp["macro_f1"], pert_weighted_f1=mp["weighted_f1"], pert_ovr_auc=mp["ovr_roc_auc_macro"],
                train_time_s=fit_s, inference_s_test=inf_s,
            ))

        # Store seed-42 predictions for confusion matrices & error analysis, mean-prob for OOS/ROC curves
        va_prob_mean = np.mean(va_probs_all, axis=0)
        te_prob_mean = np.mean(te_probs_all, axis=0)
        te_pred_s42 = np.array([LABELS[i] for i in te_probs_all[0].argmax(axis=1)])
        va_pred_s42 = np.array([LABELS[i] for i in va_probs_all[0].argmax(axis=1)])
        # Group-bootstrap CI computed over the seed-42 model (single run, not an ensemble) and also store mean-prob separately
        mc_ci = fast_group_bootstrap_ci(te_clean["label"].values, te_pred_s42[te_clean_mask], te_clean["seed_id"].values, n_boot=2000, seed=RANDOM_SEED)
        mp_ci = fast_group_bootstrap_ci(te["label"].values, te_pred_s42, te["seed_id"].values, n_boot=2000, seed=RANDOM_SEED)
        pred_store[name] = dict(val_scores=va_probs_all[0], test_scores=te_probs_all[0],
                                val_scores_mean=va_prob_mean, test_scores_mean=te_prob_mean,
                                val_pred=va_pred_s42, test_pred=te_pred_s42,
                                test_preds_by_seed=[np.array([LABELS[i] for i in p.argmax(axis=1)]) for p in te_probs_all],
                                score_type="proba")
        cm_store[name] = dict(
            clean=confusion_matrix(te_clean["label"].values, te_pred_s42[te_clean_mask], labels=LABELS).tolist(),
            perturbed=confusion_matrix(te["label"].values, te_pred_s42, labels=LABELS).tolist(),
        )
        auc_c_mean, auc_c_per = _ovr_auc(yte_i[te_clean_mask], te_probs_all[0][te_clean_mask])
        auc_p_mean, auc_p_per = _ovr_auc(yte_i, te_probs_all[0])
        for split_tag, am, ap in [("clean", auc_c_mean, auc_c_per), ("perturbed", auc_p_mean, auc_p_per)]:
            auc_per_class_rows.append(dict(model=name, eval_set=split_tag, score_type="proba_seed42", macro_auc=am, **ap))

        row = dict(
            model=name, family=spec["group"], n_seeds=len(SEEDS), score_type="proba",
            val_macro_f1_mean=float(np.mean([x["macro_f1"] for x in s_val])),
            clean_accuracy=float(np.mean([x["accuracy"] for x in s_clean])),
            clean_precision_macro=float(np.mean([x["precision_macro"] for x in s_clean])),
            clean_recall_macro=float(np.mean([x["recall_macro"] for x in s_clean])),
            clean_macro_f1=float(np.mean([x["macro_f1"] for x in s_clean])),
            clean_macro_f1_std=float(np.std([x["macro_f1"] for x in s_clean], ddof=0)),
            clean_ci95_lo=mc_ci[0], clean_ci95_hi=mc_ci[1],
            clean_weighted_f1=float(np.mean([x["weighted_f1"] for x in s_clean])),
            clean_ovr_auc=float(np.mean([x["ovr_roc_auc_macro"] for x in s_clean])),
            pert_accuracy=float(np.mean([x["accuracy"] for x in s_pert])),
            pert_precision_macro=float(np.mean([x["precision_macro"] for x in s_pert])),
            pert_recall_macro=float(np.mean([x["recall_macro"] for x in s_pert])),
            pert_macro_f1=float(np.mean([x["macro_f1"] for x in s_pert])),
            pert_macro_f1_std=float(np.std([x["macro_f1"] for x in s_pert], ddof=0)),
            pert_ci95_lo=mp_ci[0], pert_ci95_hi=mp_ci[1],
            pert_weighted_f1=float(np.mean([x["weighted_f1"] for x in s_pert])),
            pert_ovr_auc=float(np.mean([x["ovr_roc_auc_macro"] for x in s_pert])),
            train_time_s=float(np.mean(fit_ts)), train_time_std=float(np.std(fit_ts, ddof=0)),
            inference_s_test=float(np.mean(inf_ts)), inference_ms_per_query=1000.0 * float(np.mean(inf_ts)) / len(te),
            config_note=spec["note"],
        )
        summary_rows.append(row)
        print(f"  {name:20s} | val F1 {row['val_macro_f1_mean']:.3f} | clean F1 {row['clean_macro_f1']:.3f}+-{row['clean_macro_f1_std']:.3f} | "
              f"pert F1 {row['pert_macro_f1']:.3f}+-{row['pert_macro_f1_std']:.3f} | AUC(p) {row['pert_ovr_auc']:.3f} | "
              f"fit {row['train_time_s']:.2f}s inf {row['inference_ms_per_query']:.3f}ms/q")

    results_df = pd.DataFrame(summary_rows)
    results_df.to_csv(OUT / "final_results.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(OUT / "dnn_test_seeds.csv", index=False)
    pd.DataFrame(auc_per_class_rows).to_csv(OUT / "ovr_roc_auc_per_class.csv", index=False)
    json.dump(cm_store, open(OUT / "confusion_matrices.json", "w"), indent=2)

    # Save test predictions & scores for plotting/audit
    pred_out = te[["row_id", "seed_id", "label", "script_type", "mix_type", "is_variant", "tricky", "flag", "generation_method", "text", "text_norm"]].copy()
    for name in ml_names + [s["name"] for s in _dnn_specs()]:
        pred_out[f"pred_{_slug(name)}"] = pred_store[name]["test_pred"]
    pred_out.to_csv(OUT / "test_predictions.csv", index=False)

    # Save ROC curve coordinates for headline models (perturbed test)
    roc_data = {}
    for name in ["SVM", "Logistic Regression", "Random Forest", "Naive Bayes", "DNN-Best", "DNN-Adam-Reg (supp.)"]:
        sc = pred_store[name]["test_scores"]
        curves = {}
        for c, lab in enumerate(LABELS):
            fpr, tpr, _ = roc_curve((yte_i == c).astype(int), sc[:, c])
            curves[lab] = dict(fpr=np.round(fpr, 4).tolist(), tpr=np.round(tpr, 4).tolist(),
                               auc=float(roc_auc_score((yte_i == c).astype(int), sc[:, c])))
        roc_data[name] = curves
    json.dump(roc_data, open(OUT / "roc_curves.json", "w"))

    # Paired group-bootstrap vs SVM (reference = Stage 3 validation leader)
    pair_rows = []
    ref_p = pred_store["SVM"]["test_pred"]
    for name in ml_names + [s["name"] for s in _dnn_specs()]:
        if name == "SVM":
            continue
        p = pred_store[name]["test_pred"]
        d_pert, lo_p, hi_p = fast_paired_bootstrap_diff(te["label"].values, p, ref_p, te["seed_id"].values, n_boot=2000, seed=RANDOM_SEED)
        d_clean, lo_c, hi_c = fast_paired_bootstrap_diff(te_clean["label"].values, p[te_clean_mask], ref_p[te_clean_mask],
                                                         te_clean["seed_id"].values, n_boot=2000, seed=RANDOM_SEED)
        pair_rows.append(dict(
            model=name, ref="SVM",
            clean_diff=d_clean, clean_ci95_lo=lo_c, clean_ci95_hi=hi_c, clean_excludes_0=bool(lo_c > 0 or hi_c < 0),
            pert_diff=d_pert, pert_ci95_lo=lo_p, pert_ci95_hi=hi_p, pert_excludes_0=bool(lo_p > 0 or hi_p < 0),
            note="DNN rows use seed 42 predictions for paired resampling",
        ))
    pd.DataFrame(pair_rows).to_csv(OUT / "paired_bootstrap_vs_svm.csv", index=False)

    # ------------------------------------------------------------ 3. Robustness Study (a-e + SRC08)
    print("\nRunning robustness study...")

    # (a) Cross-script transfer: Devanagari <-> Romanized
    xscript_rows = []
    tr_dev = tr[tr.script_type == "devanagari"]
    tr_rom = tr[tr.script_type == "romanized"]
    te_rom_all = te[te.script_type == "romanized"]
    te_rom_clean = te_clean[te_clean.script_type == "romanized"]
    te_dev_all = te[te.script_type == "devanagari"]
    te_dev_clean = te_clean[te_clean.script_type == "devanagari"]
    print(f"  Cross-script groups: train_dev={len(tr_dev)} ({tr_dev.seed_id.nunique()} seeds, labels={tr_dev.label.nunique()}/7) "
          f"| train_rom={len(tr_rom)} ({tr_rom.seed_id.nunique()} seeds, labels={tr_rom.label.nunique()}/7) "
          f"| te_rom_clean={len(te_rom_clean)} | te_dev_clean={len(te_dev_clean)}")
    for direction, tr_s, te_c, te_a in [
        ("dev_to_rom", tr_dev, te_rom_clean, te_rom_all),
        ("rom_to_dev", tr_rom, te_dev_clean, te_dev_all),
    ]:
        present_labels = sorted(tr_s.label.unique())
        for mname, clf_fn, lvl in [
            ("SVM (char_wb 2-5)", lambda: _make_ml_estimator("SVM")[0], "char"),
            ("LR (char_wb 2-5)", lambda: _make_ml_estimator("Logistic Regression")[0], "char"),
            ("LR (word 1-2)", lambda: _make_ml_estimator("Logistic Regression")[0], "word"),
        ]:
            mod = _ml_pipe(clf_fn(), level=lvl, kind="tfidf", min_df=1)
            mod.fit(tr_s["text_norm"], tr_s["label"])
            for tag, te_s in [("clean", te_c), ("perturbed", te_a)]:
                pr = mod.predict(te_s["text_norm"])
                m = metrics(te_s["label"].values, pr)
                lo, hi = fast_group_bootstrap_ci(te_s["label"].values, pr, te_s["seed_id"].values, n_boot=1000, seed=RANDOM_SEED)
                n_g = int(te_s.seed_id.nunique())
                xscript_rows.append(dict(
                    direction=direction, model=mname, eval_set=tag,
                    n_train_rows=len(tr_s), n_train_seeds=int(tr_s.seed_id.nunique()), n_train_labels=len(present_labels),
                    n_test_rows=len(te_s), n_test_seeds=n_g,
                    accuracy=m["accuracy"], macro_f1=m["macro_f1"], ci95_lo=lo, ci95_hi=hi,
                    weighted_f1=m["weighted_f1"],
                    exploratory=True,
                    note="Scripts not unified; Dev train has fewer seeds; exploratory only",
                ))
    pd.DataFrame(xscript_rows).to_csv(OUT / "robustness_cross_script.csv", index=False)

    # (b) Word vs character features on code-mixed, English, Hindi, clean, and misspelled (spellvar_auto) queries
    wc_rows = []
    slices_b = [
        ("clean_all", te_clean),
        ("pert_all", te),
        ("code_mixed_clean", te_clean[te_clean.mix_type == "code_mixed"]),
        ("code_mixed_pert", te[te.mix_type == "code_mixed"]),
        ("english_clean", te_clean[te_clean.mix_type == "english"]),
        ("hindi_clean", te_clean[te_clean.mix_type == "hindi"]),
        ("spellvar_auto", te[te.generation_method == "spellvar_auto"]),
        ("translit_auto", te[te.generation_method == "translit_auto"]),
    ]
    for kind in ("tfidf", "bow"):
        for lvl in ("word", "char"):
            for mname in ("Logistic Regression", "SVM"):
                if mname == "SVM":
                    # gamma='scale' avoids penalising unnormalised BoW counts with the TF-IDF-tuned gamma=0.3
                    clf = SVC(C=10, kernel="rbf", gamma="scale", random_state=RANDOM_SEED)
                else:
                    clf, _ = _make_ml_estimator(mname)
                mod = _ml_pipe(clf, level=lvl, kind=kind, min_df=2)
                mod.fit(tr["text_norm"], tr["label"])
                all_p = mod.predict(te["text_norm"])
                p_map = dict(zip(te["row_id"], all_p))
                for sname, sub in slices_b:
                    if len(sub) == 0:
                        continue
                    pr = sub["row_id"].map(p_map).values
                    n_g = int(sub.seed_id.nunique())
                    mf1 = f1_score(sub["label"].values, pr, average="macro", labels=LABELS, zero_division=0)
                    acc = float(np.mean(sub["label"].values == pr))
                    wc_rows.append(dict(
                        kind=kind, level=lvl, model=f"{mname} (g=scale)" if mname == "SVM" else mname, slice=sname,
                        n_rows=len(sub), n_seed_groups=n_g, n_labels_present=int(sub.label.nunique()),
                        accuracy=acc, macro_f1=mf1, exploratory=bool(n_g < MIN_GROUPS_CONFIRMATORY),
                    ))
    pd.DataFrame(wc_rows).to_csv(OUT / "robustness_word_vs_char.csv", index=False)

    # (c) Subgroup metrics on script_type, mix_type, short (<4 tokens), unseen-vocab (OOV), tricky, flag
    tok_counts_te = te["text_norm"].map(lambda s: len(tokenize(s)))
    oov_counts_te = te["text_norm"].map(lambda s: sum(1 for tok in tokenize(s) if tok not in train_vocab))
    te_meta = te.copy()
    te_meta["n_tokens"] = tok_counts_te
    te_meta["n_oov"] = oov_counts_te
    te_meta["is_short"] = te_meta["n_tokens"] < 4
    te_meta["has_oov"] = te_meta["n_oov"] >= 1
    te_meta["oov_bin"] = pd.Series(np.where(te_meta["n_oov"] == 0, "0_oov", np.where(te_meta["n_oov"] == 1, "1_oov", "2plus_oov")))

    subgroups_c = [
        ("script_type", "romanized"), ("script_type", "devanagari"),
        ("mix_type", "hindi"), ("mix_type", "english"), ("mix_type", "code_mixed"),
        ("length", "short_lt4"), ("length", "normal_ge4"),
        ("oov", "has_oov"), ("oov", "all_seen"),
        ("oov_bin", "0_oov"), ("oov_bin", "1_oov"), ("oov_bin", "2plus_oov"),
        ("tricky", "Y"), ("tricky", "N"),
        ("flag", "multi_intent"), ("flag", "ambiguous"),
    ]
    sub_rows = []
    headline_models = ["SVM", "Logistic Regression", "Random Forest", "Naive Bayes", "DNN-Best", "DNN-Adam-Reg (supp.)"]
    for group_col, val in subgroups_c:
        if group_col == "length":
            mask_all = (te_meta["is_short"] if val == "short_lt4" else ~te_meta["is_short"]).to_numpy()
        elif group_col == "oov":
            mask_all = (te_meta["has_oov"] if val == "has_oov" else ~te_meta["has_oov"]).to_numpy()
        elif group_col == "tricky":
            mask_all = (te_meta["tricky"].str.upper() == "Y").to_numpy() if val == "Y" else (te_meta["tricky"].str.upper() != "Y").to_numpy()
        else:
            mask_all = (te_meta[group_col] == val).to_numpy()

        for eval_tag, base_mask in [("clean", te_clean_mask), ("perturbed", np.ones(len(te), dtype=bool))]:
            m_use = mask_all & base_mask
            sub_df = te_meta[m_use]
            n_g = int(sub_df.seed_id.nunique()) if len(sub_df) else 0
            if len(sub_df) == 0:
                continue
            n_lab = int(sub_df.label.nunique())
            present = sorted(sub_df.label.unique())
            for name in headline_models:
                pr = pred_store[name]["test_pred"][m_use]
                acc = float(np.mean(sub_df["label"].values == pr))
                mf1_present = f1_score(sub_df["label"].values, pr, labels=present, average="macro", zero_division=0)
                wf1 = f1_score(sub_df["label"].values, pr, average="weighted", zero_division=0)
                sub_rows.append(dict(
                    model=name, eval_set=eval_tag, subgroup_type=group_col, subgroup=val,
                    n_rows=len(sub_df), n_seed_groups=n_g, n_labels_present=n_lab,
                    accuracy=acc, macro_f1_present_labels=mf1_present, weighted_f1=wf1,
                    exploratory=bool(n_g < MIN_GROUPS_CONFIRMATORY or n_lab < N_CLASSES),
                ))
    pd.DataFrame(sub_rows).to_csv(OUT / "robustness_subgroups.csv", index=False)

    # (d) Synthetic perturbation test set (evaluation only; independent of spell_map)
    pert_df = make_perturbation_suite(te_clean, seed=RANDOM_SEED)
    pert_df.to_csv(OUT / "synthetic_perturbation_test.csv", index=False)
    pert_rows = []
    # Also verify casing invariance without lowercasing vs with lowercasing
    no_lower_texts = pert_df[pert_df.perturbation == "random_casing"]["text_perturbed"].map(lambda s: normalize(s, lower=False))
    for pname, g in pert_df.groupby("perturbation", sort=False):
        X_g = dnn_transform(g["text_norm"])
        for name in headline_models:
            if name in ml_models:
                pr = ml_models[name].predict(g["text_norm"])
            else:
                # seed-42 network for consistency with clean/perturbed breakdown
                pr = np.array([LABELS[i] for i in dnn_trained[name][0][1].predict(X_g)])
            m = metrics(g["label"].values, pr)
            lo, hi = fast_group_bootstrap_ci(g["label"].values, pr, g["seed_id"].values, n_boot=1000, seed=RANDOM_SEED)
            pert_rows.append(dict(
                model=name, perturbation=pname, n_rows=len(g), n_seed_groups=int(g.seed_id.nunique()),
                accuracy=m["accuracy"], macro_f1=m["macro_f1"], ci95_lo=lo, ci95_hi=hi, weighted_f1=m["weighted_f1"],
                label="synthetic_eval_only",
            ))
        # Extra check: SVM without lowercasing on random_casing
        if pname == "random_casing":
            pr_nolow = ml_models["SVM"].predict(no_lower_texts)
            m_nl = metrics(g["label"].values, pr_nolow)
            pert_rows.append(dict(
                model="SVM (if lower=False)", perturbation=pname, n_rows=len(g), n_seed_groups=int(g.seed_id.nunique()),
                accuracy=m_nl["accuracy"], macro_f1=m_nl["macro_f1"], ci95_lo=np.nan, ci95_hi=np.nan,
                weighted_f1=m_nl["weighted_f1"], label="ablation_casing_check",
            ))
    pd.DataFrame(pert_rows).to_csv(OUT / "robustness_perturbations.csv", index=False)

    # (e) Out-of-scope handling: confidence threshold tuned on VALIDATION only
    # Use probability models: Logistic Regression, DNN-Best, DNN-Adam-Reg (supp.)
    oos_idx = LAB2IDX["out_of_scope"]
    oos_curve_rows = []
    oos_selected_rows = []
    thresholds = np.round(np.arange(0.15, 0.96, 0.05), 2)
    for name in ["Logistic Regression", "Random Forest", "Naive Bayes", "DNN-Best", "DNN-Adam-Reg (supp.)"]:
        vp = pred_store[name]["val_scores"]
        tp = pred_store[name]["test_scores"]
        va_max = vp.max(axis=1); va_arg = vp.argmax(axis=1)
        te_max = tp.max(axis=1); te_arg = tp.argmax(axis=1)

        # In-scope rows for abstention routing: reject if max_p < tau OR predicted OOS
        va_y = va["label"].map(LAB2IDX).to_numpy()
        te_y = yte_i
        # Binary OOS detection AUC using (1 - max_in_scope_prob) and P(out_of_scope)
        in_scope_cols = [i for i in range(N_CLASSES) if i != oos_idx]
        va_is_oos = (va_y == oos_idx).astype(int)
        te_is_oos = (te_y == oos_idx).astype(int)
        oos_auc_val_p = float(roc_auc_score(va_is_oos, vp[:, oos_idx]))
        oos_auc_test_p = float(roc_auc_score(te_is_oos, tp[:, oos_idx]))
        oos_auc_test_maxp = float(roc_auc_score(te_is_oos, 1.0 - tp[:, in_scope_cols].max(axis=1)))

        best_tau, best_val_score = 0.0, -1.0
        for tau in thresholds:
            # Coverage = fraction answered (max_p >= tau)
            for tag, maxp, arg, yt, is_c in [
                ("val", va_max, va_arg, va_y, np.ones(len(va_y), dtype=bool)),
                ("test_perturbed", te_max, te_arg, te_y, np.ones(len(te_y), dtype=bool)),
                ("test_clean", te_max, te_arg, te_y, te_clean_mask),
            ]:
                acc_mask = (maxp >= tau) & is_c
                cov = float(acc_mask.sum() / is_c.sum())
                ans_acc = float(np.mean(arg[acc_mask] == yt[acc_mask])) if acc_mask.sum() > 0 else float("nan")
                # Fallback routing: anything below tau is routed to out_of_scope
                routed = np.where(maxp >= tau, arg, oos_idx)[is_c]
                routed_f1 = f1_score(yt[is_c], routed, average="macro", zero_division=0)
                oos_f1 = f1_score((yt[is_c] == oos_idx).astype(int), (routed == oos_idx).astype(int), zero_division=0)
                oos_curve_rows.append(dict(
                    model=name, eval_set=tag, threshold=float(tau),
                    coverage=cov, selective_accuracy=ans_acc, n_answered=int(acc_mask.sum()),
                    routed_macro_f1=float(routed_f1), oos_binary_f1=float(oos_f1),
                ))
                # Pre-registered threshold rule on VAL only: highest routed_macro_f1 (coverage >= 0.70)
                if tag == "val" and cov >= 0.70 and routed_f1 > best_val_score:
                    best_val_score = float(routed_f1)
                    best_tau = float(tau)

        # Evaluate chosen val tau on test
        for tag, maxp, arg, yt, is_c in [
            ("val", va_max, va_arg, va_y, np.ones(len(va_y), dtype=bool)),
            ("test_perturbed", te_max, te_arg, te_y, np.ones(len(te_y), dtype=bool)),
            ("test_clean", te_max, te_arg, te_y, te_clean_mask),
        ]:
            acc_mask = (maxp >= best_tau) & is_c
            routed = np.where(maxp >= best_tau, arg, oos_idx)[is_c]
            oos_selected_rows.append(dict(
                model=name, selected_tau_val=best_tau, eval_set=tag,
                coverage=float(acc_mask.sum() / is_c.sum()),
                selective_accuracy=float(np.mean(arg[acc_mask] == yt[acc_mask])) if acc_mask.sum() else float("nan"),
                raw_macro_f1=float(f1_score(yt[is_c], arg[is_c], average="macro", zero_division=0)),
                routed_macro_f1=float(f1_score(yt[is_c], routed, average="macro", zero_division=0)),
                oos_binary_f1=float(f1_score((yt[is_c] == oos_idx).astype(int), (routed == oos_idx).astype(int), zero_division=0)),
                oos_auc_p_oos=oos_auc_val_p if tag == "val" else oos_auc_test_p,
                oos_auc_1_minus_max_inscope=oos_auc_test_maxp if tag != "val" else float(roc_auc_score(va_is_oos, 1.0 - vp[:, in_scope_cols].max(axis=1))),
            ))
    pd.DataFrame(oos_curve_rows).to_csv(OUT / "oos_coverage_accuracy.csv", index=False)
    pd.DataFrame(oos_selected_rows).to_csv(OUT / "oos_selected_threshold.csv", index=False)

    # (f) External FAQ evaluation set (SRC08, deduplicated)
    ext_path = DATA / "processed" / "external_eval.csv"
    ext_rows = []
    if ext_path.exists():
        ext = pd.read_csv(ext_path, dtype=str, keep_default_na=False)
        ds_norm = set(df["text_norm"])
        ext["text_norm"] = ext["text"].map(normalize)
        dup_mask = ext["text_norm"].isin(ds_norm)
        ext_dedup = ext[~dup_mask].reset_index(drop=True)
        present6 = sorted(ext_dedup["label_intended"].unique())
        X_ext = dnn_transform(ext_dedup["text_norm"])
        ext_preds_save = ext_dedup[["text", "label_intended", "url", "flag"]].copy()
        for name in ml_names + ["DNN-Best", "DNN-Adam-Reg (supp.)"]:
            if name in ml_models:
                pr = ml_models[name].predict(ext_dedup["text_norm"])
            else:
                pr = np.array([LABELS[i] for i in dnn_trained[name][0][1].predict(X_ext)])
            acc = float(np.mean(ext_dedup["label_intended"].values == pr))
            mf1_6 = float(f1_score(ext_dedup["label_intended"].values, pr, labels=present6, average="macro", zero_division=0))
            n_oos = int((pr == "out_of_scope").sum())
            per_rec = {f"recall_{c}": float(recall_score((ext_dedup["label_intended"].values == c).astype(int), (pr == c).astype(int), zero_division=0))
                       for c in present6}
            ext_rows.append(dict(
                model=name, n_raw=len(ext), n_dups_removed=int(dup_mask.sum()), n_eval=len(ext_dedup),
                accuracy=acc, macro_f1_6class=mf1_6, predicted_oos=n_oos,
                note="English-only, keyword-rule labels (circular), no out_of_scope, fees n=7",
                **per_rec,
            ))
            ext_preds_save[f"pred_{_slug(name)}"] = pr
        pd.DataFrame(ext_rows).to_csv(OUT / "external_eval_results.csv", index=False)
        ext_preds_save.to_csv(OUT / "external_eval_predictions.csv", index=False)
        print(f"  External SRC08: {len(ext)} raw, {int(dup_mask.sum())} duplicate dropped, {len(ext_dedup)} evaluated.")

    # ------------------------------------------------------------ 4. Error analysis (clean test seeds, >=15 errors)
    err_df = te_clean.copy()
    err_df["n_tokens"] = err_df["text_norm"].map(lambda s: len(tokenize(s)))
    err_df["n_oov"] = err_df["text_norm"].map(lambda s: sum(1 for tok in tokenize(s) if tok not in train_vocab))
    err_df["pred_svm"] = pred_store["SVM"]["test_pred"][te_clean_mask]
    err_df["pred_lr"] = pred_store["Logistic Regression"]["test_pred"][te_clean_mask]
    err_df["pred_dnn_best"] = pred_store["DNN-Best"]["test_pred"][te_clean_mask]
    err_df["dnn_best_conf"] = pred_store["DNN-Best"]["test_scores"][te_clean_mask].max(axis=1)
    err_df["svm_wrong"] = err_df["pred_svm"] != err_df["label"]
    err_df["dnn_wrong"] = err_df["pred_dnn_best"] != err_df["label"]
    any_err = err_df[err_df["svm_wrong"] | err_df["dnn_wrong"]].copy()
    any_err.to_csv(OUT / "error_analysis_all_clean.csv", index=False)
    # Also save perturbed errors count summary
    pert_err_summary = []
    for name in headline_models:
        p = pred_store[name]["test_pred"]
        pert_err_summary.append(dict(
            model=name,
            clean_errors=int((p[te_clean_mask] != te_clean["label"].values).sum()),
            clean_total=int(te_clean_mask.sum()),
            pert_errors=int((p != te["label"].values).sum()),
            pert_total=len(te),
        ))
    pd.DataFrame(pert_err_summary).to_csv(OUT / "error_counts.csv", index=False)
    print(f"  Error analysis pool (clean test seeds where SVM or DNN-Best wrong): {len(any_err)} queries "
          f"(SVM wrong: {int(err_df.svm_wrong.sum())}, DNN-Best wrong: {int(err_df.dnn_wrong.sum())})")

    print(f"\nStage 6 complete in {time.perf_counter() - t_all:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()

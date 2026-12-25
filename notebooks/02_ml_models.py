# %% [markdown]
# # Notebook 02: traditional ML models and hyper-parameter tuning (Task 4)
# Six models on the Stage-2 feature set (TF-IDF char_wb 2-5, fitted on train inside every CV fold via a Pipeline). Hyper-parameters are tuned with **StratifiedGroupKFold(5, shuffle, seed 42), grouped by `seed_id`, on the train split only** (selection metric: macro-F1). Each tuned model is then scored **once on val** (95% group-bootstrap CI), next to an untuned default on the same features. **The test split is not used in this notebook** (Stage 6 refits the best parameters on train and scores test once). Labels are the pre-review drafting labels; the data is synthetic.
# The search code is `src/ml_search.py` (sklearn `GridSearchCV` / `RandomizedSearchCV` are allowed for Task 4; the scratch-DNN tuner in Stage 5 is separate and hand-written). Section 2 runs every search from scratch (about 7 minutes on one CPU) and saves the results to `results/ml/`.

# %%
import sys, json, platform
sys.path.insert(0, "../src")
import numpy as np, pandas as pd, sklearn
import matplotlib.pyplot as plt
from schema import RESULTS, LABELS
from splits import load_dataset
from evaluation import paired_bootstrap_diff
import ml_search as M
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})
FIG = RESULTS / "figures"
def save(fig, name): fig.tight_layout(); fig.savefig(FIG / name, dpi=150); plt.show()
df = load_dataset(); tr, va = df[df.split == "train"], df[df.split == "val"]
print(f"python {platform.python_version()} | sklearn {sklearn.__version__} | train {len(tr)} rows / {tr.seed_id.nunique()} seeds, val {len(va)} rows / {va.seed_id.nunique()} seeds | features: {M.feature_cfg()}")
print("CV: StratifiedGroupKFold, %d folds, shuffle, seed %d, groups = seed_id, train split only" % (M.N_FOLDS_CV, M.SEED))

# %% [markdown]
# ## 1. Models and search spaces

# %%
for name, (est, space, n_iter) in M.SPACES.items():
    print(f"\n{name}: {est!r}\n  search = {'exhaustive grid' if n_iter is None else f'random search, n_iter={n_iter}'}\n  space  = {space}")

# %% [markdown]
# ## 2. Training and hyper-parameter search
# The search function from `src/ml_search.py` is printed first, then run once per model. Each run prints every candidate it cross-validated.

# %%
import inspect
print(inspect.getsource(M.pipe)); print(inspect.getsource(M.run_model))

# %%
def tune(name):
    r = M.run_model(name, df, force=True)          # force=True: fit now, do not load saved results
    c = pd.read_csv(M.OUT / f"cv_{M._slug(name)}.csv").sort_values("rank_test_macro_f1")
    cols = [k for k in c.columns if k.startswith("param_")] + ["mean_train_macro_f1", "mean_test_macro_f1", "std_test_macro_f1", "rank_test_macro_f1"]
    print(f"{name}: {r['search']} search, {r['n_candidates']} candidates x {r['cv_folds']} folds = {r['n_fits']} fits in {r['search_wall_s']:.0f} s")
    print(c[cols].round(4).to_string(index=False))
    print(f"\nbest: {r['best_params']}\nCV macro-F1 {r['cv_macro_f1_mean']:.3f} +- {r['cv_macro_f1_std']:.3f} | val macro-F1 {r['val_macro_f1']:.3f} | untuned default val {r['default_val_macro_f1']:.3f}")
    return r
R = {}

# %% [markdown]
# ### Logistic Regression

# %%
R["Logistic Regression"] = tune("Logistic Regression")

# %% [markdown]
# ### SVM

# %%
R["SVM"] = tune("SVM")

# %% [markdown]
# ### KNN

# %%
R["KNN"] = tune("KNN")

# %% [markdown]
# ### Decision Tree

# %%
R["Decision Tree"] = tune("Decision Tree")

# %% [markdown]
# ### Random Forest

# %%
R["Random Forest"] = tune("Random Forest")

# %% [markdown]
# ### Naive Bayes

# %%
R["Naive Bayes"] = tune("Naive Bayes")

# %% [markdown]
# ## 3. Comparison of the tuned models

# %%
R = pd.DataFrame([R[n] for n in M.SPACES]).set_index("model")
dummy = M.run_dummy(df, force=True)
show = R[["search", "n_candidates", "n_fits", "cv_macro_f1_mean", "cv_macro_f1_std", "cv_train_macro_f1_mean", "val_macro_f1", "val_macro_f1_ci_lo", "val_macro_f1_ci_hi",
          "val_accuracy", "val_weighted_f1", "val_clean_macro_f1", "default_val_macro_f1", "train_fit_s", "inference_ms_per_query", "search_wall_s"]].round(3)
print(show.to_string()); print("\nbest parameters:"); [print(f"  {n}: {r['best_params']}") for n, r in R.iterrows()]
print("\nmajority-class baseline val:", {k: round(v, 3) for k, v in dummy["most_frequent"].items()}, "\nstratified-random baseline val:", {k: round(v, 3) for k, v in dummy["stratified"].items()})
R.drop(columns=["best_params"]).round(4).to_csv(RESULTS / "ml_summary.csv")

# %% [markdown]
# `val_macro_f1` is over all val rows (seeds + variants, "perturbed"); `val_clean_macro_f1` is over val seeds only (168 queries, so noisy). `cv_train_macro_f1_mean` is the in-fold training score (gap to CV = overfitting signal). Timings are single runs on 1 shared CPU (train fit = vectorizer + classifier on the full train split; inference includes vectorising).

# %%
# is the chosen value on the edge of its grid? (an edge optimum means the grid may be too narrow)
def edge_report():
    out = []
    for n, (est, space, _) in M.SPACES.items():
        sp = space if isinstance(space, list) else [space]
        vals = {}
        for d in sp:
            for k, v in d.items(): vals.setdefault(k, []).extend(v)
        for k, v in R.loc[n, "best_params"].items():
            cand = [x for x in dict.fromkeys(vals.get(k, [])) if isinstance(x, (int, float)) and x is not None]
            if len(cand) >= 3 and isinstance(v, (int, float)) and v in (min(cand), max(cand)):
                out.append(f"{n}: {k}={v} is the {'smallest' if v == min(cand) else 'largest'} value tried {sorted(cand)}")
    return out
print("\n".join(edge_report()) or "no best value on a grid edge")

# %%
# paired comparison on val against the model with the best CV score (same val rows, seed groups resampled together)
best_name = R.cv_macro_f1_mean.idxmax(); print("best CV model:", best_name)
P = {n: pd.read_csv(M.OUT / f"valpred_{M._slug(n)}.csv") for n in M.SPACES}
assert all((P[n].row_id.values == P[best_name].row_id.values).all() for n in P)
g = va.set_index("row_id").loc[P[best_name].row_id, "seed_id"].values
cmp_ = []
for n in M.SPACES:
    if n == best_name: continue
    d, lo, hi = paired_bootstrap_diff(P[n].y_true, P[n].y_pred, P[best_name].y_pred, g, n_boot=300)
    cmp_.append(dict(model=n, val_macro_f1_minus_best=round(d, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3), within_noise=bool(lo <= 0 <= hi)))
print(pd.DataFrame(cmp_).to_string(index=False))

# %%
top3 = []
for n in M.SPACES:
    c = pd.read_csv(M.OUT / f"cv_{M._slug(n)}.csv").sort_values("rank_test_macro_f1").head(3)
    top3.append(dict(model=n, top3_cv_macro_f1=" / ".join(f"{a:.3f}" for a in c.mean_test_macro_f1), top3_cv_std=" / ".join(f"{a:.3f}" for a in c.std_test_macro_f1)))
print(pd.DataFrame(top3).to_string(index=False))

# %%
order = R.sort_values("val_macro_f1", ascending=False).index.tolist()
fig, ax = plt.subplots(figsize=(8.5, 3.8)); x = np.arange(len(order)); w = .38
ax.bar(x - w / 2, R.loc[order, "cv_macro_f1_mean"], w, yerr=R.loc[order, "cv_macro_f1_std"], capsize=3, label="CV macro-F1 (train, 5 grouped folds, mean+-std)", color="#2b6cb0")
v = R.loc[order]; ax.bar(x + w / 2, v.val_macro_f1, w, yerr=[v.val_macro_f1 - v.val_macro_f1_ci_lo, v.val_macro_f1_ci_hi - v.val_macro_f1], capsize=3, label="val macro-F1 (95% group-bootstrap CI)", color="#dd6b20")
ax.axhline(dummy["stratified"]["macro_f1"], color="gray", ls=":", label="stratified-random baseline")
ax.set_xticks(x); ax.set_xticklabels(order, rotation=20); ax.set_ylim(0, 1); ax.set_ylabel("macro-F1"); ax.legend(fontsize=7, loc="lower left"); ax.set_title("Tuned traditional models: CV vs val")
save(fig, "07_ml_cv_vs_val.png")

# %% [markdown]
# ## 4. Hyper-parameter sensitivity (from the CV results; best CV macro-F1 over the other parameters)

# %%
def srt(vs):
    def key(v):
        try: return (0, float(v))
        except ValueError: return (1, 0.0)
    return sorted(vs, key=key)
PANELS = {"Logistic Regression": ("param_clf__C", None), "SVM": ("param_clf__C", "param_clf__kernel"), "KNN": ("param_clf__n_neighbors", "param_clf__weights"),
          "Decision Tree": ("param_clf__max_depth", "param_clf__criterion"), "Random Forest": ("param_clf__max_depth", "param_clf__n_estimators"), "Naive Bayes": ("param_clf__alpha", "param_clf")}
fig, axs = plt.subplots(2, 3, figsize=(13, 6.5))
for a, (n, (xc, hc)) in zip(axs.ravel(), PANELS.items()):
    c = pd.read_csv(M.OUT / f"cv_{M._slug(n)}.csv"); c[xc] = c[xc].astype(str)
    if hc: c[hc] = c[hc].astype(str).str.replace("()", "", regex=False)
    xs = srt(c[xc].dropna().unique()); xs = [s for s in xs if s != "nan"]
    for h, gg in (c.groupby(hc) if hc else [("all", c)]):
        s = gg.groupby(xc).mean_test_macro_f1.max().reindex(xs); a.plot(range(len(xs)), s.values, "o-", label=str(h))
    a.set_xticks(range(len(xs))); a.set_xticklabels(xs, rotation=30, fontsize=7); a.set_title(n); a.set_xlabel(xc.replace("param_clf__", "")); a.set_ylabel("CV macro-F1")
    if hc: a.legend(fontsize=6)
save(fig, "08_ml_hyperparameter_sensitivity.png")

# %% [markdown]
# ## Findings (Stage 3, from the outputs above)
# - **Ranking (CV macro-F1, train, 5 grouped folds):** SVM 0.818 +- 0.026, Logistic Regression 0.816 +- 0.015, Naive Bayes 0.761 +- 0.031, Random Forest 0.759 +- 0.031, KNN 0.701 +- 0.025, Decision Tree 0.655 +- 0.042. Val macro-F1: SVM 0.796, LR 0.787, RF 0.754, NB 0.746, KNN 0.680, DT 0.664 (CIs about +-0.06; majority-class baseline 0.037).
# - **What is and is not resolved (paired val differences vs SVM):** LR -0.010 and RF -0.042 are within noise; NB -0.050 (CI -0.099 to -0.004) is borderline; KNN -0.117 and DT -0.132 are clearly lower. So the top pair (SVM, LR) cannot be separated, and the claim that the linear/kernel models beat trees and KNN on this data is supported, but a finer ordering is not. Val clean-seed macro-F1 (168 queries) is 0.005-0.020 below the all-rows value for every model, which is inside the noise.
# - **Tuning effect (val, tuned vs untuned default):** KNN +0.164 (default k=5 gives 0.516; tuned k=31 with distance weights 0.680), NB +0.030, LR +0.013; SVM -0.018, RF -0.009, DT -0.007. Selection was done on CV only and was not changed after seeing val; the negative differences are inside the noise band and mean that tuning did not help those three here.
# - **Overfitting:** in-fold training macro-F1 is 1.000 for LR, SVM and KNN, 0.994 for RF, 0.960 for NB and 0.840 for DT, against CV 0.66-0.82: the high-dimensional char n-gram space is easy to fit perfectly, so the train-CV gap is large for every model.
# - **Cost:** the SVM and Random Forest searches take by far the longest; SVM is also the slowest at inference. Exact times are in the outputs above.
# - **Limitations:** the SVM grid was cut from 26 to 10 candidates to keep the runtime manageable, and its best gamma (0.3) is the smaller of the two values tried; the Decision Tree optimum sits on the edge of its grid (min_samples_leaf=10, max_depth=40) and was not widened; DT and RF use random search with 20 and 10 candidates; all models share the Stage-2 feature set, so no per-model feature tuning was done; CV std 0.015-0.042 means small gaps are noise. Data is synthetic and labels are pre-review drafting labels.

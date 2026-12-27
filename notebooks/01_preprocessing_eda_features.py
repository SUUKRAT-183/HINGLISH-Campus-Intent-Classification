# %% [markdown]
# # Notebook 01: data cleaning, EDA, preprocessing, features (Tasks 2 and 3)
# Hinglish campus helpdesk intent classification (7 labels). **Labels are the LLM drafting labels: 166 of 1,133 seeds were human-reviewed, the rest checked against the annotation guide** (variants were spot-checked informally; kappa was not measured). The data is synthetic (LLM-drafted seeds + program-generated variants).
# Rules used here: everything is fitted on **train only**; choices are scored on **val only**; the **test split is not used for any decision** in this notebook (the leakage check only looks at test *seeds* vs train, which is data QA, not model selection). Seed 42. Runs top to bottom from `data/processed/dataset.csv` (heavy cells cache CSVs in `results/cache/`; set `FORCE=True` to recompute).

# %%
import sys, json, time, platform
sys.path.insert(0, "../src")
import numpy as np, pandas as pd, scipy, sklearn, matplotlib
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from schema import DATA, RESULTS, LABELS, RANDOM_SEED
from textutils import dedupe_key, script_profile, pii_hits
from preprocess import normalize, tokenize, remove_stopwords, prepare_query, InvalidQuery
from splits import load_dataset, leakage_report, N_FOLDS
from features import make_vectorizer, make_reducer, build_features
import stage2_experiments as S2

FORCE = False
FIG = RESULTS / "figures"; FIG.mkdir(exist_ok=True)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 70)
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, dpi=150); plt.show()
summary = {"seed": RANDOM_SEED}
T0 = time.perf_counter()
print(f"python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | sklearn {sklearn.__version__} | matplotlib {matplotlib.__version__}")

# %% [markdown]
# ## 1. Missing values, duplicates, inconsistent data

# %%
raw = pd.read_csv(DATA / "processed" / "dataset.csv", dtype=str, keep_default_na=False)
print("shape", raw.shape, "| unique seed_id", raw.seed_id.nunique(), "| unique row_id", raw.row_id.nunique())
req = ["text", "label", "script_type", "mix_type", "seed_id", "row_id"]
print("empty REQUIRED fields:", raw[req].eq("").sum().to_dict())
e = raw.eq("").sum(); print("empty optional fields (structural, e.g. parent_row_id is empty for seeds):", e[e > 0].to_dict())

raw["dk"] = raw.text.map(dedupe_key)
g = raw.groupby("dk")
n_exact_dup_keys = int((g.size() > 1).sum())
n_conflict = int((g.label.nunique() > 1).sum())
n_bad_label = int((~raw.label.isin(LABELS)).sum())
n_label_ne_intended = int((raw.label != raw.label_intended).sum())
n_script_mismatch = int((raw.text.map(lambda t: script_profile(t)[0]) != raw.script_type).sum())
n_pii = int(raw.text.map(lambda t: bool(pii_hits(t))).sum())
def _bad(t):
    try: prepare_query(t); return False
    except InvalidQuery: return True
n_invalid = int(raw.text.map(_bad).sum())
checks = {"exact_duplicate_text_keys": n_exact_dup_keys, "same_text_conflicting_labels": n_conflict, "labels_outside_the_7": n_bad_label,
          "label_differs_from_label_intended": n_label_ne_intended, "script_type_disagrees_with_letters": n_script_mismatch,
          "rows_with_PII_pattern": n_pii, "rows_rejected_by_prepare_query": n_invalid, "duplicate_row_id": int(raw.row_id.duplicated().sum())}
print(json.dumps(checks, indent=1))
print("duplicate texts per dedupe_key (case/punctuation-insensitive); rows sharing a key:\n", g.size()[g.size() > 1].head(8).to_string() if n_exact_dup_keys else "none")

# %%
# near duplicates among SEEDS (different seed_id, char 3-4gram cosine >= 0.9) -> possible label conflicts / leakage sources
seeds_raw = raw[raw.parent_row_id == ""].reset_index(drop=True)
v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4)).fit(seeds_raw.text.map(normalize))
M = v.transform(seeds_raw.text.map(normalize)); S = (M @ M.T).toarray(); np.fill_diagonal(S, 0)
ii, jj = np.where(np.triu(S >= 0.9))
pairs = pd.DataFrame(dict(a=seeds_raw.text.values[ii], la=seeds_raw.label.values[ii], b=seeds_raw.text.values[jj], lb=seeds_raw.label.values[jj], cos=S[ii, jj]))
print("seed pairs with cosine >= 0.9:", len(pairs), "| of which with DIFFERENT labels:", int((pairs.la != pairs.lb).sum()))
print(pairs.sort_values("cos", ascending=False).head(8).to_string(index=False) if len(pairs) else "")
summary["integrity"] = dict(checks, near_dup_seed_pairs_cos_ge_0_9=len(pairs), near_dup_pairs_with_different_labels=int((pairs.la != pairs.lb).sum()) if len(pairs) else 0)

# %% [markdown]
# **Cleaning decision.** Stage 1 already de-duplicated and validated the data (exact duplicates, PII patterns, controlled vocabularies). The checks above are re-run here as a regression test; the decision about any non-zero count is made from the printed numbers. Nothing is dropped silently: `data/processed/dataset.csv` is used as is, and any row that `prepare_query` rejects at inference time raises `InvalidQuery` instead of reaching a model.

# %% [markdown]
# ## 2. Class distribution and descriptive statistics

# %%
df = load_dataset()
df["n_chars"] = df.text.str.len(); df["n_tok"] = df.text_norm.map(lambda t: len(tokenize(t)))
seeds = df[~df.is_variant]
tab = pd.DataFrame({"rows": df.label.value_counts(), "seeds": seeds.label.value_counts()}).reindex(LABELS)
tab["row_share_%"] = (100 * tab.rows / tab.rows.sum()).round(1)
print(tab.to_string()); print("imbalance ratio (max rows / min rows):", round(tab.rows.max() / tab.rows.min(), 2), "| variants per seed:", round(len(df) / df.seed_id.nunique(), 2), "| variant share:", round(df.is_variant.mean(), 3))
summary["class_rows"] = tab.rows.to_dict(); summary["imbalance_ratio"] = float(tab.rows.max() / tab.rows.min())

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ct = pd.crosstab(df.label, df.is_variant).reindex(LABELS); ct.columns = ["seed", "variant"]
ct.plot.bar(stacked=True, ax=ax[0], color=["#2b6cb0", "#90cdf4"], rot=30); ax[0].set_title("Rows per label: seeds vs generated variants"); ax[0].set_xlabel("")
cs = pd.crosstab(df.label, df.split).reindex(LABELS)[["train", "val", "test"]]
cs.plot.bar(stacked=True, ax=ax[1], color=["#2f855a", "#ecc94b", "#e53e3e"], rot=30); ax[1].set_title("Rows per label: split (grouped by seed_id)"); ax[1].set_xlabel("")
save(fig, "01_class_distribution.png")

# %%
print(df.groupby("script_type")[["n_chars", "n_tok"]].describe().round(1).T.to_string())
print(pd.crosstab(df.script_type, df.generation_method))
print("\nmix_type x label\n", pd.crosstab(df.label, df.mix_type).reindex(LABELS).to_string())
print("\nflag:", df.flag.value_counts().to_dict(), "| tricky:", int((df.tricky == "y").sum()), "| oos_subtype:", df.oos_subtype[df.oos_subtype != ""].value_counts().to_dict())

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
for s, gg in df.groupby("script_type"):
    if len(gg) > 20: ax[0].hist(gg.n_tok, bins=range(1, 17), alpha=.6, label=f"{s} (n={len(gg)})")
ax[0].set_title("Tokens per query by script"); ax[0].set_xlabel("tokens (after normalisation)"); ax[0].legend()
ax[1].boxplot([df[df.label == l].n_tok for l in LABELS]); ax[1].set_xticklabels(LABELS, rotation=30); ax[1].set_title("Tokens per query by label")
pd.crosstab(df.label, df.script_type, normalize="index").reindex(LABELS).mul(100).plot.bar(stacked=True, ax=ax[2], rot=30); ax[2].set_title("Script share by label (%)"); ax[2].set_xlabel("")
save(fig, "02_length_script_by_label.png")

# %% [markdown]
# ## 3. Preprocessing pipeline (normalisation, tokenisation, stopwords)
# Normalisation (`src/preprocess.py`): NFC, Devanagari digits to ASCII, emoji removed, lowercase, thousands separators removed (`50,000` to `50000`), currency to `rupee`, `b.tech` to `btech`, letter repeats of 3+ collapsed to 2, punctuation removed, numbers to `num`. **Devanagari is never transliterated** (scripts are not unified, so the cross-script experiment stays meaningful). `spell_map` is OFF by default (circular with variant generation). Tokenisation is a regex over Devanagari/Latin letters+digits. The stopword list is hand-made; whether to use it is decided by the ablation below.

# %%
demo = df.sample(10, random_state=3)[["text", "script_type"]].copy()
demo["normalised"] = demo.text.map(normalize); demo["no_stopwords"] = demo.normalised.map(remove_stopwords)
extra = pd.DataFrame({"text": ["Rs. 50,000 fees kitni hai???", "heyyyy hostel 😀", "फीस १५००० है।", "B.Tech admission kab"], "script_type": ["-"] * 4})
extra["normalised"] = extra.text.map(normalize); extra["no_stopwords"] = extra.normalised.map(remove_stopwords)
print(pd.concat([demo, extra]).to_string(index=False))

# %% [markdown]
# ## 4. Train / val / test split and leakage check
# Stratified by label and grouped by `seed_id` (all rows from one seed, i.e. its Devanagari and spelling variants, stay in one split). `StratifiedGroupKFold` with 20 folds (3 test, 3 val, 14 train), seed 42, gives 70/15/15 by rows.

# %%
df[["row_id", "seed_id", "label", "is_variant", "split"]].to_csv(DATA / "processed" / "splits.csv", index=False)
rep, nn = leakage_report(df)
json.dump(rep, open(RESULTS / "leakage.json", "w"), indent=1); print(json.dumps(rep, indent=1))
sp = pd.DataFrame({"rows": df.split.value_counts(), "seeds": df.groupby("split").seed_id.nunique(), "variant_share": df.groupby("split").is_variant.mean().round(3)}).loc[["train", "val", "test"]]
print(sp.to_string()); print("\nrows per label x split\n", pd.crosstab(df.label, df.split).reindex(LABELS)[["train", "val", "test"]].to_string())
print("\nseeds (clean-test units) per label in test:", seeds[seeds.split == "test"].label.value_counts().reindex(LABELS).to_dict())
print("\nclosest test-seed / train pairs:\n", nn[["text", "label", "nn_text", "nn_label", "nn_cos"]].head(6).round(2).to_string(index=False))
fig, ax = plt.subplots(figsize=(5.5, 3.3)); ax.hist(nn.nn_cos, bins=25, color="#4a5568"); ax.axvline(rep["test_seed_max_cosine_to_train"]["p95"], color="r", ls="--", label="95th pct")
ax.set_xlabel("cosine to nearest train row (char 3-4gram)"); ax.set_ylabel("test seeds"); ax.legend(); ax.set_title("Leakage check (test seeds vs train)")
save(fig, "04_leakage_nn_cosine.png")
summary["split"] = sp.to_dict(); summary["leakage"] = rep

# %% [markdown]
# ## 5. Vocabulary (train only) and out-of-vocabulary rate on val
# Val only here: OOV on the test split is reported once, at the end (Stage 6).

# %%
tr, va = df[df.split == "train"], df[df.split == "val"]
cnt = Counter(t for s in tr.text_norm for t in tokenize(s))
V = set(cnt); n_tok_tr = sum(cnt.values())
print(f"train: {n_tok_tr} tokens, {len(V)} types, hapax (freq 1) = {sum(c == 1 for c in cnt.values())} ({100 * sum(c == 1 for c in cnt.values()) / len(V):.1f}% of types)")
print("top 15:", cnt.most_common(15))
def oov(d): 
    t = [w for s in d.text_norm for w in tokenize(s)]; return float(round(100 * np.mean([w not in V for w in t]), 2)), len(t)
print("val OOV token rate % (n tokens):", "all", oov(va), "| seeds", oov(va[~va.is_variant]), "| variants", oov(va[va.is_variant]),
      "| devanagari", oov(va[va.script_type == "devanagari"]), "| romanized", oov(va[va.script_type == "romanized"]))
from preprocess import STOPWORDS
print(f"stopword-list tokens = {100 * sum(c for w, c in cnt.items() if w in STOPWORDS) / n_tok_tr:.1f}% of train tokens")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
fr = sorted(cnt.values(), reverse=True); ax[0].loglog(range(1, len(fr) + 1), fr); ax[0].set_title("Rank-frequency (train tokens)"); ax[0].set_xlabel("rank"); ax[0].set_ylabel("count")
top = cnt.most_common(20); ax[1].barh([w for w, _ in top][::-1], [c for _, c in top][::-1], color="#2b6cb0"); ax[1].set_title("20 most frequent train tokens")
save(fig, "03_vocabulary.png")
summary["vocab_train"] = dict(tokens=n_tok_tr, types=len(V), val_oov_pct=oov(va)[0])

# most label-specific terms (train, document frequency): share of the term's documents that belong to the label, terms in >= 8 docs
cv = CountVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, binary=True, min_df=8); Xb = cv.fit_transform(tr.text_norm); terms = np.array(cv.get_feature_names_out())
rows = []
for l in LABELS:
    inl = np.asarray(Xb[(tr.label == l).values].sum(0)).ravel(); tot = np.asarray(Xb.sum(0)).ravel(); order = np.lexsort((-tot, -(inl / tot)))[:8]
    rows.append(dict(label=l, top_terms=", ".join(f"{terms[i]} ({inl[i]}/{tot[i]})" for i in order)))
tt = pd.DataFrame(rows); tt.to_csv(RESULTS / "top_terms_by_label.csv", index=False); print(tt.to_string(index=False))

# %% [markdown]
# ## 6. Preprocessing ablation (fit on train, scored on VAL; TF-IDF + Logistic Regression C=10)
# Each row changes one thing relative to the default pipeline. `diff_vs_full` is the paired macro-F1 difference with a 95% CI from resampling `seed_id` groups (200 resamples); if the CI contains 0 the difference is treated as noise. `spell_map` is shown only as a labelled, circular ablation (the map comes from the same lexicon that generated the spelling variants). Fixed model, no tuning: this is a coarse comparison of pipeline choices, not a model benchmark.

# %%
ab = pd.concat([S2.run_ablation(df, l, force=FORCE) for l in ("word", "char")], ignore_index=True)
cols = ["level", "config", "n_features", "val_macro_f1", "ci_lo", "ci_hi", "val_seed_macro_f1", "diff_vs_full", "diff_lo", "diff_hi", "diff_is_noise"]
print(ab[cols].round(3).to_string(index=False))
ab.to_csv(RESULTS / "preprocessing_ablation.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharex=True)
for a, l in zip(ax, ("word", "char")):
    d = ab[(ab.level == l) & (ab.config != "full (default)")].iloc[::-1]
    a.barh(d.config, d.diff_vs_full, xerr=[d.diff_vs_full - d.diff_lo, d.diff_hi - d.diff_vs_full], color=["#a0aec0" if n else "#2b6cb0" for n in d.diff_is_noise], capsize=2)
    a.axvline(0, color="k", lw=.8); a.set_title(f"{l}-level TF-IDF: macro-F1 change vs default (val)"); a.set_xlabel("difference (95% group-bootstrap CI); grey = within noise")
save(fig, "05_preprocessing_ablation.png")

# %% [markdown]
# **Decisions from the ablation (val only, noisy).** Keep the default normalisation. At word level, skipping normalisation costs 0.017 macro-F1 (CI -0.034 to -0.004) and skipping lowercasing 0.010 (-0.024 to -0.001); these are the only two differences whose CI excludes 0. At char level no step matters measurably (every CI contains 0). Stopword removal: +0.007 (word) and +0.010 (char), CI contains 0, and word-level seeds-only val F1 goes down (0.746 to 0.737), so stopwords are **not** removed. `spell_map`: +0.026 (word) / +0.013 (char), within noise and circular, so it stays **off**. Class weighting: -0.002 / +0.004, noise; the row imbalance ratio is 1.24, so no re-weighting or resampling is used.

# %%

# %% [markdown]
# ## 7. Class imbalance
# Row imbalance ratio is shown in section 2. The `class_weight=balanced` row of the ablation table is the check (not a separate experiment). Decision rule: use re-weighting or resampling only if it improves val macro-F1 outside the noise band; otherwise train on the natural distribution.

# %%
cw = ab[ab.config == "class_weight=balanced"][["level", "val_macro_f1", "diff_vs_full", "diff_lo", "diff_hi", "diff_is_noise"]].round(3); print(cw.to_string(index=False))

# %% [markdown]
# ## 8. Task 3: feature representations x selection / reduction
# Four representations: BoW and TF-IDF, each at **word** level (1-2 grams, min_df 2) and **character** level (`char_wb` 2-5, min_df 2); vocabularies are fitted on train only. Reduction: Chi-square top-K (K in 500/2000/5000), Mutual Information top-K (K in 500/2000; MI between *term presence* and the label, exact plug-in estimate, checked against sklearn in `tests/`), and Truncated SVD (100/300 components, then L2-normalised). Reducers are fitted on train only; K at or above the number of features is skipped (it would equal "no selection"). Models: Logistic Regression (C=10) and LinearSVC (C=1), fixed and untuned here (tuning is Stage 3). Scores are val macro-F1 with 95% group-bootstrap CIs; the "paired diff" is against the same model without reduction.

# %%
t0 = time.perf_counter()
feat = pd.concat([S2.run_feature_rep(df, k, l, force=FORCE) for k, l in [("tfidf", "word"), ("bow", "word"), ("tfidf", "char"), ("bow", "char")]], ignore_index=True)
feat["rep"] = feat.kind + "/" + feat.level; feat["config"] = np.where(feat.reducer == "none", "none", feat.reducer + "-" + feat.k.astype(str))
feat.to_csv(RESULTS / "feature_comparison.csv", index=False)
piv = feat.pivot_table(index=["rep", "config"], columns="model", values="val_macro_f1", sort=False).round(3)
nz = feat[feat.reducer != "none"].groupby(["rep", "config"], sort=False).diff_is_noise.min().rename("both_models_within_noise")
print(piv.join(nz).to_string())
print("\nmedian seconds (1 shared CPU, single run, indicative):")
print(feat.groupby("reducer")[["t_reduce_s", "t_fit_s", "t_predict_s"]].median().round(3).to_string())
print("vectorize seconds:", feat.groupby("rep").t_vectorize_s.first().round(2).to_dict(), "| features:", feat.groupby("rep").n_features_in.first().to_dict())

# %%
fig, axs = plt.subplots(2, 2, figsize=(12, 6.5), sharey=True)
for a, rep_ in zip(axs.ravel(), ["tfidf/word", "bow/word", "tfidf/char", "bow/char"]):
    d = feat[feat.rep == rep_]; cfgs = list(dict.fromkeys(d.config))
    for off, (m, c) in zip((-.12, .12), (("LogReg", "#2b6cb0"), ("LinearSVC", "#dd6b20"))):
        dm = d[d.model == m].set_index("config").loc[cfgs]
        a.errorbar(np.arange(len(cfgs)) + off, dm.val_macro_f1, yerr=[dm.val_macro_f1 - dm.ci_lo, dm.ci_hi - dm.val_macro_f1], fmt="o", color=c, capsize=2, label=m)
    a.set_xticks(range(len(cfgs))); a.set_xticklabels(cfgs, rotation=30); a.set_title(rep_); a.set_ylim(.45, .9)
axs[0, 0].legend(); axs[0, 0].set_ylabel("val macro-F1"); axs[1, 0].set_ylabel("val macro-F1")
save(fig, "06_feature_comparison.png")

# %% [markdown]
# ## 9. Densification note (for the NumPy DNN in Stage 4)
# The scratch DNN works on dense float32 arrays. Full char-level TF-IDF is wide, so the plan is (a) feed the DNN a *reduced* dense matrix (Chi-square top-K or SVD), and (b) if a wide matrix is ever used, densify **per mini-batch** (`X[idx].toarray()`) instead of storing the full dense array. Measured below (train rows; val/test scale with their row counts).

# %%
rows = []
def mb(a): return a / 2**20
def sparse_mb(X): return mb(X.data.nbytes + X.indices.nbytes + X.indptr.nbytes)
for k, l in [("tfidf", "word"), ("bow", "word"), ("tfidf", "char"), ("bow", "char")]:
    F = build_features(df, k, l); X = F["train"]
    rows.append(dict(representation=f"{k}/{l}", train_shape=X.shape, density_pct=round(100 * X.nnz / np.prod(X.shape), 2), sparse_MB=round(sparse_mb(X), 2), dense_float32_MB=round(mb(np.prod(X.shape) * 4), 1)))
for (k, l, red, kk) in [("tfidf", "char", "chi2", 2000), ("tfidf", "char", "svd", 300)]:
    F = build_features(df, k, l, red, kk); X = F["train"]; dense = X.toarray() if hasattr(X, "toarray") else X
    rows.append(dict(representation=f"{k}/{l} + {red}-{kk}", train_shape=dense.shape, density_pct=round(100 * np.count_nonzero(dense) / dense.size, 2), sparse_MB=round(sparse_mb(X), 2) if hasattr(X, "indptr") else None, dense_float32_MB=round(mb(dense.size * 4), 1)))
dm = pd.DataFrame(rows); print(dm.to_string(index=False))
Xw = build_features(df, "tfidf", "char")["train"]; idx = np.random.default_rng(0).choice(Xw.shape[0], 64, replace=False)
t0 = time.perf_counter(); [Xw[idx].toarray() for _ in range(50)]; print(f"densify one 64-row batch of the full tfidf/char matrix: {1000 * (time.perf_counter() - t0) / 50:.2f} ms, {64 * Xw.shape[1] * 4 / 2**20:.2f} MB")
summary["densification"] = dm.astype(str).to_dict("records")

# %% [markdown]
# ## 10. Feature choice for the later stages (tie-break convention)
# **ML feature set** = the representation with the highest mean val macro-F1 over {LogReg, LinearSVC} *without* reduction; if another is within 0.01, take the one with fewer features. **DNN input** = among reduced variants (Chi2/MI/SVD) of that representation with at most 2000 output columns, the highest mean val macro-F1 (within 0.01: fewer columns). The rule was written after the first Task 3 run had been inspected, so it is a convention for picking one setting, not a pre-registered test, and not a significance claim: most gaps are inside the CIs (see the table). Stage 4 may revisit the DNN input using val only.

# %%
m = feat.groupby(["kind", "level", "reducer", "k"]).agg(f1=("val_macro_f1", "mean"), nf=("n_features_out", "first")).reset_index()
base = m[m.reducer == "none"].sort_values("f1", ascending=False)
best = base.iloc[0]; cand = base[base.f1 >= best.f1 - 0.01].sort_values("nf").iloc[0]
print(base[["kind", "level", "f1", "nf"]].round(4).to_string(index=False)); print("ML feature set ->", cand.kind, cand.level)
red = m[(m.kind == cand.kind) & (m.level == cand.level) & (m.reducer != "none") & (m.nf <= 2000)].sort_values("f1", ascending=False)
rb = red.iloc[0]; rc = red[red.f1 >= rb.f1 - 0.01].sort_values("nf").iloc[0]
print(red[["reducer", "k", "f1", "nf"]].round(4).to_string(index=False)); print("DNN input ->", rc.reducer, int(rc.k), "columns", int(rc.nf))
cfg = dict(ml=dict(kind=cand.kind, level=cand.level, min_df=2, ngram="word 1-2" if cand.level == "word" else "char_wb 2-5", n_features=int(cand.nf)),
           dnn=dict(kind=cand.kind, level=cand.level, reducer=rc.reducer, k=int(rc.k), n_columns=int(rc.nf)),
           preprocessing=dict(normalize_defaults=True, stopwords=False, spell_map=False, class_weight=None), rule="see notebook section 10; selected on VAL only")
json.dump(cfg, open(RESULTS / "feature_config.json", "w"), indent=1); print(json.dumps(cfg, indent=1))
F = build_features(df, cand.kind, cand.level, rc.reducer, int(rc.k)); print("DNN input shapes (rows x cols):", {s: F[s].shape for s in ("train", "val", "test")}, "| fitted on train rows only:", int((df.split == "train").sum()))

# %%
summary["feature_config"] = cfg; summary["notebook_seconds_excluding_cached_runs"] = round(time.perf_counter() - T0, 1)
json.dump(summary, open(RESULTS / "eda_summary.json", "w"), indent=1, default=str)
print("saved:", sorted(p.name for p in FIG.glob("*.png")))

# %% [markdown]
# ## Findings (Stage 2, from the outputs above)
# - **Data checks:** 0 empty required fields, 0 exact duplicates, 0 label conflicts, 0 PII-pattern hits, 0 rows rejected by `prepare_query`; one seed pair has cosine 0.904 (same label). No rows were removed. Labels are drafting labels (166 of 1,133 seeds human-reviewed, the rest checked against the annotation guide).
# - **Composition:** 4,011 rows, 1,133 seeds, 71.8% generated variants; 7 classes between 12.3% (out_of_scope) and 15.2%, imbalance ratio 1.24. Devanagari: 584 rows (254 LLM-drafted seeds + 330 program transliterations); only 3 `mixed_script` rows, so any script-subgroup result is exploratory.
# - **Split:** 2,809 / 601 / 601 rows (797 / 168 / 168 seeds); the clean test (seeds only) has 168 queries, about 22-25 per class. 0 seed, text or parent leaks; no test seed has cosine >= 0.9 to train (max about 0.86, e.g. same-topic paraphrases). Treat gaps of a few points as noise.
# - **Vocabulary:** 2,107 train types, 27.2% hapax; token OOV rate on val 15.1% (spelling variation is the main source).
# - **Task 3 (val macro-F1, fixed untuned LogReg C=10 / LinearSVC C=1, 95% CIs about +-0.06):** without reduction the four representations span 0.759-0.789 (mean of the two models), with char-level TF-IDF highest; the ordering is **not resolved** by the CIs. Chi2 with K=2000 is within noise of no selection for all four representations, K=500 is lower (outside noise for some), MI is below Chi2 at the same K, and SVD is lower than no reduction in all four representations (at least one model's drop is outside the CI in 7 of 8 representation x K cells). Reduction costs under 0.2 s here, so its benefit is memory/size, not accuracy.
# - **Densification:** dense float32 train matrix is 140.5 MB for full char TF-IDF, 21.4 MB after Chi2-2000, 3.2 MB after SVD-300; densifying a 64-row batch of the full matrix takes about 1 ms.
# - **Carried forward:** ML features = TF-IDF char_wb 2-5 (13,113 columns); DNN input = Chi2 top-2000 on it (convention, val-only, see section 10); default normalisation, no stopword removal, `spell_map` off, no class re-weighting.

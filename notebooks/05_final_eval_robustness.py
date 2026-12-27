# %% [markdown]
# # Notebook 05: Final Evaluation, Robustness Study & Error Analysis (Task 9)
#
# This notebook loads the saved outputs of `src/stage6_eval.py` (which refit every model on `train` only using the validation-selected settings from Stages 2-5 and scored the untouched `test` split once). Nothing here re-tunes or modifies any model.
#
# **Pre-registered selection rule for `DNN-Best`:** highest 3-seed mean final-epoch validation macro-F1 across Stage 4-5 candidates → Task 7 winner (`1x128` ReLU, random init, Mini-Batch GD `lr=0.1`, batch `32`, `100` epochs; val `0.7894`). Because `0.783-0.789` are indistinguishable on 168 validation seed groups, the Task-8 combined recipe (`DNN-Adam-Reg (supp.)`: `2000-64-32-7`, Adam `lr=0.001`, `L2=1e-3`, `p=0.1`, ES `patience=3`) is also shown as a supplementary row.
#
# **Data caveats:** all dataset rows are synthetic (LLM-drafted seeds + program-generated variants) with drafting labels (166 of 1,133 seeds human-reviewed, the rest checked against the annotation guide). Clean test has `168` independent seed queries (`22-25` per class).

# %%
import json
import pandas as pd
import numpy as np
from IPython.display import Image, display

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 40)
S6 = "../results/stage6"
FIG = "../results/figures"

# %% [markdown]
# ## 1. Test split summary and leakage check

# %%
split_sum = json.load(open(f"{S6}/test_split_summary.json"))
print(json.dumps(split_sum, indent=2))
print("\nLeakage check:", json.dumps(json.load(open("../results/leakage.json")), indent=2))

# %% [markdown]
# ## 2. Final test results table (clean seeds vs perturbed seeds+variants)
# Required columns: accuracy, precision, recall, macro-F1, weighted-F1, OvR ROC-AUC, training time, inference time. DNN rows report mean ± std over seeds 42/43/44 (CIs use seed 42). SVM AUC uses OvR decision margins; other models use probabilities.

# %%
res = pd.read_csv(f"{S6}/final_results.csv")
cols_clean = ["model", "val_macro_f1_mean", "clean_accuracy", "clean_precision_macro", "clean_recall_macro",
              "clean_macro_f1", "clean_macro_f1_std", "clean_weighted_f1", "clean_ovr_auc", "train_time_s", "inference_ms_per_query"]
cols_pert = ["model", "pert_accuracy", "pert_precision_macro", "pert_recall_macro",
             "pert_macro_f1", "pert_macro_f1_std", "pert_weighted_f1", "pert_ovr_auc", "train_time_s", "inference_ms_per_query"]
print("=== CLEAN TEST (168 independent seeds) ===")
print(res[cols_clean].round(4).to_string(index=False))
print("\n=== PERTURBED TEST (601 rows: 168 seeds + 433 variants) ===")
print(res[cols_pert].round(4).to_string(index=False))

print("\nPaired group-bootstrap differences vs SVM (2,000 resamples):")
print(pd.read_csv(f"{S6}/paired_bootstrap_vs_svm.csv").round(4).to_string(index=False))

# %% [markdown]
# ## 3. Core Stage 6 figures: ML vs DNN, confusion matrices, timing, ROC curves

# %%
for fn in ["19_final_ml_vs_dnn.png", "20_confusion_matrices.png", "21_final_time_comparison.png", "22_roc_curves.png"]:
    display(Image(f"{FIG}/{fn}"))

# %% [markdown]
# ### Per-class OvR ROC-AUC (perturbed test)

# %%
auc_df = pd.read_csv(f"{S6}/ovr_roc_auc_per_class.csv")
print(auc_df[auc_df.eval_set == "perturbed"].drop(columns=["eval_set"]).round(4).to_string(index=False))

# %% [markdown]
# ## 4. Why did DNN trail SVM/LR on clean test, and why did test beat val?
# Both effects come from executed diagnostics in `results/stage6/chi2_script_diagnostic.json`.

# %%
diag = json.load(open(f"{S6}/chi2_script_diagnostic.json"))
print(json.dumps(diag, indent=2))

# %% [markdown]
# **Key finding:** On **Romanized** clean test queries (`n=126`), `DNN-Best` (`0.857`) is nearly tied with `SVM` (`0.873`) and `LR` (`0.881`). Almost the entire gap comes from **Devanagari** (`n=42`), where `DNN-Best` drops to `0.619` vs `0.929` for `SVM`/`LR`:
# * `Chi2-2000` kept only **159 of 3,421 Devanagari char n-grams** (dropped `95.4%`), shrinking mean nonzero features for Devanagari test seeds from `68.1` to `9.4` (vs `40.4` for Romanized) and turning **7 of 42 Devanagari test seeds into all-zero vectors**.
# * Test also drew slightly easier seed groups than validation (16 vs 22 `tricky` seeds, 1 vs 3 flagged rows, 55.4% vs 64.9% queries with OOV tokens, mean nearest-neighbor cosine to train `0.512` vs `0.486`), explaining why every model scored higher on test than val.

# %% [markdown]
# ## 5. Robustness study (a-e) and external FAQ evaluation (SRC08)

# %%
print("=== (a) Cross-script transfer (exploratory; scripts not unified) ===")
print(pd.read_csv(f"{S6}/robustness_cross_script.csv")[["direction", "model", "eval_set", "n_train_seeds", "n_test_seeds", "accuracy", "macro_f1", "exploratory"]].round(4).to_string(index=False))

print("\n=== (b) Word vs char features (TF-IDF, LR & SVM g=scale) ===")
wc = pd.read_csv(f"{S6}/robustness_word_vs_char.csv")
print(wc[(wc.kind == "tfidf") & (wc.slice.isin(["clean_all", "code_mixed_clean", "spellvar_auto", "english_clean", "hindi_clean"]))].round(4).to_string(index=False))

print("\n=== (c) Clean test subgroup accuracy (* <50 seeds = exploratory) ===")
sub = pd.read_csv(f"{S6}/robustness_subgroups.csv")
sc = sub[(sub.eval_set == "clean") & (sub.model.isin(["SVM", "Logistic Regression", "DNN-Best", "DNN-Adam-Reg (supp.)"]))]
print(sc.pivot_table(index=["subgroup_type", "subgroup", "n_rows", "n_seed_groups", "exploratory"], columns="model", values="accuracy").round(3).to_string())

print("\n=== (d) Synthetic perturbations (eval-only, independent of spell_map) ===")
pr = pd.read_csv(f"{S6}/robustness_perturbations.csv")
print(pr.pivot_table(index=["perturbation", "label"], columns="model", values="macro_f1").round(3).to_string())

print("\n=== (e) Out-of-scope confidence thresholding (tau picked on val only) ===")
print(pd.read_csv(f"{S6}/oos_selected_threshold.csv").round(4).to_string(index=False))

print("\n=== (f) External scraped FAQ eval (SRC08, 139 deduped English rows; keyword-rule labels) ===")
print(pd.read_csv(f"{S6}/external_eval_results.csv").round(3).to_string(index=False))

# %%
for fn in ["23_robustness_transfer_wordchar.png", "24_robustness_perturbations.png", "25_oos_coverage_accuracy.png", "26_external_faq_eval.png"]:
    display(Image(f"{FIG}/{fn}"))

# %% [markdown]
# ## 6. Error analysis (clean test seeds; read-only, no tuning on errors)

# %%
errs = pd.read_csv(f"{S6}/error_analysis_categorized.csv")
print("Categorised error counts (n =", len(errs), "samples):")
print(errs["cause"].value_counts().to_string())
print("\n", errs[["text", "script_type", "label", "pred_svm", "pred_dnn_best", "cause", "note"]].to_string(index=False))

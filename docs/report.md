# Hinglish Campus Helpdesk Intent Classification: A Robustness Study Across Devanagari, Romanized and Code-Mixed Queries

**Course:** UCS551 — Conversational AI: Accelerated Data Science (Mini Project)  
**Contribution:** A project-specific synthetic Hinglish campus-intent dataset and a controlled robustness evaluation across scripts, feature representations, traditional ML baselines, and a scratch NumPy DNN (not a novel algorithm).

---

## 1. Disclosure and Scope

All 4,011 rows in the main dataset are synthetic: 1,133 independent seed queries drafted by an LLM (`SRC07`, `generation_method=llm_drafted_seed`, **not** real student data) plus 2,878 program-generated script/spelling variants (`SRC06`, `is_synthetic=True`, **71.8%** of total rows). **Human review status:** `166 / 1,133` priority seed rows (`100%` of `data/annotation/seeds_priority_audit.csv`: tricky, short, multi-intent, ambiguous, and boundary cases) were reviewed by Annotator `A` on `2026-12-21` in `data/annotation/seeds_reviewed.csv` (`967` non-priority seeds were not part of the human review). Labels for these remaining seeds were checked against the annotation guide, with no changes. Annotator `A` has `2` label changes vs `label_intended`: `Ra96e2b28` (*last date*: `admission` -> `out_of_scope/vague`) and `Ra1bc8293` (*Is hostel mandatory for first year admission?*: `admission` -> `hostel`). Three other edits (`fees` -> `hostel`) were reverted to `fees` to follow Tie-break Rule 1. All Stage 2–6 results use the frozen pre-review `data/processed/dataset.csv` snapshot so earlier CV/tuning/test logs stay reproducible (`src/build_dataset.py` now propagates reviewed seed labels to child variants if rebuilt and re-run later). Second-annotator Cohen's kappa (`sheet_B`) and the variant spot-check (`624` sampled rows) were **skipped by decision**. The Google Form (`SRC03`) was dropped. An additional public-FAQ scrape (`SRC08`, `src/scrape_faq.py`, `robots.txt` obeyed, PII dropped) was used **only** as an external English-only evaluation check (139 deduplicated rows, keyword-rule labels).

**Problem & labels (7):** Intent routing for a campus helpdesk chatbot across Devanagari, Romanized Hindi/Hinglish, English, and code-mixed input: `admission`, `fees`, `hostel`, `exams`, `placement`, `scholarships`, and `out_of_scope` (subtypes: `greeting`, `smalltalk`, `campus_other`, `offtopic`, `vague`). Boundary tie-breaks (money/charges including hostel/mess/exam fees -> `fees`; rooms/rules/allotment/facilities -> `hostel`; scholarship/aid/loan applications -> `scholarships`; vague/off-topic/other campus services -> `out_of_scope`) are documented in `docs/annotation_guide.md`.

---

## 2. Dataset, Preprocessing, and Leakage Checks (Tasks 1–2)

| Property | Count |
|---|---|
| Total rows / Unique seed groups / Variant rows | `4,011` / `1,133` / `2,878` (`71.8%`, `3.54` rows/seed) |
| Seeds by label | `admission` 165, `fees` 165, `hostel` 165, `exams` 163, `out_of_scope` 161, `scholarships` 158, `placement` 156 |
| Rows by label | `hostel` 611, `fees` 610, `exams` 603, `scholarships` 577, `admission` 561, `placement` 555, `out_of_scope` 494 (ratio `1.24`) |
| Seeds by `script_type` | `romanized` 876, `devanagari` 254, `mixed_script` 3 |
| Rows by `script_type` | `romanized` 3,424, `devanagari` 584 (`254` seeds + `330` translit), `mixed_script` 3 |
| Flagged / tricky seeds | `118` tricky seeds (`tricky=y`; `462` rows incl. variants), `11` `multi_intent`, `2` `ambiguous` |
| Generation methods | `spellvar_auto` 2,294, `llm_drafted_seed` 1,133, `translit_auto` 584 |

**Splits (`data/processed/splits.csv`, seed 42, `StratifiedGroupKFold` 20 folds -> 14/3/3):**
- Train: `2,809` rows (`797` seeds; `2,400` rom, `407` dev, `2` mixed)
- Val: `601` rows (`168` seeds; `515` rom, `85` dev, `1` mixed)
- Test: `601` rows (`168` clean seeds + `433` variants; `509` rom, `92` dev, `0` mixed; clean labels: `fees` 25, `hostel` 25, `exams` 25, `admission` 24, `scholarships` 24, `out_of_scope` 23, `placement` 22)

Note on reproducibility: `src/splits.py` loads `data/processed/splits.csv` directly so partitions stay identical across scikit-learn versions (under `sklearn 1.7.2`, re-running `StratifiedGroupKFold` shifts counts to `2,818 / 582 / 611`).

**Integrity & leakage (`results/leakage.json`, `results/eda_summary.json`):** `0` exact duplicate seed keys, `0` conflicting labels, `0` PII pattern hits, `0` `seed_id` leaks across splits, `0` normalised-text leaks across splits, `0` variant-parent split mismatches, and `0` clean test seeds with char 3–4-gram cosine `>= 0.9` to train (mean `0.512`, p95 `0.778`).

**Preprocessing decisions (Stage 2 ablations, `notebooks/01_preprocessing_eda_features.ipynb`):** Unicode NFC, Devanagari digit mapping, Latin lowercasing, emoji/punctuation stripping, repeated-character collapsing, currency (`₹`/`Rs.`/`INR` -> `rupee`) and integer (`-> num`) normalisation. Scripts are **not** unified (Devanagari stays Devanagari). **Stopword removal OFF** (short queries rely on cues like `kya`/`hai`/`kab`/`क्या`). **`spell_map` OFF** (would be circular against `hinglish_lexicon.csv`-generated variants). **Class re-weighting OFF** (imbalance ratio is only `1.24`). Train-only vocabulary: `16,572` tokens, `2,107` types (`15.05%` OOV token rate on val).

---

## 3. Feature Representations and Densification (Task 3)

Fitted strictly on train rows (`results/feature_comparison.csv`, `results/feature_config.json`):
- BoW vs TF-IDF across `word (1-2)` (`4,212` cols, `0.22%` density, `45.1 MB` dense float32) and `char_wb (2-5)` (`13,113` cols, `0.70%` density, `140.5 MB` dense float32).
- Selection/reduction tested: none, `Chi2`, binary `Mutual Information`, and `TruncatedSVD` + L2-normalise (`300` cols, `3.2 MB` dense float32).
- On validation, all four representations overlapped within noise (`0.76–0.79` macro-F1, CI `±0.06`); `Chi2-2000` matched unreduced TF-IDF within noise while `SVD` trailed slightly.
- **Chosen pipeline:** ML models use sparse `TF-IDF char_wb (2-5), min_df=2` (`13,113` cols). The NumPy DNN uses `Chi2` top-`2,000` columns densified to `float32` (`21.4 MB` train matrix, vs `140.5 MB` unreduced).
- **Critical side effect discovered post-hoc (`results/stage6/chi2_script_diagnostic.json`):** Although Devanagari makes up `26.1%` (`3,421 / 13,113`) of the full `char_wb` vocabulary, `Chi2-2000` kept only **`159` Devanagari features (`8.0%`)**, dropping **`95.4%`** of Devanagari n-grams. Mean nonzero entries per clean test query fell from `88.1 -> 40.4` for Romanized (`0` all-zero rows), but from **`68.1 -> 9.4`** for Devanagari — turning **`7 of 42` (`16.7%`) clean Devanagari test seeds into completely all-zero vectors**.

---

## 4. Traditional ML Baselines (Task 4)

All 6 models were tuned on `train` only using `StratifiedGroupKFold(5, shuffle=True, seed=42, groups=seed_id)` with vectorisers refitted inside every fold (`notebooks/02_ml_models.ipynb`, `results/ml_summary.csv`). Selection metric: macro-F1.

| Model | Selected params | CV macro-F1 | Val macro-F1 [95% CI] | Default val F1 |
|---|---|---|---|---|
| SVM | `rbf, C=10, gamma=0.3` | `0.818 ± 0.026` | `0.796 [0.730, 0.849]` | `0.814` |
| Logistic Regression | `C=10` | `0.816 ± 0.015` | `0.787 [0.724, 0.846]` | `0.774` |
| Random Forest | `300 trees, sqrt, min_leaf=2` | `0.759 ± 0.031` | `0.754 [0.682, 0.800]` | `0.763` |
| Naive Bayes | `ComplementNB(alpha=1)` | `0.761 ± 0.031` | `0.746 [0.677, 0.811]` | `0.716` |
| KNN | `cosine, k=31, distance` | `0.701 ± 0.025` | `0.680 [0.618, 0.747]` | `0.516` |
| Decision Tree | `gini, depth=40, min_leaf=10` | `0.655 ± 0.042` | `0.664 [0.592, 0.720]` | `0.671` |

Known tuning limits: SVM grid was capped at 10 candidates (compute limit), and Decision Tree landed on its grid edges (`min_samples_leaf=10`, `max_depth=40`). In-fold train macro-F1 was `~1.0` for LR/SVM/KNN.

---

## 5. Scratch NumPy DNN, Optimisers, Tuning & Regularisation (Tasks 5–8)

**Implementation (`src/dnn.py`, `src/optimizers.py`, embedded verbatim in `notebooks/03_dnn_scratch.ipynb`):** Imports strictly `numpy` + Python stdlib (AST-enforced in `tests/test_dnn.py`). Includes configurable depth/width, `random`/`xavier`/`he` init, `sigmoid`/`tanh`/`relu`/`leaky_relu` with manual derivatives, stable log-sum-exp softmax + categorical cross-entropy, manual backprop, L1/L2 penalties, inverted dropout, shuffled mini-batches (partial final batch and `bs > n` handled), and early stopping with best-weight restore. Output layer is softmax + categorical CE (binary sigmoid/BCE is not needed for 7-class classification). Numerical gradient checks pass across all 24 `(activation × init × plain/L1+L2+dropout)` configs (worst relative error `2.5e-6`).

**Task 6 controlled optimiser comparison (`2000-64-32-7`, `130,375` params, ReLU, He, `50` epochs, seeds `42/43/44`, identical `init_hash` per seed, lr picked from `{0.1, 0.01, 0.001, 0.0001}` on seed-42 val loss):**

| Optimiser | lr | Batch | Updates | Train time (s) | Final val loss | Final val F1 (mean ± std) | Best val F1 (ep) |
|---|---|---|---|---|---|---|---|
| Batch GD | `0.1` | `2,809` | `50` | `0.89 ± 0.01` | `1.910` | `0.247 ± 0.073` | `0.248` (50) |
| SGD | `0.001` | `1` | `140,450` | `43.37 ± 2.36` | `0.696` | `0.762 ± 0.010` | `0.769` (49) |
| Mini-Batch GD | `0.1` | `32` | `4,400` | `1.92 ± 0.11` | `0.858` | `0.769 ± 0.005` | `0.791` (25) |
| Momentum (`0.9`) | `0.01` | `32` | `4,400` | `2.90 ± 0.13` | `0.848` | `0.787 ± 0.007` | `0.795` (22) |
| RMSProp (`0.9`) | `0.001` | `32` | `4,400` | `4.33 ± 0.49` | `1.609` | `0.751 ± 0.003` | `0.781` (5) |
| Adam | `0.001` | `32` | `4,400` | `4.16 ± 0.30` | `1.169` | `0.749 ± 0.003` | `0.785` (5) |

Batch GD with `50` updates was budget-limited; in a matched-update supplementary run (`4,400` full-batch updates, seed 42, `lr=0.1`), it reached final val F1 `0.772` (best val loss `0.678` at epoch `1,640`) in `81.7 s`. SGD took `140,450` updates (`43.4 s`) vs `4,400` updates (`1.9–4.3 s`) for mini-batch methods.

**Task 7 custom random search (`src/dnn_tuning.py`, no sklearn search class, AST-verified):** `40` distinct random configs sampled from the `55,296`-config PDF grid (sampler seed `2024`, training seed `42`, `357 s` training). `9/40` reached val F1 `>= 0.75`, median `0.708`, and `10/40` collapsed to majority-class prediction (`F1 ≈ 0.037`; `7/10` used Momentum). Top-5 re-run on seeds `42/43/44` gave winner **Trial 10**: `1×128` ReLU, `random` init, Mini-Batch GD `lr=0.1`, batch `32`, `100` epochs -> val F1 **`0.789 ± 0.004`** (val loss `0.682`).

**Task 8 regularisation (`src/reg_experiments.py`, `notebooks/04_tuning_regularization.ipynb`, 54 runs, Adam `lr=0.001`, batch `32`, `50` epochs):**
- Overfitting baseline: train F1 `0.972` vs val F1 `0.749` (gap `0.223`); val loss hits `0.651` at epoch 5 then rises to `1.169` at epoch 50.
- Underfitting reference (`hidden=(2,)`): train F1 `0.844`, val F1 `0.668`, loss still falling at epoch 50.
- `L2=1e-3`: val loss `0.695`, val F1 `0.772` (`+0.023`; `l2=1e-2` underfits at `0.737`).
- `L1=1e-3`: val loss `0.730`, val F1 `0.777` (`+0.029`, `94.8%` weights `|w| < 1e-3` vs `0.7%` baseline).
- Dropout (`p=0.1..0.5`): no gain (`0.747–0.755` F1, `1.165–1.265` val loss) and slower per update.
- Early stopping (`patience=3/5/10`): all three restored the exact same epoch-4/5 weights (`val loss 0.651`, `val F1 0.783`, updates `675 / 851 / 1,291` vs `4,400`); tie-break selects `patience=3`.
- Combined (`L2=1e-3 + p=0.1 + patience=3`): val loss `0.637`, val F1 `0.783`, `1,144` updates (`1.15 s`). Paired grouped bootstrap CI vs baseline excluded 0 narrowly only for `L2` (`[+0.002, +0.048]`) and `combined` (`[+0.003, +0.068]`).

---

## 6. Final Untouched Test Evaluation (Task 9)

**Pre-registered `DNN-Best` rule (decided before loading test):** highest 3-seed mean final-epoch val macro-F1 across Stage 4–5 DNN candidates -> **Task 7 winner** (`0.7894`, vs Stage-4 Momentum `0.7874`, Task-8 combined `0.7835`). Because `0.783–0.789` are statistically indistinguishable on 168 validation seeds, `DNN-Adam-Reg (supp.)` is also listed below.

Every model was refit on `train` (2,809 rows) only (`ES` monitors `val` only) and evaluated once on `test` (`results/stage6/final_results.csv`, single CPU, Python `3.13.9`, NumPy `2.3.5`). DNN metrics show mean ± std over seeds `42/43/44`; SVM AUC uses OvR decision margins while others use probabilities.

### Clean test (168 independent seeds) & Perturbed test (601 rows: 168 seeds + 433 variants)

| Model | Clean Acc | Clean Macro-F1 | Clean Wt-F1 | Clean AUC | Pert Acc | Pert Macro-F1 | Pert Wt-F1 | Pert AUC | Train (s) | Inf (ms/q) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `0.893` | `0.894` | `0.892` | `0.985` | `0.870` | `0.868` | `0.870` | `0.982` | `1.56` | `0.095` |
| SVM | `0.887` | `0.888` | `0.887` | `0.978` | `0.860` | `0.859` | `0.861` | `0.974` | `5.09` | `1.226` |
| Random Forest | `0.833` | `0.838` | `0.837` | `0.975` | `0.824` | `0.827` | `0.828` | `0.972` | `7.91` | `0.265` |
| Naive Bayes (`ComplementNB`) | `0.815` | `0.805` | `0.805` | `0.975` | `0.814` | `0.805` | `0.808` | `0.972` | `0.34` | `0.086` |
| KNN (`k=31, cosine`) | `0.768` | `0.761` | `0.761` | `0.944` | `0.765` | `0.759` | `0.761` | `0.948` | `0.26` | `0.237` |
| Decision Tree | `0.679` | `0.683` | `0.684` | `0.894` | `0.672` | `0.675` | `0.677` | `0.885` | `1.13` | `0.081` |
| DNN-Mini-Batch GD | `0.786` | `0.786 ± 0.026` | `0.788` | `0.967` | `0.798` | `0.797 ± 0.026` | `0.801` | `0.971` | `2.92` | `0.002` |
| DNN-Momentum | `0.786` | `0.788 ± 0.012` | `0.789` | `0.965` | `0.811` | `0.813 ± 0.011` | `0.816` | `0.970` | `3.30` | `0.002` |
| DNN-RMSProp | `0.796` | `0.797 ± 0.008` | `0.798` | `0.957` | `0.808` | `0.807 ± 0.005` | `0.810` | `0.965` | `7.47` | `0.002` |
| DNN-Adam | `0.778` | `0.780 ± 0.010` | `0.780` | `0.964` | `0.811` | `0.809 ± 0.006` | `0.812` | `0.971` | `8.59` | `0.002` |
| **DNN-Best (Task 7)** | `0.800` | `0.804 ± 0.004` | `0.805` | `0.971` | `0.822` | `0.822 ± 0.005` | `0.825` | `0.975` | `7.13` | `0.003` |
| DNN-Adam-Reg (supp.) | `0.804` | `0.808 ± 0.002` | `0.809` | `0.971` | `0.827` | `0.827 ± 0.005` | `0.831` | `0.976` | `2.38` | `0.003` |
| Dummy (`most_frequent`) | `0.149` | `0.037` | `0.039` | `0.500` | `0.151` | `0.038` | `0.040` | `0.500` | `0.00` | `0.000` |
| Dummy (`stratified`) | `0.125` | `0.126` | `0.126` | `0.490` | `0.126` | `0.125` | `0.126` | `0.490` | `0.00` | `0.000` |

(Note: DNN inference time measures the NumPy forward pass on the pre-built `float32` matrix; ML inference time includes `TfidfVectorizer.transform`.)

### Precision and recall (macro) on test

| Model | Clean Precision | Clean Recall | Pert Precision | Pert Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.894 | 0.894 | 0.870 | 0.869 |
| KNN | 0.782 | 0.767 | 0.774 | 0.761 |
| Decision Tree | 0.698 | 0.678 | 0.684 | 0.672 |
| Random Forest | 0.853 | 0.834 | 0.840 | 0.827 |
| Naive Bayes | 0.820 | 0.815 | 0.817 | 0.809 |
| SVM | 0.890 | 0.887 | 0.863 | 0.859 |
| Dummy (most_frequent) | 0.021 | 0.143 | 0.022 | 0.143 |
| Dummy (stratified) | 0.129 | 0.126 | 0.125 | 0.126 |
| DNN-Mini-Batch GD | 0.821 | 0.787 | 0.823 | 0.798 |
| DNN-Momentum | 0.813 | 0.785 | 0.833 | 0.811 |
| DNN-RMSProp | 0.811 | 0.795 | 0.817 | 0.807 |
| DNN-Adam | 0.791 | 0.777 | 0.817 | 0.808 |
| DNN-Best | 0.828 | 0.799 | 0.836 | 0.822 |
| DNN-Adam-Reg (supp.) | 0.828 | 0.803 | 0.839 | 0.826 |

**Two key observations (paired bootstrap, `results/stage6/paired_bootstrap_vs_svm.csv`):**
1. **ML vs DNN gap:** On perturbed test, `LR` (`+0.009 [-0.016, +0.035]`), `RF` (`-0.032`), `DNN-Best` (`-0.039 [-0.083, +0.003]`), and `DNN-Adam-Reg` (`-0.032 [-0.073, +0.012]`) overlap `SVM` within 95% group-bootstrap CIs; on clean test, `DNN-Best` (`-0.087`) and `DNN-Adam-Reg` (`-0.077`) fall significantly below `SVM`. As shown in Section 3, **almost the entire gap is Devanagari** (`DNN-Best`: **`0.857` Romanized** vs **`0.619` Devanagari**; `SVM`/`LR`: `0.873–0.881` Romanized vs `0.929` Devanagari).
2. **Why test exceeded val across every model (`LR 0.787 -> 0.894`, `SVM 0.796 -> 0.888`, `DNN-Best 0.789 -> 0.804`):** With `168` seeds per split and zero leakage, `test` simply drew fewer edge cases than `val`: `16` vs `22` `tricky` seeds, `1` vs `3` flagged rows, `55.4%` vs `64.9%` queries with OOV tokens, and slightly higher nearest-neighbor char cosine to train (`0.512` vs `0.486`, p95 `0.778` vs `0.710`). Do not treat the clean-test `0.894` score as typical deployment accuracy; CV mean (`0.816–0.818`) and val (`0.787–0.796`) are more conservative references.

---

## 7. Design-choice impact analysis

Every statement below uses executed results only from Stages 2–6.

- **Feature representation:** On the untouched test set (`robustness_word_vs_char.csv`, LR `C=10`), `TF-IDF char_wb (2-5)` clearly beat `word (1-2)` on clean (`0.894` vs `0.804`), code-mixed clean (`0.897` vs `0.798`), and auto-generated misspelled queries (`0.853` vs `0.740`), because subword n-grams stay active when spelling shifts or tokens are unseen. Densifying `13,113` char columns would cost `140.5 MB` (`float32`), so the DNN used `Chi2-2000` (`21.4 MB`). That choice kept efficiency high (`2.4–8.6 s` training) and matched ML on Romanized seeds (`0.857` vs `0.873`), **but accidentally dropped `95.4%` of Devanagari char n-grams**, causing `DNN-Best`'s `-31 pp` accuracy deficit on Devanagari test seeds (`0.619` vs `0.929`). Script-stratified feature selection or sparse input layers would be the obvious next experiment (not run here).
- **Activation (Task 7 OFAT, `1×128`, Mini-Batch GD `lr=0.1`, `100` ep, 3 seeds):** `ReLU` (`0.789`) and `Leaky ReLU` (`0.789`) were indistinguishable, `tanh` nearly matched (`0.787`), and `sigmoid` lagged (`0.653 ± 0.055`, train F1 `0.736`), showing slower convergence / saturation under fixed epochs with plain GD.
- **Initialization (Task 7 OFAT, depth 1, 3 seeds):** `random` (`N(0, 0.01^2)` -> `0.789`), `he` (`0.784`), and `xavier` (`0.784`) differed by `<= 0.005` at 1 hidden layer — pure noise. By contrast, deeper networks (`3–4` layers) with `random` init + plain GD collapsed to `F1 ≈ 0.037` in `3/3` seeds (deeper stacks with He/Xavier were not isolated in OFAT).
- **Optimizer (Task 6 controlled comparison, `2000-64-32-7`, `50` ep, lr-tuned per optimizer):** `Batch GD` (`50` updates) failed to move off uniform loss (`0.247 ± 0.073`, `0.89 s`); matching `4,400` updates raised it to `0.772` but cost `81.7 s`. `SGD` (`140,450` updates) reached `0.762 ± 0.010` in `43.4 s` (slow Python loop overhead). Mini-batch methods all trained in `1.9–4.3 s` (`4,400` updates): `Momentum` gave the best final val F1 (`0.787 ± 0.007`), `Mini-Batch GD` was noisiest (`train_loss` rose in `18/50` epochs, final `0.769`), while `RMSProp` (`0.751`) and `Adam` (`0.749`) converged fastest (Adam hit val F1 `>= 0.70` in `2` epochs / `0.13 s`) and then overfit sharply by epoch 50 (val loss `1.609` and `1.169`).
- **Learning rate (Task 6 sweep & Task 7 OFAT):** LR was the most sensitive parameter. With plain Mini-Batch GD (`100` ep), `0.1` reached `0.789`, `0.01` reached `0.415`, and `0.001 / 0.0001` stayed on the initial plateau (`F1 ≈ 0.04`, loss `~ln 7 = 1.946`). Conversely, applying `lr=0.1` to adaptive optimizers caused massive overfitting/instability (Adam final val loss `19.1`, RMSProp `14.4` in OFAT; `9.09` and `24.74` in Stage-4 sweep), and Momentum at `lr=0.1, beta=0.99` dropped to `0.530` with seed spread `0.168–0.713`.
- **Batch size (Task 7 OFAT, fixed `100` ep -> updates change `8×`):** `16` (`17,600` updates) scored `0.779`, `32` (`8,800`) scored `0.789`, `64` (`4,400`) scored `0.752`, and `128` (`2,200`) scored `0.697`. Larger batches degraded accuracy here, though batch size and update count were confounded in the fixed-epoch design.
- **Regularization (Task 8 val & Task 9 test):** Unregularised Adam overfit by epoch 5 (`train F1 0.972` vs `val F1 0.749`, `val loss 1.169`). `L2=1e-3` cut val loss to `0.695` (`+0.023` F1), `L1=1e-3` cut val loss to `0.730` (`+0.029` F1, `94.8%` near-zero weights), `dropout` alone gave no gain (`0.747–0.755` F1) and slowed updates (`1.42` vs `1.08 ms/upd`), and `early stopping` (`patience=3`) restored epoch 4/5 weights (`val loss 0.651`, `val F1 0.783`, `675` updates vs `4,400`, `~7×` faster). On the untouched test set, `DNN-Adam-Reg (supp.)` (`0.808` clean / `0.827` pert) **beat unregularised `DNN-Adam` (`0.780` clean / `0.809` pert)** by `+0.028 / +0.018` F1 while cutting training time from **`8.59 s -> 2.38 s`**.

---

## 8. Robustness Study & External Evaluation

- **(a) Cross-script transfer (`robustness_cross_script.csv`, exploratory):** Zero transfer in both directions (`Dev -> Rom`: `0.032` macro-F1 on `126` clean seeds; `Rom -> Dev`: `0.041` macro-F1 on `42` clean seeds) across `SVM`, `LR char`, and `LR word`. Without transliteration or cross-lingual embeddings, disjoint Unicode scripts share no n-grams and fall back to majority class.
- **(b) Word vs character features (`robustness_word_vs_char.csv`):** On `spellvar_auto` (`341` rows, `124` seeds), `TF-IDF char_wb` beat `TF-IDF word` by `+0.113` (`LR`: `0.853` vs `0.740`) and `+0.148` (`SVM g=scale`: `0.829` vs `0.681`). On `code_mixed_clean` (`123` seeds), `char_wb` beat `word` by `+0.099` (`LR`: `0.897` vs `0.798`).
- **(c) Subgroups (clean test, `robustness_subgroups.csv`; `*` = `<50` seeds, exploratory):**
  - `romanized` (`126`): LR `0.881`, SVM `0.873`, DNN-Best `0.857`, DNN-Adam-Reg `0.849`
  - `devanagari*` (`42`): LR `0.929`, SVM `0.929`, DNN-Adam-Reg `0.667`, DNN-Best `0.619`
  - `code_mixed` (`123`): LR `0.911`, SVM `0.911`, DNN-Adam-Reg `0.854`, DNN-Best `0.837`
  - `short_lt4*` (`19`): LR `0.789`, SVM `0.737`, DNN-Best `0.684`, DNN-Adam-Reg `0.684` (vs `>=4` tokens `149`: `0.906 / 0.906 / 0.812 / 0.819`)
  - `has_oov` (`93`): LR `0.882`, SVM `0.871`, DNN-Best `0.796` (vs `all_seen` `75`: `0.907 / 0.907 / 0.800`)
  - `tricky=y*` (`16`): LR `0.938`, SVM `0.875`, DNN-Best `0.875` (small sample)
- **(d) Synthetic perturbations (eval-only, 168 clean seeds, independent of `spell_map`):**
  - `random_casing`: **identical** to clean for every model (`SVM 0.888`, `DNN-Best 0.801`); ablation `SVM (lower=False)` collapses to `0.611` (`-0.277`), confirming lowercasing is essential.
  - `typos_mild_20pct` / `typos_strong_40pct`: graceful drop (`LR 0.894 -> 0.860 -> 0.859`; `SVM 0.888 -> 0.848 -> 0.843`; `DNN-Best 0.801 -> 0.778 -> 0.758`).
  - `vowel_drop_50pct` / `100pct`: steeper drop (`SVM 0.888 -> 0.730 -> 0.672`; `RF` suffers sharply at `100%`: `0.838 -> 0.415`; `DNN-Best 0.801 -> 0.680 -> 0.569`).
  - `combined_mild`: `SVM 0.748`, `LR 0.742`, `NB 0.706`, `DNN-Adam-Reg 0.696`, `DNN-Best 0.678`, `RF 0.644`.
- **(e) OOS handling & confidence thresholding (`oos_selected_threshold.csv`, threshold `tau` selected on val only for max routed macro-F1 at coverage `>= 0.70`):**
  - `LR` (`tau=0.40`): val coverage `0.852`, sel. acc `0.893`; **perturbed test** coverage `0.895`, sel. acc **`0.916`** (vs `0.870` raw), OOS AUC `0.964`.
  - `DNN-Adam-Reg` (`tau=0.30`): **perturbed test** coverage `0.980`, sel. acc `0.837` (vs `0.827` raw), OOS AUC `0.946`.
  - `DNN-Best` (`tau=0.15`): uncalibrated soft threshold kept `100%` coverage (no gain from thresholding at `>=0.15`; OOS AUC `0.946`).
- **(f) External scraped FAQ check (`SRC08`, 139 deduplicated English rows; keyword-rule labels, circular, no `out_of_scope`, `fees` `n=7`):** `DNN-Adam-Reg` `0.885` acc (`0.846` 6-class F1, `1` OOS), `DNN-Best` `0.871` (`0.823`, `0` OOS), `RF` `0.871` (`0.844`), `LR` `0.856` (`0.820`), `NB` `0.849` (`0.779`), `DT` `0.842` (`0.837`), `SVM` `0.806` (`0.785`), `KNN` `0.727` (`0.649`). `exams` (`0.50–0.81`) and `hostel` (`0.50–0.64`) recall dropped most due to wording shift (e.g., *Free-Messing*, *HRA*, *withheld*).

---

## 9. Error Analysis (Clean Test Seeds, Read-Only)

Across the `168` clean test seeds, `SVM` missed `19` and `DNN-Best` (seed 42) missed `34` (`40` unique error queries total, all saved in `results/stage6/error_analysis_categorized.csv`). No model was tuned on these errors.

**Cause breakdown (all 40 errors):** `code_mixing` **17** (mostly Devanagari queries starved by `Chi2-2000`), `class_overlap` **12**, `short_text` **7**, `ambiguity` **3**, `label_noise` **1**.

Selected real examples (18 of 40):

| Query | Script | True | SVM | DNN-Best | `chi2_nnz` | Cause |
|---|---|---|---|---|---:|---|
| परीक्षा कब से शुरू हो रही है | dev | exams | exams | out_of_scope | `0` | `code_mixing` (exact zero-vec bias fallback, conf `0.448`) |
| रिजल्ट कब घोषित होगा | dev | exams | exams | out_of_scope | `0` | `code_mixing` (exact zero-vec bias fallback, conf `0.448`) |
| परीक्षा केंद्र कहाँ बनाया गया है | dev | exams | exams | out_of_scope | `0` | `code_mixing` (exact zero-vec bias fallback, conf `0.448`) |
| नौकरी | dev | placement | placement | out_of_scope | `0` | `short_text` (1 word + zero-vec bias fallback) |
| कुल खर्च कितना आएगा चार साल का | dev | fees | fees | out_of_scope | `1` | `code_mixing` (only 1 active feature) |
| फ्रेशर की सैलरी कितनी होती है | dev | placement | placement | out_of_scope | `2` | `code_mixing` (only 2 active features) |
| क्या मुझे प्रवेश परीक्षा से छूट मिलेगी | dev | admission | exams | exams | `3` | `class_overlap` (*pravesh pariksha*) |
| पेमेंट हो गया लेकिन रसीद नहीं आई | dev | fees | exams | placement | — | `class_overlap` (2 OOV tokens) |
| मार्कशीट बनवाने का शुल्क कितना है | dev | fees | fees | out_of_scope | `1` | `class_overlap` (`tricky=y`; DNN starved) |
| late entry ke liye permission chahiye? | rom | hostel | admission | admission | — | `class_overlap` (entry vs admission) |
| active backlog ke saath company mein apply... | rom | placement | admission | hostel | — | `class_overlap` (backlog + company) |
| parking ki suvidha hai kya | rom | out_of_scope | hostel | exams | — | `class_overlap` (`campus_other` vs hostel) |
| bijli chali jaye to generator hai? | rom | hostel | out_of_scope | out_of_scope | `6` | `ambiguity` (3 OOV, no hostel cue) |
| CSE 3rd sem ka syllabus | rom | exams | out_of_scope | out_of_scope | — | `ambiguity` (no exam keyword) |
| accommodation available? | rom | hostel | admission | out_of_scope | — | `short_text` (2 words) |
| sensex kitna hai | rom | out_of_scope | fees | fees | — | `short_text` (*kitna* triggers `fees`) |
| urgent hai | rom | out_of_scope | placement | fees | — | `short_text` (vague, 2 words) |
| construction worker ke bachchon ke liye yojana | rom | scholarships | admission | scholarships | — | `label_noise` (welfare phrasing, 3 OOV) |

*(3 other zero-vector Devanagari test seeds happened to have true label `out_of_scope`, so `DNN-Best` scored them "correct" solely via its prior bias.)*

---

## 10. Limitations

1. **Synthetic single-source data & partial human review:** All training/val/test seeds come from one LLM (`SRC07`), `71.8%` of rows are programmatic variants (`SRC06`), only the `166`-row priority queue was reviewed by Annotator `A` (`967` non-priority seeds unreviewed; Stage 2–6 logs remain on the frozen pre-review snapshot), and Cohen's kappa / variant spot-checks were skipped.
2. **Small clean-test sample:** `168` independent seeds (`22–25`/class) give `±0.05–0.06` confidence intervals; differences below `~0.04` F1 should not be over-interpreted.
3. **Subgroup & cross-script sample size:** Devanagari (`42` clean test seeds), Hindi (`28`), English (`17`), short queries (`19`), and `tricky=y` (`16`) are all exploratory.
4. **Feature selection asymmetry:** `Chi2-2000` dropped `95.4%` of Devanagari char n-grams; evaluating script-balanced selection or a sparse-input DNN was out of scope here.
5. **Compute & tuning bounds:** Single-CPU timings; SVM grid capped at 10 candidates; DT optimum and mini-batch GD / L1 optimum sat on grid edges; OFAT misses interactions (e.g., depth × init).

---

## 11. Figures Index (`results/figures/`)

- Stage 2: `01_class_distribution.png`, `02_length_script_by_label.png`, `03_vocabulary.png`, `04_leakage_nn_cosine.png`, `05_preprocessing_ablation.png`, `06_feature_comparison.png`
- Stage 3: `07_ml_cv_vs_val.png`, `08_ml_hyperparameter_sensitivity.png`
- Stage 4: `09_dnn_lr_sweep.png`, `10_dnn_optimizer_comparison.png`, `11_dnn_f1_updates_time.png`
- Stage 5: `12_tuning_random_search.png`, `13_tuning_ofat.png`, `14_tuning_curves.png`, `15_reg_learning_curves.png`, `16_reg_strength_sweeps.png`, `17_reg_before_after.png`, `18_reg_time.png`
- Stage 6: `19_final_ml_vs_dnn.png`, `20_confusion_matrices.png`, `21_final_time_comparison.png`, `22_roc_curves.png`, `23_robustness_transfer_wordchar.png`, `24_robustness_perturbations.png`, `25_oos_coverage_accuracy.png`, `26_external_faq_eval.png`

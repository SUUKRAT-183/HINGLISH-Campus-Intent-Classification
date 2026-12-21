# Handoff (ALL STAGES 1–7 COMPLETE)

All mandatory assignment requirements (Tasks 1–9, Robustness a–e + external SRC08 check, Edge-case pytest suite, Design-choice impact analysis, Report, and final submission ZIP) are implemented, executed, and verified.

## What was fixed and completed in the final session
1. **Canonical split stability (`src/splits.py`):** `load_dataset()` now reads `data/processed/splits.csv` directly when present (`2,809 / 601 / 601`, `797 / 168 / 168` seeds, 0 leakage) because `StratifiedGroupKFold` under `sklearn 1.7.2` otherwise shifts the counts to `2,818 / 582 / 611`.
2. **Stage 5 Task 8 sync (`src/reg_experiments.py`, `results/regularization/`, `notebooks/04_tuning_regularization.py/.ipynb`):** Restored `pick_best()`, `headline_configs()`, `val_predictions()`, tied-setting count, and notebook-safe CLI guard; ran the 8 missing runs (`early_stopping patience=5` seeds 43/44, `patience=10` seeds 42/43/44, `combined` seeds 42/43/44) to complete 54/54 runs; added Part B to Notebook 04 and rebuilt/executed cleanly (`tests/test_reg.py`: 33/33 passed).
3. **Stage 6 / Task 9 (`src/stage6_eval.py`, `src/stage6_plots.py`, `notebooks/05_final_eval_robustness.py/.ipynb`, `results/stage6/`, figures `19–26`):**
   - Refit all 6 tuned ML models + 4 Stage-4 DNN optimizers + pre-registered `DNN-Best` (Task-7 winner, val `0.7894`) + supplementary `DNN-Adam-Reg` (Task-8 combined, val `0.7835`) + 2 dummy baselines on `train` only, scored untouched `test` once (clean `168` seeds + perturbed `601` rows).
   - Fixed case-sensitivity bug for `tricky` (`'y'` lowercase in `dataset.csv`) and regenerated `robustness_subgroups.csv` + `fig 23`.
   - Saved `chi2_script_diagnostic.json` documenting why DNN trailed ML on clean test: `Chi2-2000` dropped `95.4%` of Devanagari char n-grams (`159 / 3,421` kept), yielding `9.4` mean nonzero entries and `7/42` all-zero Devanagari clean test seeds (`DNN-Best`: `0.857` Rom vs `0.619` Dev; `SVM`/`LR`: `0.873–0.881` Rom vs `0.929` Dev).
   - Ran robustness a–e (cross-script transfer collapse, word vs char on code-mixed/misspelled, subgroups with exploratory tags, synthetic typo/vowel-drop/casing perturbations + `lower=False` check, val-selected OOS threshold coverage-vs-accuracy) + deduplicated `SRC08` external FAQ eval (139 rows, 1 dup dropped).
   - Categorised all 40 clean test errors (`error_analysis_categorized.csv`: `code_mixing` 17, `class_overlap` 12, `short_text` 7, `ambiguity` 3, `label_noise` 1).
4. **Stage 7 (`tests/test_edge_cases.py`, `docs/report.md`, `docs/ethics_privacy.md`, `docs/requirements_matrix.md`, `README.md`, final ZIP):**
   - Full pytest suite: **191 passed, 0 failed** (`pytest tests -q`).
   - Updated `docs/ethics_privacy.md` to mention `SRC08` accurately.
   - Wrote concise, honest `docs/report.md` with exact executed results and required `Design-choice impact analysis`.

## Key headline numbers (untouched test, seed 42..44 for DNN)
- `Logistic Regression`: clean F1 `0.894`, pert F1 `0.868`, pert AUC `0.982`
- `SVM`: clean F1 `0.888`, pert F1 `0.859`, pert AUC `0.974`
- `Random Forest`: clean F1 `0.838`, pert F1 `0.827`, pert AUC `0.972`
- `Naive Bayes (ComplementNB)`: clean F1 `0.805`, pert F1 `0.805`, pert AUC `0.972`
- `KNN`: clean F1 `0.761`, pert F1 `0.759`, pert AUC `0.948`
- `Decision Tree`: clean F1 `0.683`, pert F1 `0.675`, pert AUC `0.885`
- `DNN-Best (Task 7)`: clean F1 `0.804 ± 0.004`, pert F1 `0.822 ± 0.005`, pert AUC `0.975`
- `DNN-Adam-Reg (supp.)`: clean F1 `0.808 ± 0.002`, pert F1 `0.827 ± 0.005`, pert AUC `0.976` (2.38 s vs 8.59 s Adam baseline)

## Optional items left for the user (not required to rerun code)
- Priority review in `data/annotation/seeds_reviewed.csv` is **`166 / 1,133` complete** (`166 / 166` priority queue reviewed by Annotator `A`, `5` label edits vs `label_intended`, `3` deviating from written Rule 1; `967` non-priority seeds unreviewed). `data/processed/dataset.csv` stays on the frozen pre-review snapshot so Stages 2–6 logs remain reproducible (`src/build_dataset.py` now propagates seed edits to child variants when rebuilt).
- Second-annotator Cohen's kappa (`kappa_*_sheet_B.csv`) and variant spot-check (`translit_spotcheck.csv`) remain skipped by project decision and are disclosed in `docs/report.md`.
- Note: if you later want the 5 edits applied to `dataset.csv` (after resolving the 3 Rule-1 `hostel`/`fees` rows), run `python src/build_dataset.py` and re-run Stages 2–6.

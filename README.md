# Hinglish Campus Helpdesk Intent Classification

Intent detection for a campus chatbot over Devanagari, Romanized and code-mixed queries (7 labels).
Course project UCS551. Data is synthetic (LLM-drafted seeds + program-generated variants); see docs/ethics_privacy.md.

## Setup
    conda create -n ucs551 python=3.11 -y
    conda activate ucs551
    pip install -r requirements.txt

## Rebuild the Stage 1 data (run from project root, seed 42)
    python src/build_seeds.py
    cd src
    python merge_sources.py --default-date 2026-12-20
    python near_dups.py prune
    python finalize_seeds.py
    python make_annotation_sheets.py review --seeds ../data/interim/seeds_final.csv --force
    python translit.py generate --input ../data/annotation/seeds_reviewed.csv --out ../data/interim/auto_variants.csv --n-spellvar 3 --allow-unreviewed --drop-partial
    python build_dataset.py
    python validate_dataset.py ../data/processed/dataset.csv

## After you review (does not need me)
1. Open data/annotation/seeds_reviewed.csv, check `label`/`mix_type`, put your code in `annotator`.
2. Give kappa_pilot_sheet_A.csv / _B.csv (and main) to two people. Then `python kappa.py compute --stage pilot`.
3. Fill `verdict` in data/annotation/translit_spotcheck.csv, then `python translit.py spotcheck-report`.
4. Re-run generate WITHOUT --allow-unreviewed, then build_dataset.py with --variants data/interim/auto_variants_checked.csv.

## Stage 2 (EDA, preprocessing, features)
    python -m pytest tests -q
    cd notebooks
    python ../src/py2nb.py 01_preprocessing_eda_features.py 01_preprocessing_eda_features.ipynb
    jupyter nbconvert --to notebook --execute --inplace 01_preprocessing_eda_features.ipynb
Outputs: data/processed/splits.csv, results/{leakage,eda_summary,feature_config}.json, results/{preprocessing_ablation,feature_comparison,top_terms_by_label}.csv, results/figures/. Heavy runs are cached in results/cache/ (delete it or set FORCE=True to recompute).
Note: labels are LLM drafting labels with no human verification.

## Stage 3 (traditional ML, Task 4)
    cd src && python ml_search.py "Logistic Regression" "SVM" "KNN" "Decision Tree" "Random Forest" "Naive Bayes"   # one model per call if slow (SVM about 3 min, RF about 2.5 min on 1 CPU)
    cd ../notebooks && python ../src/py2nb.py 02_ml_models.py 02_ml_models.ipynb && jupyter nbconvert --to notebook --execute --inplace 02_ml_models.ipynb
Outputs: results/ml/ (best_*.json, cv_*.csv, valpred_*.csv), results/ml_summary.csv, figures 07-08. The test split is not used in Stage 3.

## Stage 4 (scratch DNN + optimisers, Tasks 5-6)
    python -m pytest tests -q                      # 99 tests incl. banned-import scan and gradient checks
    cd src
    for m in "Batch GD" "Mini-Batch GD" "Momentum" "RMSProp" "Adam"; do python dnn_experiments.py sweep "$m"; done
    python dnn_experiments.py sweep "SGD"          # about 3 min (batch size 1); resumable per learning rate
    for m in "Batch GD" "Mini-Batch GD" "Momentum" "RMSProp" "Adam" "SGD"; do python dnn_experiments.py main "$m"; done
    python dnn_experiments.py bgd_ext              # about 4 min (4,400 full-batch updates x 3 lrs); resumable
    cd ../notebooks && python ../src/py2nb.py 03_dnn_scratch.py 03_dnn_scratch.ipynb && jupyter nbconvert --to notebook --execute --inplace 03_dnn_scratch.ipynb
`src/dnn.py` and `src/optimizers.py` import only numpy and the standard library; the notebook embeds them verbatim (`# %% [include]`). Outputs: results/dnn/, figures 09-11. The test split is not used.

## Real-data FAQ scraping (Task 1 collection code, external evaluation set only)
    python src/scrape_faq.py --urls data/raw/scrape_urls.txt     # from the project root; needs requests + beautifulsoup4; 3 s delay, robots.txt obeyed
    python src/check_external.py                                  # class spread, flags, 30 sample rows to eyeball
Outputs: data/raw/scraped/faq_questions_raw.csv (all kept questions, URL, access date, page sha256), data/raw/scraped/scrape_log.csv (per-URL robots decision/status), data/processed/external_eval.csv (questions with an unambiguous keyword label, 140 rows), source SRC08 in data/raw/source_log.csv.
These rows are an EXTERNAL evaluation set: never part of train/val/test, labels are keyword-rule guesses (not human), English only, no out_of_scope rows, and one row duplicates a dataset seed. Re-running the scraper overwrites these three files.

## Stage 5 (Task 7 hyper-parameter tuning; Task 8 regularisation)
    python -m pytest tests -q                                      # 154 tests incl. tests/test_tuning.py and tests/test_reg.py
    cd src
    python dnn_tuning.py search --n 40 --budget-s 230              # own random search; resumable, repeat until "search complete" (about 6.7 min)
    python dnn_tuning.py confirm --k 5                             # top 5 re-run on seeds 42/43/44, writes best_config.json
    python dnn_tuning.py ofat --budget-s 230                       # one-factor-at-a-time around the winner; resumable (about 14 min training in total)
    python tuning_report.py                                        # tables + figures 12-14 from the saved results
    cd ../notebooks && python ../src/py2nb.py 04_tuning_regularization.py 04_tuning_regularization.ipynb && jupyter nbconvert --to notebook --execute --inplace 04_tuning_regularization.ipynb
Outputs: results/tuning/ (every trial: configuration, seed, train/val loss and macro-F1, updates, timings), figures 12-14. The tuner is our own code (no sklearn search class; tests enforce it) and uses train + validation only; the test split is not used.
Task 8 (L1, L2, inverted dropout, early stopping, combined; all implemented from scratch in src/dnn.py, validation data only):
    cd src
    python reg_experiments.py run [--budget-s 230]                 # 51 sweep runs (17 settings x seeds 42/43/44); resumable, skips saved runs (about 1.5 min in total)
    python reg_experiments.py combined                             # best L2 + best dropout + best patience (3 runs); writes reg_selected.json
    python reg_experiments.py valpreds                             # re-trains the 6 headline configs deterministically, saves val predictions (about 70 s)
    python reg_report.py                                           # tables, grouped paired bootstrap, figures 15-18 from the saved results (about 3 s)
    cd ../notebooks && python ../src/py2nb.py 04_tuning_regularization.py 04_tuning_regularization.ipynb && jupyter nbconvert --to notebook --execute --inplace 04_tuning_regularization.ipynb   # Part A + Part B, about 15 s
Outputs: results/regularization/ (reg_runs.csv 54 runs, reg_hist.csv per-epoch curves, reg_selected.json, val_preds.csv, reg_summary.csv, reg_paired.csv, reg_bootstrap.csv, reg_findings.json), figures 15-18. Result in one line: against the Stage 4 Adam baseline (val macro-F1 0.749, val loss 1.169, which overfits from epoch 5), L2, L1 and early stopping cut validation loss to 0.65-0.73 and raise macro-F1 by only +0.02 to +0.035 (borderline: the grouped bootstrap CI excludes zero only for L2 and the combined setting, and only just); dropout did not help; none of the variants is distinguishable from Stage 4 Momentum / the tuned DNN / the SVM. Validation only; the test split is untouched until Stage 6.

## Stage 6 (Task 9 final test evaluation, robustness study, error analysis)
    cd src && python -u stage6_eval.py          # ~2.5 min on 1 CPU; loads canonical data/processed/splits.csv and scores test ONCE
    python stage6_plots.py                      # generates figures 19-26 from saved CSVs/JSONs
    cd ../notebooks && python ../src/py2nb.py 05_final_eval_robustness.py 05_final_eval_robustness.ipynb && jupyter nbconvert --to notebook --execute --inplace 05_final_eval_robustness.ipynb
Outputs: `results/stage6/` (`final_results.csv`, `dnn_test_seeds.csv`, `ovr_roc_auc_per_class.csv`, `confusion_matrices.json`, `roc_curves.json`, `paired_bootstrap_vs_svm.csv`, `chi2_script_diagnostic.json`, `robustness_*.csv`, `oos_*.csv`, `external_eval_*.csv`, `error_analysis_categorized.csv`) and figures 19-26.
Note on splits: `src/splits.py` loads `data/processed/splits.csv` directly so train/val/test partitions stay identical (`2809 / 601 / 601`) across scikit-learn versions.

## Stage 7 (edge-case tests, report, final package)
    python -m pytest tests -q                   # 191 tests incl. banned-import AST scan, tuner scan, Task 8 checks, and edge cases
Read `docs/report.md` (includes the Design-choice impact analysis, synthetic-data disclosure, and limitations) and `docs/requirements_matrix.md`.

## End-to-end run order summary
1. Data (optional rebuild): `src/build_seeds.py` -> `merge_sources.py` -> `near_dups.py prune` -> `finalize_seeds.py` -> `make_annotation_sheets.py review` -> `translit.py generate --n-spellvar 3` -> `build_dataset.py` -> `validate_dataset.py`.
2. `notebooks/01_preprocessing_eda_features.ipynb` (Tasks 2-3).
3. `src/ml_search.py` + `notebooks/02_ml_models.ipynb` (Task 4).
4. `src/dnn_experiments.py` + `notebooks/03_dnn_scratch.ipynb` (Tasks 5-6).
5. `src/dnn_tuning.py` + `src/tuning_report.py` + `src/reg_experiments.py` + `src/reg_report.py` + `notebooks/04_tuning_regularization.ipynb` (Tasks 7-8).
6. `src/stage6_eval.py` + `src/stage6_plots.py` + `notebooks/05_final_eval_robustness.ipynb` (Task 9 + robustness).
7. `python -m pytest tests -q` + `docs/report.md`.

## Streamlit interactive demo
    streamlit run app.py
Opens a local browser interface (`http://localhost:8501`) with a live Hinglish/Devanagari/English query classifier (all 6 ML models + `DNN-Best` + `DNN-Adam-Reg`, confidence threshold fallback, batch CSV tester), saved benchmark tables, robustness diagnostics (incl. the `Chi2-2000` Devanagari sparsity finding), figures `01–26`, error analysis filter, and rendered project docs.

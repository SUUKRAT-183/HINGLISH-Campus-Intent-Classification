# Requirements matrix (updated end of Stage 3)

Status: DONE = artifact exists and was run; PENDING-YOU = needs your input; TODO = later stage.

| # | Requirement | Artifact | Evidence | Status |
|---|---|---|---|---|
| T1 | Problem, users, labels, scope | docs/annotation_guide.md (top) | file | DONE |
| T1 | Source log (SRC03 unused, SRC07 added) | data/raw/source_log.csv | file | DONE |
| T1 | Annotation guide: inclusion/exclusion, 3+ examples/label, ambiguous/multi-intent/OOS/uncertain rules | docs/annotation_guide.md | file | DONE |
| T1 | Privacy and ethics statement | docs/ethics_privacy.md | file | DONE |
| T1 | Raw dataset preserved | data/raw/seeds/seeds_llm.csv + MANIFEST.sha256 | sha256 | DONE |
| T1 | Data collection code | src/build_seeds.py, merge_sources.py, translit.py, check_robots.py | ran build_seeds, merge, generate | DONE (no web scraping used) |
| T1 | Processed dataset with seed_id | data/processed/dataset.csv | validate_dataset.py: 0 errors | DONE, PROVISIONAL labels |
| T1 | Human label review | data/annotation/seeds_reviewed.csv | annotator column empty | SKIPPED by decision; report states labels are unverified drafting labels |
| T1 | Inter-annotator kappa | kappa sheets A/B (pilot 50, main 200), src/kappa.py | no annotations yet | SKIPPED by decision |
| T1 | Variant spot-check | data/annotation/translit_spotcheck.csv (624 sampled rows) | verdict column empty | SKIPPED by decision |
| T2 | Missing/duplicate/inconsistent checks, class distribution + statistics, normalisation, tokenisation, stopwords (ablation), imbalance decision, plots, grouped stratified split, leakage check | notebooks/01_preprocessing_eda_features.ipynb; src/preprocess.py, splits.py; data/processed/splits.csv; results/leakage.json, preprocessing_ablation.csv, eda_summary.json; results/figures/01-05 | executed: 0 integrity problems, split 2809/601/601, 0 leaks, ablation table; tests/test_stage2.py | DONE |
| T3 | BoW vs TF-IDF (word + char), Chi2/MI/SVD with vs without, densification note | same notebook; src/features.py, stage2_experiments.py; results/feature_comparison.csv, feature_config.json; figure 06 | executed: 4 representations x 8 reducer settings x 2 models, val macro-F1 + paired group-bootstrap CIs; densification MB measured | DONE |
| T4 | KNN, DT, RF, NB (+ LR, SVM) with cross-validated tuning on train only (StratifiedGroupKFold by seed_id) | notebooks/02_ml_models.ipynb; src/ml_search.py; results/ml/*, results/ml_summary.csv; figures 07, 08 | executed: 6 models tuned (grid or random search, 35-100 fits each), val macro-F1 0.664-0.796 with CIs, tuned vs default, paired comparison, sensitivity plots; test not used | DONE (SVM grid reduced to 10 candidates; DT optimum on grid edge; stated in notebook) |
| T5 | NumPy DNN + correctness checks | dnn.py, DNN notebook | | TODO |
| T6 | Six optimizers + controlled comparison | optimizers.py | | TODO |
| T7 | Own random search, CSV log, OFAT plots | tuner | | TODO |
| T8 | L1, L2, inverted dropout, early stopping | dnn.py | | TODO |
| T9 | Final table, ROC-AUC, error analysis (15+), required plots | Stage 6 | | TODO |
| R | Robustness a-e | Stage 6 | | TODO |
| E | Edge-case pytest, banned-import pytest | tests/test_stage2.py, tests/test_ml_search.py | pytest: 31 passed | PARTIAL (banned-import test arrives with dnn.py, Stage 4; full edge-case suite Stage 7) |
| S | README, report, design-choice analysis, final ZIP | Stage 7 | | TODO |

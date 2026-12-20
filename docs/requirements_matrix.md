# Requirements matrix (updated end of Stage 4)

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
| T5 | NumPy-only DNN: configurable layers/neurons; random/Xavier/He init; sigmoid/tanh/ReLU/Leaky ReLU; softmax + categorical CE; matrix forward; manual backprop; in-place parameter updates; shuffled mini-batches; predict; per-epoch train/val loss+accuracy(+val macro-F1); gradient check | src/dnn.py (defined verbatim inside notebooks/03_dnn_scratch.ipynb); tests/test_dnn.py | executed: numerical gradient check 24 configs (4 activations x 3 inits x plain/+L1+L2+dropout), worst relative error 2.5e-06; banned-import AST scan passes and is proven to flag torch/tensorflow/keras/jax/autograd/sklearn/MLPClassifier; notebook-defined code = src module (identical weight hash); output layer is softmax + categorical CE only (binary CE/sigmoid output not implemented: PDF says 'or') | DONE |
| T6 | Batch GD, SGD, Mini-Batch GD, Momentum, RMSProp, Adam from scratch + controlled comparison (convergence, time, #updates, train/val loss, performance, stability) | src/optimizers.py; src/dnn_experiments.py; notebooks/03_dnn_scratch.ipynb; results/dnn/*; figures 09-11 | executed: per-optimizer lr sweep over the PDF grid (24 runs, seed 42), 3-seed main runs (18 runs), Batch GD matched-update run (3 runs); same architecture 2000-64-32-7, same initial weights (hash check), same partitions, 50 epochs; lr/batch size/epochs/updates/time reported; optimizer unit tests; validation only | DONE (lr selected on one seed; MBGD best lr on grid edge; see notebook limitations) |
| T7 | Own random search, CSV log, OFAT plots | tuner | | TODO |
| T8 | L1, L2, inverted dropout, early stopping | src/dnn.py (implemented + unit/gradient-tested in Stage 4); experiments in Stage 5 | gradient check with L1+L2+dropout mask passes; early-stopping/L1/L2 unit tests pass; NO regularisation experiments or learning-curve analysis yet | PARTIAL (code done, analysis TODO Stage 5) |
| T9 | Final table, ROC-AUC, error analysis (15+), required plots | Stage 6 | | TODO |
| R | Robustness a-e | Stage 6 | | TODO |
| E | Edge-case pytest, banned-import pytest | tests/test_stage2.py, tests/test_ml_search.py, tests/test_dnn.py | pytest: 99 passed (31 earlier + 68 new, incl. AST banned-import scan, gradient checks, optimizer hand-computed steps, determinism, early stopping, notebook-embeds-modules check) | PARTIAL (banned-import DONE; full edge-case suite Stage 7) |
| S | README, report, design-choice analysis, final ZIP | Stage 7 | | TODO |

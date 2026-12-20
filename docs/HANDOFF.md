# Handoff (end of Stage 4; next = Stage 5, wait for "next")

Read this, then docs/requirements_matrix.md and README.md. USER RULES (first message): follow every PDF requirement and keep the matrix updated; run everything and report only real outputs, never invent results (mark unrun code); scratch DNN is NumPy-only (src/dnn.py and src/optimizers.py import only numpy + stdlib; a pytest must FAIL on any banned import; no TensorFlow/Keras/PyTorch/JAX/autograd/MLPClassifier); the Task-7 tuner is my own code, not sklearn's search; fit vectorizers/selectors/SVD on train only; split stays stratified by label + grouped by seed_id (70/15/15, seed 42); test set used once at the end, reported as clean test (seeds only) and perturbed test (seeds + variants); same partitions for all models; report lr, batch size, epochs, seeds, compute budget and timing for every experiment; avoid overclaiming (about 22-25 clean-test queries per class, small gaps = noise, subgroup/cross-script = exploratory, data synthetic); DNN notebook must show the full scratch implementation, not only import it; contribution = dataset + robustness study, never a novel algorithm. FINAL DECISIONS: 7 labels (admission, fees, hostel, exams, placement, scholarships, out_of_scope; tie-breaks in docs/annotation_guide.md); LLM-drafted synthetic data; labels are UNVERIFIED drafting labels (human review, kappa, variant spot-check skipped; the report must say so; if added later, rerun everything from data/processed/dataset.csv). Style: short replies, code in files not chat, one stage at a time then stop and wait for "next", at stage end and on "save state" give the ZIP and update this file.

## Done and actually run
- Stage 1: dataset 4,011 rows = 1,133 seeds + 2,878 variants. Stage 2 (notebooks/01_preprocessing_eda_features.ipynb): 0 integrity problems; split train 2809 / val 601 / test 601 rows (797/168/168 seeds; clean test = 168 queries), 0 leaks (data/processed/splits.csv); decisions: default normalisation, no stopword removal, spell_map OFF (circular), no class re-weighting; features (results/feature_config.json): ML = TF-IDF char_wb 2-5 min_df 2 (13,113 cols), DNN input = Chi2 top-2000 on it (21.4 MB dense float32 train; convention picked on val, not pre-registered). Task 3: four representations within noise of each other (val macro-F1 0.76-0.79, CIs about +-0.06); Chi2-2000 within noise of none; SVD worse.
- Stage 3 (notebooks/02_ml_models.ipynb, src/ml_search.py, results/ml/, results/ml_summary.csv, figures 07-08). StratifiedGroupKFold(5, shuffle, seed 42, groups=seed_id) on train only, vectorizer refitted in every fold, selection = macro-F1; val scored once per model; test NOT touched. Real results (CV macro-F1 mean+-std / val macro-F1 [95% CI] / untuned default val):
  - SVM (rbf, C=10, gamma=0.3): 0.818+-0.026 / 0.796 [0.730, 0.849] / 0.814; train fit 2.8 s, 0.67 ms/query
  - Logistic Regression (C=10): 0.816+-0.015 / 0.787 [0.724, 0.846] / 0.774; 0.54 s
  - Random Forest (300 trees, sqrt, min_leaf 2, no depth cap): 0.759+-0.031 / 0.754 [0.682, 0.800] / 0.763; 3.1 s
  - Naive Bayes (ComplementNB, alpha 1): 0.761+-0.031 / 0.746 [0.677, 0.811] / 0.716
  - KNN (cosine, k=31, distance weights): 0.701+-0.025 / 0.680 [0.618, 0.747] / 0.516
  - Decision Tree (gini, depth 40, min_leaf 10): 0.655+-0.042 / 0.664 [0.592, 0.720] / 0.671
  - Paired val diff vs SVM: LR -0.010 and RF -0.042 within noise; NB -0.050 borderline; KNN -0.117 and DT -0.132 clearly lower. Majority baseline val macro-F1 0.037. Top pair (SVM, LR) not separable.
- tests: 31 pytest tests passed after Stage 3 (test_stage2.py, test_ml_search.py); 99 pass after Stage 4 (adds tests/test_dnn.py).

## Known limitations (already written in the notebooks; repeat in the report)
- SVM grid cut from 26 to 10 candidates (300 s tool limit); best gamma 0.3 is the smaller of two values tried. Decision Tree optimum sits on its grid edge (min_samples_leaf=10, max_depth=40), not widened. DT/RF use random search (20/10 candidates). Tuned SVM/RF/DT scored slightly below their untuned defaults on val (inside noise; selection was by CV and not changed after seeing val). All ML models share one feature set. In-fold train macro-F1 is about 1.0 for LR/SVM/KNN (large train-CV gap).
- Timings are single runs on 1 shared CPU.

## Stage 4 DONE and actually run (Tasks 5-6)
Files: src/optimizers.py (BatchGD, SGD, MiniBatchGD, Momentum, RMSProp, Adam, make_optimizer; in-place update, `batch_size(n)` policy, `n_updates`), src/dnn.py (Activation, init_weights random/xavier/he, softmax, cross_entropy, accuracy, macro_f1, class DNN(n_in, n_out, hidden, activation, init, l1, l2, dropout, seed, dtype) with forward/loss_and_grads/predict/evaluate/param_hash, fit(net, X, y, Xv, yv, optimizer, epochs, seed, eval_every, early_stopping=dict(patience, min_delta, monitor, restore_best)), gradient_check), src/dnn_experiments.py (CLI sweep/main/bgd_ext; `load_xy()` builds TRAIN and VAL only; CFG; `select_lr`), src/py2nb.py (now supports `# %% [include] path`, exposes `chunks()`), tests/test_dnn.py, notebooks/03_dnn_scratch.py/.ipynb (executed; embeds both modules verbatim as code cells, edit the .py and rebuild), results/dnn/ (gradcheck.csv, lr_sweep_summary.csv, sweep_*.csv, sweep_hist_*.csv, main_*.csv, main_hist_*.csv, main_all_runs.csv, main_summary_mean_std.csv, bgd_ext.csv, bgd_ext_hist.csv), figures 09_dnn_lr_sweep, 10_dnn_optimizer_comparison, 11_dnn_f1_updates_time. pytest: 99 passed.
Setup: 2000-64-32-7 (130,375 params), ReLU, He, softmax+CE, float32, no regularisation, input = Chi2-2000 of TF-IDF char_wb 2-5 (train-fit), 50 epochs, batch 32 (Batch GD = all rows, SGD = 1), momentum 0.9, RMSProp rho 0.9, Adam 0.9/0.999, eps 1e-8; seeds 42/43/44 (init + shuffle); same init hash across optimisers per seed (verified). lr swept over {0.1, 0.01, 0.001, 0.0001} per optimiser on seed 42, selected by lowest best-epoch VAL loss: Batch GD 0.1, SGD 0.001, Mini-Batch GD 0.1, Momentum 0.01, RMSProp 0.001, Adam 0.001.
Real results (val, mean +- std over 3 seeds; final = epoch 50; best = best epoch picked on val, optimistic):
- Batch GD: 50 updates, 0.9 s, final val F1 0.247+-0.073, val loss 1.910 (ln7 = 1.946): budget-limited. Matched-update run (4,400 updates, 1 seed): lr 0.1 best val loss 0.678 (epoch 1640), final F1 0.772, 81.7 s (18.6 ms/update).
- SGD: 140,450 updates, 43.4+-2.4 s, final F1 0.762+-0.010, best F1 0.769, best val loss 0.692 at epoch 49 (budget-limited); val F1>=0.70 after 19.3 epochs / 17.1 s.
- Mini-Batch GD: 4,400 updates, 1.9 s, final F1 0.769+-0.005, best 0.791, best val loss 0.697 (epoch 24.7); noisiest (train loss up in 18/50 epochs, max jump 0.27+-0.21, val-F1 std last 10 epochs 0.026).
- Momentum: 2.9 s, final F1 0.787+-0.007, best 0.795, best val loss 0.692 (epoch 22).
- RMSProp: 4.3 s, final F1 0.751+-0.003, best 0.781, best val loss 0.673 at epoch 4.7, final val loss 1.609 (overfits).
- Adam: 4.2 s, final F1 0.749+-0.003, best 0.785, best val loss 0.651 at epoch 4.7, final val loss 1.169, val F1>=0.70 after 2 epochs (0.13 s).
- Differences among the five trained methods (<= about 0.04 macro-F1) are inside the val CI (about +-0.06): noise. Stage 3 val: SVM 0.796, LR 0.787.
Limitations (already in the notebook): lr chosen on one seed; Mini-Batch GD best lr 0.1 on the grid edge; SGD best epoch at end of budget; same epochs = unequal updates; timings single runs, 1 shared CPU, float32, per-update time of the same optimiser varied up to 2.6x across lrs in the sweep (cause not investigated); the first gradient check without non-zero biases failed for ReLU/Leaky ReLU (rel. error about 0.3) because zero-bias units sat exactly on the kink z=0 (not a backprop bug; sigmoid/tanh were already about 1e-7..1e-10); fixed by random small biases in the check.
Notes for Stage 5: dnn.py already has l1, l2, dropout (inverted, fixed-mask testable), early_stopping and eval_every, but no experiments with them yet. Epoch budgets are cheap (Adam 50 epochs about 4 s; SGD about 45 s, avoid it in random search or cap epochs); PDF grid epochs 50/100/200. Test split still never used for a DNN matrix; load_xy() must be extended in Stage 6 only.

## Not started: Stages 5-7 (exact plan)
- Stage 5 (Tasks 7-8): own random search (CSV log of every trial; space from the PDF: layers 1-4, neurons 16/32/64/128, lr 0.1-0.0001, batch 16-128, epochs 50/100/200, activations, inits, optimizers MBGD/Momentum/RMSProp/Adam, momentum 0.8/0.9/0.99; selection on val), OFAT plots; L1, L2, inverted dropout, early stopping implemented in scratch; learning curves for over/underfitting; before/after regularization comparison.
- Stage 6 (Task 9): final table on the SAME test: Logistic Regression, KNN, Decision Tree, Random Forest, Naive Bayes, SVM, DNN Mini-Batch GD / Momentum / RMSProp / Adam / Best (accuracy, macro F1, weighted F1, precision, recall, ROC-AUC (per-class OvR from scores), confusion matrix, train/inference time). Refit each ML model on train with the params in results/ml/best_*.json (stored as strings like "ComplementNB()" for NB: map by hand), then score test ONCE: clean (seeds only) and perturbed (seeds + variants). Robustness a-e (cross-script, typo/vowel-drop/casing perturbations independent of the spell_map, subgroup results labelled exploratory), error analysis (15+ misclassified samples), all mandatory plots (optimizer comparison, overfitting train vs val loss, activation comparison, ML vs DNN, lr comparison, batch-size comparison, confusion matrices, class distribution, regularization comparison, training time).
- Stage 7: edge-case pytest, design-choice impact analysis, README, report from executed results only (state synthetic data + unverified labels), final ZIP with raw data, processed data, collection code, notebooks (preprocessing, ML, DNN), optimization module, results, report.

## Rerun everything (project root; Python 3.11+, sandbox 3.12, 1 CPU)
    pip install -r requirements.txt
    # Stage 1 data rebuild: see README.md
    python -m pytest tests -q
    cd notebooks
    python ../src/py2nb.py 01_preprocessing_eda_features.py 01_preprocessing_eda_features.ipynb
    jupyter nbconvert --to notebook --execute --inplace 01_preprocessing_eda_features.ipynb      # about 10 s cached, about 2 min from scratch
    cd ../src
    for m in "Logistic Regression" "SVM" "KNN" "Decision Tree" "Random Forest" "Naive Bayes"; do python ml_search.py "$m"; done   # SVM about 3 min, RF about 2.5 min: separate calls if the environment has a time limit
    cd ../notebooks
    python ../src/py2nb.py 02_ml_models.py 02_ml_models.ipynb
    jupyter nbconvert --to notebook --execute --inplace 02_ml_models.ipynb

## Other decisions / caveats
- Notebooks are written as "# %%" percent-format .py files and converted by src/py2nb.py; edit the .py, not the .ipynb.
- ml_search.py CLI recomputes (force=True); run_model(name, df) reuses the cache.
- Scripts not unified (Devanagari never transliterated); Devanagari rows 584 (254 LLM seeds + 330 program transliterations), only 3 mixed_script rows, so script-subgroup results are exploratory. Variants (71.8% of rows) are program-generated: always report clean vs perturbed; robustness perturbations must not use the spell_map.
- Val was used for pipeline/feature choices in Stage 2 and reporting in Stage 3; the DNN stage may select on val only. Do not look at test labels before Stage 6.

## Rerun Stage 4 (project root; see README for the full list)
    python -m pytest tests -q
    cd src && (sweep each optimiser; main each optimiser; bgd_ext) via dnn_experiments.py, then
    cd ../notebooks && python ../src/py2nb.py 03_dnn_scratch.py 03_dnn_scratch.ipynb && jupyter nbconvert --to notebook --execute --inplace 03_dnn_scratch.ipynb   # about 10 s from cache

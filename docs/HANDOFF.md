# Handoff (end of Stage 3; next = Stage 4, wait for "next")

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
- tests: 31 pytest tests pass (tests/test_stage2.py, tests/test_ml_search.py).

## Known limitations (already written in the notebooks; repeat in the report)
- SVM grid cut from 26 to 10 candidates (300 s tool limit); best gamma 0.3 is the smaller of two values tried. Decision Tree optimum sits on its grid edge (min_samples_leaf=10, max_depth=40), not widened. DT/RF use random search (20/10 candidates). Tuned SVM/RF/DT scored slightly below their untuned defaults on val (inside noise; selection was by CV and not changed after seeing val). All ML models share one feature set. In-fold train macro-F1 is about 1.0 for LR/SVM/KNN (large train-CV gap).
- Timings are single runs on 1 shared CPU.

## Not started: Stages 4-7 (exact plan)
- Stage 4 (Tasks 5-6): src/dnn.py (NumPy only): configurable hidden layers/neurons; init random/Xavier/He; sigmoid/tanh/ReLU/LeakyReLU; softmax output + categorical cross-entropy; manual backprop; mini-batch generation + shuffling; predict; per-epoch train/val loss+accuracy; support for L1/L2/inverted dropout/early stopping hooks (Stage 5). src/optimizers.py: Batch GD, SGD, Mini-batch GD, Momentum, RMSProp, Adam (NumPy only). tests: numerical gradient check, banned-import pytest (AST scan of dnn.py and optimizers.py, must fail on tensorflow/keras/torch/jax/autograd/sklearn), shape/softmax/loss sanity, same-seed determinism. notebooks/03_dnn_scratch.ipynb must SHOW the full implementation (e.g. print/inspect the source or define it inline), then compare the six optimizers with the same architecture, same initial weights and same partitions; report lr, batch size, epochs, number of updates, time, convergence, stability, val loss/accuracy/macro-F1. Input: features.build_features(df, "tfidf", "char", "chi2", 2000) (dense float32; or densify per batch). Cache results as CSV; 300 s limit per tool call.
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

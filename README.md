# Hinglish Campus Helpdesk Intent Classification

**Course:** UCS551 Conversational AI: Accelerated Data Science (mini project) **Task:** classify student queries to a campus chatbot into 7 intents, and study how classifiers cope with script change, code-mixing, spelling variation and typos. **Contribution:** a project-specific dataset and robustness evaluation. This is not a new algorithm.

> **Data disclosure.** All seed queries were drafted by an LLM (Claude) and are **synthetic**, not real student data. About 72% of rows are program-generated spelling/script variants of those seeds. Labels are the LLM drafting labels with **no human verification** (human review, kappa and the variant spot-check were skipped by decision). See `docs/ethics_privacy.md`. The Google Form plan was dropped (source SRC03 marked unused).

## Intents (7)
`admission`, `fees`, `hostel`, `exams`, `placement`, `scholarships`, `out_of_scope` (subtypes: greeting, smalltalk, campus_other, offtopic, vague). Tie-break rules are in `docs/annotation_guide.md` (e.g. any money question, including hostel fees, goes to `fees`).

## Dataset (from `results/dataset_stats.json`)
| | |
|---|---|
| Total rows | 4,011 |
| Unique seed groups | 1,133 (independent questions) |
| Generated variant rows | 2,878 (71.75%), all flagged `is_synthetic=True` |
| Rows per seed | 3.54 |
| Seeds per class | admission 165, fees 165, hostel 165, exams 163, out_of_scope 161, scholarships 158, placement 156 |
| Script (rows) | romanized 3,424, devanagari 584 (254 LLM seeds + 330 program transliterations), mixed_script 3 |

Report both numbers (rows and seed groups): the real sample size is the seed count. Splits (`data/processed/splits.csv`) are stratified by label and grouped by `seed_id` (70/15/15, seed 42): train 2,809 / val 601 / test 601 rows (797 / 168 / 168 seeds), 0 leaks. The clean test (seeds only) has 168 queries, about 22-25 per class.

## Status
| Stage | Content | State |
|---|---|---|
| 1 | Data collection, annotation guide, ethics, source log, dataset | Done; `validate_dataset.py`: 0 errors |
| 1 | Human label review, two-annotator kappa, variant spot-check | **Skipped by decision** (labels are unverified drafting labels) |
| 2 | EDA, preprocessing, splits, features, dimensionality reduction (Tasks 2-3) | **Done** (`notebooks/01_...`, executed) |
| 3 | Traditional ML with grouped CV (Task 4) | **Done** (`notebooks/02_...`, executed; test set not used) |
| 4 | NumPy DNN and optimizers (Tasks 5-6) | To do |
| 5 | Hyperparameter tuning, regularization (Tasks 7-8) | To do |
| 6 | Final evaluation, robustness study, error analysis (Task 9) | To do |
| 7 | Tests, report, final ZIP | To do |

Full mapping from assignment requirements to artifacts: `docs/requirements_matrix.md`. Hand-over notes with real results and the plan for Stages 4-7: `docs/HANDOFF.md`.

### Results so far (validation split only; the test split has not been scored)
Tuned with 5-fold StratifiedGroupKFold (grouped by `seed_id`) on train, features = TF-IDF char 2-5-grams (fitted inside every fold). Macro-F1 with 95% group-bootstrap CI; gaps of a few points are noise.

| Model | CV macro-F1 | Val macro-F1 [95% CI] |
|---|---|---|
| SVM (rbf) | 0.818 | 0.796 [0.730, 0.849] |
| Logistic Regression | 0.816 | 0.787 [0.724, 0.846] |
| Random Forest | 0.759 | 0.754 [0.682, 0.800] |
| Naive Bayes (Complement) | 0.761 | 0.746 [0.677, 0.811] |
| KNN | 0.701 | 0.680 [0.618, 0.747] |
| Decision Tree | 0.655 | 0.664 [0.592, 0.720] |

SVM and Logistic Regression cannot be separated; KNN and the Decision Tree are clearly lower. Limitations (reduced SVM grid, tree optimum on a grid edge, shared feature set) are in `notebooks/02_ml_models.ipynb`.

## Repository layout
```
src/            data pipeline scripts + Stage 2-3 modules (preprocess, splits, features, evaluation, stage2_experiments, ml_search)
notebooks/      01_preprocessing_eda_features, 02_ml_models (.py sources + executed .ipynb)
tests/          pytest suite (31 tests)
seeds_src/      LLM-drafted seed text files per class
data/raw/       preserved raw seeds, source_log.csv, sha256 manifest
data/interim/   intermediate files (merged, pruned, variants, dropped rows)
data/annotation/ review sheet, blind kappa sheets (A/B), answer keys, variant spot-check sheet (not filled in)
data/lexicon/   Hinglish spelling/transliteration lexicon
data/processed/ dataset.csv, splits.csv
docs/           annotation guide, ethics and privacy, requirements matrix, HANDOFF.md
results/        stats, leakage, feature comparison, ML results (results/ml), figures/
```

## Setup
```
conda create -n ucs551 python=3.11 -y
conda activate ucs551
pip install -r requirements.txt
```

## Rebuild the Stage 1 data (seed 42, run from the project root)
```
python src/build_seeds.py
cd src
python merge_sources.py --default-date 2026-12-20
python near_dups.py prune
python finalize_seeds.py
python make_annotation_sheets.py review --seeds ../data/interim/seeds_final.csv --force
python translit.py generate --input ../data/annotation/seeds_reviewed.csv --out ../data/interim/auto_variants.csv --n-spellvar 3 --allow-unreviewed --drop-partial
python build_dataset.py
python validate_dataset.py ../data/processed/dataset.csv
```

## Stage 2 and 3 (from the project root)
```
python -m pytest tests -q
cd notebooks
python ../src/py2nb.py 01_preprocessing_eda_features.py 01_preprocessing_eda_features.ipynb
jupyter nbconvert --to notebook --execute --inplace 01_preprocessing_eda_features.ipynb
cd ../src
python ml_search.py "Logistic Regression" "KNN" "Naive Bayes"      # run SVM, Decision Tree and Random Forest as separate commands (SVM about 3 min, RF about 2.5 min on 1 CPU)
cd ../notebooks
python ../src/py2nb.py 02_ml_models.py 02_ml_models.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_ml_models.ipynb
```
Notebooks are written as `# %%` percent-format `.py` files; edit those, not the `.ipynb`. Heavy runs are cached in `results/cache/` and `results/ml/`.

## Rules this project follows
- The DNN is written in NumPy only (no TensorFlow, Keras, PyTorch, JAX, autograd or MLPClassifier).
- Vectorizers, selectors and SVD are fit on training data only. The test set is used once, at the end.
- Same splits for every model; seeds, learning rate, batch size, epochs and timing are reported.
- No result is reported unless code produced it.

## Known limitations
- Synthetic single-author (LLM) data, so results do not show real student behaviour.
- About 1,133 independent seeds, so about 25 test queries per class: small gaps between models are noise.
- Labels are unverified LLM drafting labels; agreement (kappa) was not measured.
- Devanagari is about 22% of seeds and only 3 rows are mixed-script, so cross-script and script-subgroup results are exploratory.

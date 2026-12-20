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

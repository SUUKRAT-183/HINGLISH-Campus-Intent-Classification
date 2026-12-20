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

## Real-data collection (web scraping) - SRC08
`src/scrape_faq.py` scrapes question text from public FAQ pages (robots.txt obeyed, 3 s delay, PII dropped, every URL logged).
1. Put page URLs in `data/raw/scrape_urls.txt`, after checking each site's terms.
2. `python src/scrape_faq.py --terms-note "<where you checked the terms>"`
Outputs: `data/raw/scraped/faq_questions_raw.csv` (raw data + source info), `data/raw/scraped/scrape_log.csv`,
`data/processed/external_eval.csv` (keyword-labelled subset). These rows are an EXTERNAL EVALUATION SET: never mixed into
train/validation/test. Their labels are keyword-rule guesses, not human labels.


# Requirements matrix (updated end of Stage 1)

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
| T1 | Human label review | data/annotation/seeds_reviewed.csv | annotator column empty | PENDING-YOU |
| T1 | Inter-annotator kappa | kappa sheets A/B (pilot 50, main 200), src/kappa.py | no annotations yet | PENDING-YOU (second person) |
| T1 | Variant spot-check | data/annotation/translit_spotcheck.csv (624 sampled rows) | verdict column empty | PENDING-YOU |
| T2 | EDA, cleaning, normalisation, tokenisation, stopwords, plots, leakage check, splits | Stage 2 notebook | | TODO |
| T3 | BoW vs TF-IDF (word + char), Chi2/MI/SVD, with/without, densification note | Stage 2 notebook | | TODO |
| T4 | KNN, DT, RF, NB, LR, SVM with StratifiedGroupKFold search | Stage 3 notebook | | TODO |
| T5 | NumPy DNN + correctness checks | dnn.py, DNN notebook | | TODO |
| T6 | Six optimizers + controlled comparison | optimizers.py | | TODO |
| T7 | Own random search, CSV log, OFAT plots | tuner | | TODO |
| T8 | L1, L2, inverted dropout, early stopping | dnn.py | | TODO |
| T9 | Final table, ROC-AUC, error analysis (15+), required plots | Stage 6 | | TODO |
| R | Robustness a-e | Stage 6 | | TODO |
| E | Edge-case pytest, banned-import pytest | tests/ | | TODO |
| S | README, report, design-choice analysis, final ZIP | Stage 7 | | TODO |

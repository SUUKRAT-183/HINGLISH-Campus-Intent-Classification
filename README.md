# Hinglish Campus Helpdesk Intent Classification

**Course:** UCS551 Conversational AI: Accelerated Data Science (mini project)
**Task:** classify student queries to a campus chatbot into 7 intents, and study how classifiers cope with
script change, code-mixing, spelling variation and typos.
**Contribution:** a project-specific dataset and robustness evaluation. This is not a new algorithm.

> **Data disclosure.** All seed queries were drafted by an LLM (Claude) and are **synthetic**, not real student data.
> About 72% of rows are program-generated spelling/script variants of those seeds. Labels are the drafting
> intent and are still **provisional** until human review and a second annotator are done (see Status).
> See `docs/ethics_privacy.md`. The Google Form plan was dropped (source SRC03 marked unused).

## Intents (7)
`admission`, `fees`, `hostel`, `exams`, `placement`, `scholarships`, `out_of_scope`
(subtypes: greeting, smalltalk, campus_other, offtopic, vague). Tie-break rules are in `docs/annotation_guide.md`
(e.g. any money question, including hostel fees, goes to `fees`).

## Dataset (from `results/dataset_stats.json`)
| | |
|---|---|
| Total rows | 4,011 |
| Unique seed groups | 1,133 (independent questions) |
| Generated variant rows | 2,878 (71.75%), all flagged `is_synthetic=True` |
| Rows per seed | 3.54 |
| Seeds per class | admission 165, fees 165, hostel 165, exams 163, out_of_scope 161, scholarships 158, placement 156 |
| Script (seeds) | romanized 876, devanagari 254, mixed_script 3 |
| Script (rows) | romanized 3,424, devanagari 584, mixed_script 3 |

Report both numbers (rows and seed groups): the real sample size is the seed count. Train/validation/test splits
are grouped by `seed_id` so variants of one seed never cross splits (Stage 2).
The 2,878 variant rows have only been spot-checked on a sample, not fully verified.

## Status
| Stage | Content | State |
|---|---|---|
| 1 | Data collection, annotation guide, ethics, source log, dataset | Built; `validate_dataset.py`: 0 errors |
| 1 | Human label review, two-annotator kappa, variant spot-check | **Pending** (needs human annotators) |
| 2 | EDA, preprocessing, splits, features, dimensionality reduction (Tasks 2-3) | To do |
| 3 | Traditional ML with grouped CV (Task 4) | To do |
| 4 | NumPy DNN and optimizers (Tasks 5-6) | To do |
| 5 | Hyperparameter tuning, regularization (Tasks 7-8) | To do |
| 6 | Final evaluation, robustness study, error analysis (Task 9) | To do |
| 7 | Tests, report, final ZIP | To do |

Full mapping from assignment requirements to artifacts: `docs/requirements_matrix.md`.

## Repository layout
```
src/            data pipeline scripts (build, merge, dedupe, translit, annotation sheets, kappa, validation)
seeds_src/      LLM-drafted seed text files per class
data/raw/       preserved raw seeds, source_log.csv, sha256 manifest
data/interim/   intermediate files (merged, pruned, variants, dropped rows)
data/annotation/ review sheet, blind kappa sheets (A/B), answer keys, variant spot-check sheet
data/lexicon/   Hinglish spelling/transliteration lexicon
data/processed/ dataset.csv (final Stage 1 dataset)
docs/           annotation guide, ethics and privacy, requirements matrix
results/        dataset_stats.json
```

## Setup
```
conda create -n ucs551 python=3.11 -y
conda activate ucs551
pip install -r requirements.txt
```
Later stages add scikit-learn, matplotlib, jupyter and pytest.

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

## Rules this project follows
- The DNN is written in NumPy only (no TensorFlow, Keras, PyTorch, JAX, autograd or MLPClassifier).
- Vectorizers, selectors and SVD are fit on training data only. The test set is used once.
- Same splits for every model; seeds, learning rate, batch size, epochs and timing are reported.
- No result is reported unless code produced it.

## Known limitations
- Synthetic single-author (LLM) data, so results do not show real student behaviour.
- About 1,133 independent seeds, so about 25 test queries per class: small gaps between models are noise.
- Labels are provisional until reviewed; agreement (kappa) not yet measured.
- Devanagari is about 22% of seeds, so the cross-script experiment will be exploratory.

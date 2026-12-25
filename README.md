# Hinglish Campus Helpdesk Intent Classification

UCS551 mini project. Seven-class intent detection for Devanagari, Romanized and code-mixed queries.
The data is synthetic; see `docs/ethics_privacy.md`. The report is `docs/UCS551_Project_Report.docx`.

## Setup
    pip install -r requirements.txt
    python -m pytest tests -q

## Contents
| Deliverable | Location |
|---|---|
| Raw dataset and source information | `data/raw/` |
| Processed dataset and splits | `data/processed/` |
| Data collection code | `src/build_seeds.py`, `src/translit.py`, `src/merge_sources.py`, `src/scrape_faq.py` |
| Preprocessing, EDA and features | `notebooks/01_preprocessing_eda_features.ipynb` |
| Machine learning and tuning | `notebooks/02_ml_models.ipynb` |
| Neural network from scratch | `notebooks/03_dnn_scratch.ipynb`, `src/dnn.py` |
| Optimization algorithms | `src/optimizers.py` |
| Hyperparameter tuning and regularization | `notebooks/04_tuning_regularization.ipynb` |
| Final evaluation and error analysis | `notebooks/05_final_eval_robustness.ipynb` |
| Results and figures | `results/` |

Run the notebooks in order from the `notebooks/` folder. The annotation rules are in `docs/annotation_guide.md`.

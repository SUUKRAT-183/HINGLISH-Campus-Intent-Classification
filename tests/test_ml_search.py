import sys, pathlib, json, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pytest
from sklearn.model_selection import StratifiedGroupKFold
from splits import load_dataset
import ml_search as M

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def df():
    return load_dataset()


def test_cv_never_splits_a_seed_group(df):
    tr = df[df.split == "train"]
    cv = StratifiedGroupKFold(n_splits=M.N_FOLDS_CV, shuffle=True, random_state=M.SEED)
    for a, b in cv.split(tr, tr.label, tr.seed_id):
        assert not set(tr.seed_id.iloc[a]) & set(tr.seed_id.iloc[b])


def test_pipeline_vectorizer_fit_on_given_rows_only(df):
    from sklearn.naive_bayes import MultinomialNB
    tr = df[df.split == "train"]
    sub = tr.iloc[:200]
    p = M.pipe(MultinomialNB()).fit(sub.text_norm, sub.label)
    full_vocab = M.pipe(MultinomialNB()).fit(tr.text_norm, tr.label)["vec"].vocabulary_
    assert len(p["vec"].vocabulary_) < len(full_vocab)


def test_module_never_selects_the_test_split():
    src = (ROOT / "src" / "ml_search.py").read_text()
    assert not re.search(r"""==\s*["']test["']""", src)


def test_all_cached_results_present_and_consistent():
    for n in M.SPACES:
        r = json.load(open(M.OUT / f"best_{M._slug(n)}.json"))
        assert r["cv_folds"] == 5 and r["seed"] == 42 and 0 < r["val_macro_f1"] < 1
        assert r["val_macro_f1_ci_lo"] <= r["val_macro_f1"] <= r["val_macro_f1_ci_hi"]

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pytest
from scipy import sparse
from sklearn.feature_selection import mutual_info_classif
from preprocess import normalize, validate_query, prepare_query, InvalidQuery, tokenize, remove_stopwords
from features import binary_mi, TopK, make_vectorizer


@pytest.mark.parametrize("bad", ["", "   ", "😀😀", "123", "???", None, 5, "x" * 400, "நான்", "\u200b\u200b"])
def test_invalid_inputs_rejected(bad):
    with pytest.raises(InvalidQuery):
        validate_query(bad)


@pytest.mark.parametrize("raw,exp", [("Rs. 5000 fees", "rupee num fees"), ("₹ 50,000 kitna", "rupee num kitna"), ("b.tech admission", "btech admission"),
                                     ("heyyyy!!!", "heyy"), ("फीस १५००० है", "फीस num है"), ("क्याााा", "क्याा"), ("e.g. this", "e g this"),
                                     ("Placement kab hoga??? 🎓", "placement kab hoga"), ("10th marks", "10th marks")])
def test_normalize(raw, exp):
    assert normalize(validate_query(raw)) == exp


def test_normalize_idempotent_and_scripts_not_unified():
    for t in ["Fees kitni hai?", "फीस कितनी है?", "hostel mein WiFi hai kya"]:
        n = normalize(t)
        assert normalize(n) == n
    assert any("\u0900" <= c <= "\u097f" for c in normalize("फीस कितनी है?"))   # Devanagari stays Devanagari


def test_prepare_query_rejects_after_normalisation():
    with pytest.raises(InvalidQuery):
        prepare_query("😀 123")


def test_stopwords_and_tokenize():
    assert tokenize("fees kya hai") == ["fees", "kya", "hai"]
    assert remove_stopwords("fees kya hai") == "fees"


def test_binary_mi_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 300)
    X = sparse.csr_matrix((rng.random((300, 60)) < 0.15) * (1 + (y[:, None] == (np.arange(60) % 4))))
    mine = binary_mi(X, y)
    ref = mutual_info_classif((X > 0).astype(int), y, discrete_features=True)
    assert np.allclose(mine, ref, atol=1e-9)


def test_topk_picks_informative_column():
    y = np.array([0, 1] * 50)
    X = sparse.csr_matrix(np.c_[y, np.random.default_rng(1).integers(0, 2, 100), np.ones(100)])
    for m in ("chi2", "mi"):
        assert TopK(m, 1).fit(X, y).idx_.tolist() == [0]


def test_vectorizer_fit_on_train_only():
    v = make_vectorizer("tfidf", "word", min_df=1).fit(["fees kitni hai", "hostel fee"])
    assert "placement" not in v.vocabulary_
    assert v.transform(["placement"]).nnz == 0     # unseen word -> all-zero row, no crash


def test_evaluation_helpers():
    from evaluation import metrics, group_bootstrap_ci, paired_bootstrap_diff
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0]); g = np.arange(10) // 2
    assert metrics(y, y)["macro_f1"] == 1.0
    assert group_bootstrap_ci(y, y, g, n_boot=20) == (1.0, 1.0)
    p = y.copy(); p[[0, 3, 7]] = 2
    assert group_bootstrap_ci(y, p, g, n_boot=100) == group_bootstrap_ci(y, p, g, n_boot=100)      # deterministic
    d, lo, hi = paired_bootstrap_diff(y, y, p, g, n_boot=100)
    assert d > 0 and lo <= d <= hi


def test_build_features_fits_on_train_only():
    import pandas as pd
    from features import build_features
    df = pd.DataFrame({"text_norm": ["fees kitni", "hostel fee", "fees bhai", "exam date", "placement only val", "zzz test only"],
                       "label": list("abababab")[:6], "split": ["train"] * 4 + ["val", "test"]})
    F = build_features(df, "bow", "word", min_df=1)
    assert "placement" not in F["vectorizer"].vocabulary_ and "zzz" not in F["vectorizer"].vocabulary_
    assert F["train"].shape[0] == 4 and F["val"].shape[0] == 1 and F["test"].shape[0] == 1

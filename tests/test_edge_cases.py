"""Comprehensive edge-case pytest suite (Stage 7) covering all edge cases listed in the project spec."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import dnn  # noqa: E402
import features as F  # noqa: E402
import optimizers as O  # noqa: E402
from evaluation import group_bootstrap_ci, metrics  # noqa: E402
from preprocess import InvalidQuery, normalize, prepare_query, tokenize, validate_query  # noqa: E402
from schema import FLAGS, LABELS, OOS_SUBTYPES  # noqa: E402
from splits import leakage_report, load_dataset  # noqa: E402
from textutils import dedupe_key, script_profile  # noqa: E402


# 1. Empty, whitespace-only, missing, malformed, and emoji-only text
@pytest.mark.parametrize("bad", [
    "", "   ", "\t\n  ", None, 42, 3.14, ["fees"], {"q": "fees"},
    "😀🎉🙏", "🔥🔥🔥", "123456", "???!!!", "\u200b\u200c\ufeff", "a" * 301,
])
def test_edge_empty_malformed_and_emoji_only_rejected(bad):
    with pytest.raises(InvalidQuery):
        prepare_query(bad)


def test_edge_emoji_mixed_with_text_is_kept_and_cleaned():
    out = prepare_query("Hostel fees kitni hai? 😅🎓")
    assert out == "hostel fees kitni hai"


# 2. Unexpected script or language
@pytest.mark.parametrize("foreign", ["வணக்கம்", "مرحبا كيف حالك", "你好世界", "Привет мир", "こんにちは", "안녕하세요"])
def test_edge_unexpected_script_rejected(foreign):
    with pytest.raises(InvalidQuery):
        validate_query(foreign)


# 3. Exact and near-duplicates
def test_edge_exact_and_near_duplicates_dataset_and_key():
    assert dedupe_key("Fees kitni hai??") == dedupe_key("  fees   kitni HAI! ")
    ds = pd.read_csv(ROOT / "data" / "processed" / "dataset.csv", dtype=str, keep_default_na=False)
    seeds = ds[ds["parent_row_id"] == ""]
    keys = seeds["text"].map(dedupe_key)
    assert keys.nunique() == len(seeds), "exact duplicate seed text found"
    near_pairs = ROOT / "data" / "interim" / "near_dup_dropped.csv"
    assert near_pairs.exists()


# 4. Very short or vague queries
@pytest.mark.parametrize("q", ["hi", "help", "fees?", "kab", "info"])
def test_edge_short_and_vague_queries_handled(q):
    norm = prepare_query(q)
    assert len(tokenize(norm)) < 4 and len(norm) > 0
    vec = F.make_vectorizer("tfidf", "char", min_df=1).fit(["fees kitni hai", "namaste help"])
    X = vec.transform([norm])
    assert X.shape == (1, len(vec.vocabulary_)) and np.all(np.isfinite(X.data))


# 5. Misspellings and synthetic perturbations
def test_edge_misspellings_and_code_mixed_queries():
    vec = F.make_vectorizer("tfidf", "char", min_df=1).fit(["hostel fees kitni hai", "परीक्षा कब होगी"])
    for q in ["hstll feez ktn h", "b.tech admission 2026 मेरिट लिस्ट", "schlrshp k liye apply kaise karein?"]:
        norm = prepare_query(q)
        X = vec.transform([norm])
        assert X.nnz > 0 and np.all(np.isfinite(X.data))
    # Devanagari stays Devanagari (scripts not unified)
    dev = prepare_query("फीस कितनी है?")
    assert any("\u0900" <= ch <= "\u097f" for ch in dev)
    assert script_profile(dev)[0] == "devanagari"


# 6. Unseen words (all-OOV query)
def test_edge_unseen_words_no_crash():
    vec_w = F.make_vectorizer("tfidf", "word", min_df=1).fit(["fees kitni hai", "hostel allotment"])
    Xw = vec_w.transform(["zzqxjv wyrmpl"])
    assert Xw.nnz == 0 and Xw.shape == (1, len(vec_w.vocabulary_))
    net = dnn.DNN(Xw.shape[1], 3, (8,), seed=42)
    p = net.predict_proba(Xw.toarray().astype(np.float32))
    assert p.shape == (1, 3) and np.allclose(p.sum(axis=1), 1.0)


# 7. Ambiguous, multi-intent, and out-of-scope queries in dataset
def test_edge_ambiguous_multi_intent_and_oos_present():
    ds = pd.read_csv(ROOT / "data" / "processed" / "dataset.csv", dtype=str, keep_default_na=False)
    seeds = ds[ds["parent_row_id"] == ""]
    assert set(seeds["label"]) == set(LABELS)
    flagged = set(seeds["flag"]) - {""}
    assert flagged <= set(FLAGS)
    assert (seeds["flag"] == "multi_intent").sum() >= 1
    assert (seeds["flag"] == "ambiguous").sum() >= 1
    oos = seeds[seeds["label"] == "out_of_scope"]
    assert len(oos) > 0 and (set(oos["oos_subtype"]) - {""}) <= set(OOS_SUBTYPES)


# 8. Class imbalance and rare labels (including class with very few examples)
def test_edge_class_imbalance_and_very_rare_class():
    # Imbalanced toy predictions: majority accuracy high, macro-F1 low
    y_true = np.array([0] * 90 + [1] * 8 + [2] * 2)
    y_pred = np.zeros_like(y_true)
    m = metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.9)
    assert m["macro_f1"] < 0.4
    assert np.isfinite(dnn.macro_f1(y_true, y_pred, 3))
    # Resampling with a rare class (2 samples) must not crash or return NaN
    groups = np.arange(len(y_true))
    lo, hi = group_bootstrap_ci(y_true, y_pred, groups, n_boot=50, seed=42)
    assert np.isfinite(lo) and np.isfinite(hi) and 0.0 <= lo <= hi <= 1.0


# 9. Fixed-seed reproducibility and stable group assignment across splits
def test_edge_fixed_seed_reproducibility_and_stable_splits():
    df1 = load_dataset()
    df2 = load_dataset()
    assert (df1["split"].values == df2["split"].values).all()
    assert (df1["row_id"].values == df2["row_id"].values).all()
    rep, _ = leakage_report(df1)
    assert rep["seed_ids_in_more_than_one_split"] == 0
    assert rep["normalised_texts_in_more_than_one_split"] == 0
    assert rep["variants_with_parent_in_other_split"] == 0
    # DNN reproducibility
    rng = np.random.default_rng(7)
    X = rng.standard_normal((40, 10)).astype(np.float32)
    y = rng.integers(0, 4, 40)
    n1 = dnn.DNN(10, 4, (16,), "relu", "he", seed=42)
    n2 = dnn.DNN(10, 4, (16,), "relu", "he", seed=42)
    assert n1.param_hash() == n2.param_hash()
    dnn.fit(n1, X, y, X, y, O.make_optimizer("Adam", 0.01, batch_size=16), epochs=5, seed=42)
    dnn.fit(n2, X, y, X, y, O.make_optimizer("Adam", 0.01, batch_size=16), epochs=5, seed=42)
    assert n1.param_hash() == n2.param_hash()


# 10. Numerical instability and invalid probabilities
def test_edge_numerical_stability_extreme_logits():
    z = np.array([[1000.0, 1001.0, 999.0], [-1000.0, 0.0, 1000.0], [1e4, 1e4 - 1.0, -1e4]])
    p = dnn.softmax(z)
    assert np.all(np.isfinite(p)) and np.all((p >= 0.0) & (p <= 1.0)) and np.allclose(p.sum(axis=1), 1.0)
    ce = dnn.cross_entropy(z, np.array([1, 2, 0]))
    assert np.isfinite(ce) and ce >= 0.0
    sig = dnn.Activation("sigmoid").forward(np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0]))
    assert np.all(np.isfinite(sig)) and np.all((sig >= 0.0) & (sig <= 1.0))


def test_edge_invalid_dnn_params_rejected():
    with pytest.raises(ValueError):
        dnn.DNN(4, 2, (3,), activation="swish")
    with pytest.raises(ValueError):
        dnn.DNN(4, 2, (3,), init="orthogonal")
    with pytest.raises(ValueError):
        dnn.DNN(4, 2, (3,), dropout=1.0)
    with pytest.raises(ValueError):
        dnn.DNN(4, 2, (3,), dropout=-0.2)


# 11. Non-finite loss / gradient handling
def test_edge_non_finite_loss_sets_diverged_flag():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((20, 6)).astype(np.float32) * 100.0
    y = rng.integers(0, 3, 20)
    net = dnn.DNN(6, 3, (16,), "relu", "he", seed=42, dtype=np.float32)
    # Huge learning rate forces overflow/NaN inside fit()
    H = dnn.fit(net, X, y, X, y, O.make_optimizer("Mini-Batch GD", lr=1e12, batch_size=10), epochs=10, seed=42)
    assert H["meta"]["diverged"] is True
    assert H["meta"]["epochs_run"] < 10 or np.isnan(H["train_loss"][-1])


# 12. Inference on one item vs batch, partial final batch, and batch > dataset size
def test_edge_single_item_and_batch_shapes_and_batch_sizes():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((17, 8)).astype(np.float32)  # prime size -> partial final batch
    y = rng.integers(0, 4, 17)
    net = dnn.DNN(8, 4, (12,), "tanh", "xavier", seed=42)
    # Single item vs batch consistency
    p1 = net.predict_proba(X[:1])
    p_all = net.predict_proba(X)
    assert p1.shape == (1, 4) and p_all.shape == (17, 4)
    assert net.predict(X[:1]).shape == (1,) and net.predict(X).shape == (17,)
    assert np.allclose(p1[0], p_all[0], atol=1e-6)
    assert np.all((p_all >= 0.0) & (p_all <= 1.0)) and np.allclose(p_all.sum(axis=1), 1.0)
    # Partial final batch (17 with batch_size=5 -> 4 updates/epoch)
    opt_p = O.make_optimizer("Mini-Batch GD", 0.05, batch_size=5)
    Hp = dnn.fit(net, X, y, X, y, opt_p, epochs=2, seed=42)
    assert Hp["meta"]["n_updates"] == 2 * 4
    # Batch size larger than dataset (17 with batch_size=128 -> 1 update/epoch)
    opt_big = O.make_optimizer("Mini-Batch GD", 0.05, batch_size=128)
    Hb = dnn.fit(net, X, y, X, y, opt_big, epochs=2, seed=42)
    assert Hb["meta"]["n_updates"] == 2 and Hb["meta"]["batch_size"] == 17


# 13. Synthetic perturbation determinism & validity (independent of spell_map)
def test_edge_synthetic_perturbations_deterministic_and_clean_casing():
    import stage6_eval as S6
    q = "What is the HOSTEL fees for B.Tech 2026?"
    t1 = S6.perturb_typos(q, rate=0.5, rng=np.random.default_rng(123))
    t2 = S6.perturb_typos(q, rate=0.5, rng=np.random.default_rng(123))
    assert t1 == t2 and len(t1) > 0
    v1 = S6.perturb_drop_vowels(q, rate=1.0, rng=np.random.default_rng(123))
    assert v1 != q and len(v1) > 0
    rc = S6.perturb_random_casing(q, rng=np.random.default_rng(123))
    assert normalize(rc) == normalize(q)

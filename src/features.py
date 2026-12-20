"""Feature builders and reducers. Everything here is FIT ON TRAIN ROWS ONLY by the caller.

Representations : bow | tfidf  x  word (1-2 grams) | char (char_wb 2-5)
Reducers        : chi2 top-K, mutual information top-K (binary presence), TruncatedSVD (+ L2 normalise)
"""
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from preprocess import tokenize

LEVELS = {"word": dict(analyzer="word", tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2)),
          "char": dict(analyzer="char_wb", ngram_range=(2, 5))}


def make_vectorizer(kind, level, min_df=2):
    """kind: bow | tfidf ; level: word (1-2 grams) | char (char_wb 2-5). min_df=2 is applied on TRAIN only."""
    cls = CountVectorizer if kind == "bow" else TfidfVectorizer
    return cls(lowercase=False, min_df=min_df, dtype=np.float32, **LEVELS[level])


def binary_mi(X, y, n_classes=None):
    """Mutual information (nats) between 'term present' (X>0) and the class label, all features at once.

    Exact plug-in estimate from the 2 x C contingency table of every feature (vectorised, no kNN noise).
    Checked against sklearn.feature_selection.mutual_info_classif(discrete_features=True) in tests/.
    """
    y = np.asarray(y)
    classes = np.unique(y) if n_classes is None else np.arange(n_classes)
    Y = sparse.csr_matrix((np.ones(len(y)), (np.arange(len(y)), np.searchsorted(classes, y))), shape=(len(y), len(classes)))
    Xb = (sparse.csr_matrix(X) > 0).astype(np.float64)
    n = len(y)
    n_fc1 = np.asarray((Xb.T @ Y).todense())                 # features x classes, feature present
    n_c = np.asarray(Y.sum(0)).ravel()                       # class counts
    n_f1 = n_fc1.sum(1, keepdims=True)
    n_fc0, n_f0 = n_c[None, :] - n_fc1, n - n_f1
    mi = np.zeros(X.shape[1])
    for cnt, nf in ((n_fc1, n_f1), (n_fc0, n_f0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (cnt / n) * np.log(cnt * n / (nf * n_c[None, :]))
        mi += np.nansum(np.where(cnt > 0, t, 0.0), axis=1)
    return mi


class TopK:
    """Keep the K highest-scoring columns. score_fn(X_train, y_train) -> one score per column."""

    def __init__(self, method, k):
        self.method, self.k = method, k

    def fit(self, X, y):
        s = chi2(X, y)[0] if self.method == "chi2" else binary_mi(X, y)
        s = np.nan_to_num(s)
        self.idx_ = np.sort(np.argsort(-s, kind="stable")[: self.k])
        self.scores_ = s
        return self

    def transform(self, X):
        return X[:, self.idx_]

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


def make_reducer(method, k, seed=42):
    """method: none | chi2 | mi | svd. Returns an object with fit/transform, or None for 'none'."""
    if method == "none":
        return None
    if method in ("chi2", "mi"):
        return TopK(method, k)
    if method == "svd":   # LSA: TruncatedSVD then row-L2-normalise
        return make_pipeline(TruncatedSVD(n_components=k, random_state=seed), Normalizer(copy=False))
    raise ValueError(method)


def build_features(df, kind, level, reducer="none", k=0, text_col="text_norm", min_df=2):
    """Fit vectorizer (+ reducer) on the TRAIN rows only, transform every split.

    Returns dict(train, val, test, vectorizer, reducer). The test matrix is only transformed (never fitted on)."""
    tr = df["split"] == "train"
    vec = make_vectorizer(kind, level, min_df=min_df)
    X = {"train": vec.fit_transform(df.loc[tr, text_col])}
    for s in ("val", "test"):
        X[s] = vec.transform(df.loc[df["split"] == s, text_col])
    red = make_reducer(reducer, k)
    if red is not None:
        X["train"] = red.fit_transform(X["train"], df.loc[tr, "label"]) if reducer != "svd" else red.fit_transform(X["train"])
        for s in ("val", "test"):
            X[s] = red.transform(X[s])
    return dict(**X, vectorizer=vec, reducer=red)

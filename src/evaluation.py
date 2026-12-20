"""Metrics and resampling helpers. Kept apart from the models on purpose."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def metrics(y_true, y_pred):
    return dict(
        accuracy=accuracy_score(y_true, y_pred),
        precision_macro=precision_score(y_true, y_pred, average="macro", zero_division=0),
        recall_macro=recall_score(y_true, y_pred, average="macro", zero_division=0),
        macro_f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
        weighted_f1=f1_score(y_true, y_pred, average="weighted", zero_division=0),
    )


def group_bootstrap_ci(y_true, y_pred, groups, n_boot=300, seed=42, alpha=0.05):
    """95% CI of macro-F1 from resampling seed GROUPS (rows of one seed are not independent)."""
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    uniq = np.unique(groups)
    idx_of = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_of[g] for g in pick])
        vals.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap_diff(y_true, p_new, p_ref, groups, n_boot=300, seed=42, alpha=0.05):
    """Macro-F1(new) - Macro-F1(ref) with a 95% CI from resampling seed groups (same resamples for both models).
    If the CI contains 0 the difference is treated as noise."""
    y_true, p_new, p_ref, groups = map(np.asarray, (y_true, p_new, p_ref, groups))
    uniq = np.unique(groups)
    idx_of = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_of[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        d.append(f1_score(y_true[idx], p_new[idx], average="macro", zero_division=0)
                 - f1_score(y_true[idx], p_ref[idx], average="macro", zero_division=0))
    obs = f1_score(y_true, p_new, average="macro", zero_division=0) - f1_score(y_true, p_ref, average="macro", zero_division=0)
    return float(obs), float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))

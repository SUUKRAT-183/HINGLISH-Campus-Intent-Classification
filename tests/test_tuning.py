"""Stage 5 / Task 7 tests: custom random-search tuner (space, reproducibility, validation-only selection, no sklearn search classes)
and consistency of the SAVED results in results/tuning/ with the tuner's own sampler and selection rule."""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import dnn_tuning as T  # noqa: E402

TUNING = ROOT / "results" / "tuning"
SEARCH_SRC = (SRC / "dnn_tuning.py").read_text(encoding="utf-8")

# The PDF's suggested search space (Task 7), written out independently of the code under test.
PDF_SPACE = dict(layers=[1, 2, 3, 4], neurons=[16, 32, 64, 128], lr=[0.1, 0.01, 0.001, 0.0001], batch_size=[16, 32, 64, 128],
                 epochs=[50, 100, 200], activation=["sigmoid", "tanh", "relu", "leaky_relu"], init=["random", "xavier", "he"],
                 optimizer=["Mini-Batch GD", "Momentum", "RMSProp", "Adam"], momentum=[0.8, 0.9, 0.99])
SEARCH_CLASSES = {"RandomizedSearchCV", "GridSearchCV", "HalvingRandomSearchCV", "HalvingGridSearchCV", "ParameterSampler",
                  "ParameterGrid", "cross_val_score", "cross_validate", "StratifiedGroupKFold", "KFold", "StratifiedKFold", "GroupKFold"}


def forbidden_search_usage(source):
    """Names/imports that would mean a ready-made sklearn search or CV splitter is used."""
    bad = []
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            bad += [m for m in mods if m.split(".")[0] in ("sklearn", "optuna", "hyperopt", "skopt", "ray", "keras_tuner", "scipy")]
            if isinstance(n, ast.ImportFrom):
                bad += [a.name for a in n.names if a.name in SEARCH_CLASSES]
        if isinstance(n, ast.Name) and n.id in SEARCH_CLASSES:
            bad.append(n.id)
        if isinstance(n, ast.Attribute) and n.attr in SEARCH_CLASSES:
            bad.append(n.attr)
    return bad


# ---------------------------------------------------------------- no ready-made search
@pytest.mark.parametrize("src", ["from sklearn.model_selection import RandomizedSearchCV", "import sklearn", "x = GridSearchCV(m, g)",
                                 "from sklearn.model_selection import ParameterSampler", "import optuna", "from skopt import BayesSearchCV",
                                 "model_selection.RandomizedSearchCV(m, g)"])
def test_search_scanner_flags_ready_made_searches(src):
    assert forbidden_search_usage(src)


def test_tuner_uses_no_sklearn_search_classes():
    assert forbidden_search_usage(SEARCH_SRC) == []
    assert forbidden_search_usage((SRC / "tuning_report.py").read_text(encoding="utf-8")) == []


# ---------------------------------------------------------------- search space and sampler
def test_space_equals_pdf_suggested_space():
    assert T.SPACE == PDF_SPACE


def test_grid_size_and_search_is_a_tiny_fraction():
    assert T.n_possible() == 4 * 4 * 4 * 4 * 3 * 4 * 3 * (3 + 3) == 55296
    assert 40 / T.n_possible() < 0.001                       # not an exhaustive search


def test_sampler_is_deterministic_distinct_and_in_space():
    a, b = T.sample_configs(40), T.sample_configs(40)
    assert a == b
    assert len({tuple(c[k] for k in T.KEYS) for c in a}) == 40
    for c in a:
        for k in T.KEYS:
            if k == "momentum":
                assert (c[k] is None) if c["optimizer"] != "Momentum" else (c[k] in PDF_SPACE["momentum"])
            else:
                assert c[k] in PDF_SPACE[k]


def test_sampler_is_independent_of_chunking_and_depends_on_seed():
    assert T.sample_configs(10) == T.sample_configs(40)[:10]          # a resumed/chunked run draws the same configs
    assert T.sample_configs(10, seed=1) != T.sample_configs(10, seed=2)


def test_momentum_only_recorded_for_momentum_optimizer():
    assert T.effective(dict(optimizer="Adam", momentum=0.9))["momentum"] is None
    assert T.effective(dict(optimizer="Momentum", momentum=0.9))["momentum"] == 0.9


def test_ofat_changes_exactly_one_factor_from_the_centre():
    centre = T.effective(dict(layers=1, neurons=128, lr=0.1, batch_size=32, epochs=100, activation="relu", init="random",
                              optimizer="Mini-Batch GD", momentum=None))
    out = T.ofat_configs(centre)
    assert len(out) == 25            # 1 centre + 24 changed values (momentum 0.9 = the Momentum-optimiser run, so not repeated)
    for k, v, c, is_centre in out:
        diff = [x for x in T.KEYS if c[x] != centre[x]]
        if is_centre:
            assert diff == []
        elif k in ("momentum",):
            assert set(diff) <= {"optimizer", "momentum"}
        elif k == "optimizer" and v == "Momentum":
            assert set(diff) == {"optimizer", "momentum"} and c["momentum"] == 0.9
        else:
            assert diff == [k]


def test_rank_excludes_diverged_and_orders_by_f1_then_loss():
    df = pd.DataFrame(dict(final_val_macro_f1=[0.8, 0.8, 0.9, np.nan, 0.95], final_val_loss=[0.7, 0.6, 1.0, 1.0, 0.1],
                           diverged=[False, False, False, False, True]))
    r = T.rank(df)
    assert list(r.index) == [2, 1, 0]


# ---------------------------------------------------------------- validation-only selection
def test_tuner_never_loads_the_test_split():
    d = T.load_xy()
    assert set(d) == {"Xtr", "ytr", "Xva", "yva", "val_is_variant"}          # no test arrays exist in the tuner's data
    sp = pd.read_csv(ROOT / "data" / "processed" / "splits.csv")
    n_tr, n_va = int((sp.split == "train").sum()), int((sp.split == "val").sum())
    assert (len(d["ytr"]), len(d["yva"])) == (n_tr, n_va)
    assert not any(isinstance(n, ast.Constant) and n.value in ("test", "Xte", "yte") for n in ast.walk(ast.parse(SEARCH_SRC)))
    assert "test" not in {k for k in d}


def test_saved_best_config_declares_no_test_use_and_rule():
    b = json.load(open(TUNING / "best_config.json"))
    assert b["uses_test_split"] is False and "val macro-F1" in b["rule"]


# ---------------------------------------------------------------- saved results are consistent with the tuner
@pytest.fixture(scope="module")
def saved():
    return dict(trials=pd.read_csv(TUNING / "search_trials.csv"), confirm=pd.read_csv(TUNING / "confirm_runs.csv"),
                summary=pd.read_csv(TUNING / "confirm_summary.csv"), ofat=pd.read_csv(TUNING / "ofat_runs.csv"),
                best=json.load(open(TUNING / "best_config.json")), cfg=json.load(open(TUNING / "search_config.json")))


def test_saved_search_log_is_complete_and_matches_sampler(saved):
    t = saved["trials"]
    assert len(t) == 40 and t.run_id.is_unique and set(t.train_seed) == {42} and set(t.search_seed) == {T.SEARCH_SEED}
    expected = T.sample_configs(40)
    for i, c in enumerate(expected):                                     # the logged configs ARE the sampler's configs
        r = t[t.trial == i].iloc[0]
        for k in T.KEYS:
            if c[k] is None:
                assert pd.isna(r[k])
            else:
                assert r[k] == c[k], (i, k)
    for col in ("train_time_s", "wall_s", "n_updates", "final_val_macro_f1", "final_val_loss", "final_train_loss", "init_hash", "n_params"):
        assert t[col].notna().all(), col


def test_saved_confirmation_and_best_follow_the_selection_rule(saved):
    t, c, s, b = saved["trials"], saved["confirm"], saved["summary"], saved["best"]
    top5 = T.rank(t).head(5).trial.tolist()
    assert sorted(s.trial) == sorted(top5)
    assert set(c.train_seed) == {42, 43, 44} and len(c) == 15
    means = c.groupby("trial").final_val_macro_f1.mean()
    assert b["selected_from_trial"] == means.idxmax()
    assert abs(b["val_macro_f1_mean_3seeds"] - means.max()) < 1e-9
    # seed-42 confirmation runs reproduce the search trials exactly (same seed => same run)
    for _, r in c[c.train_seed == 42].iterrows():
        assert abs(r.final_val_macro_f1 - t[t.trial == r.trial].final_val_macro_f1.iloc[0]) < 1e-6


def test_saved_ofat_is_complete(saved):
    o = saved["ofat"]
    assert len(o) == 75 and o.run_id.is_unique and set(o.train_seed) == {42, 43, 44}
    assert o.groupby(o.run_id.str.rsplit("_s", n=1).str[0]).size().eq(3).all()
    assert o[["train_time_s", "n_updates", "final_val_macro_f1"]].notna().all().all()


def test_a_saved_trial_is_reproduced_by_rerunning_it(saved):
    t = saved["trials"]
    r = t[t.trial == 16].iloc[0]                                          # 1x32, Mini-Batch GD, lr 0.1, 50 epochs: about 1 s
    cfg = {k: (None if pd.isna(r[k]) else r[k]) for k in T.KEYS}
    cfg = {k: (int(v) if k in ("layers", "neurons", "batch_size", "epochs") else v) for k, v in cfg.items()}
    row, hist = T.run_config(cfg, 42, "search", 16, "rerun")
    assert row["init_hash"] == r.init_hash
    assert row["n_updates"] == r.n_updates
    assert row["final_val_loss"] == pytest.approx(r.final_val_loss, rel=1e-3)
    assert row["final_val_macro_f1"] == pytest.approx(r.final_val_macro_f1, abs=5e-3)
    row2, _ = T.run_config(cfg, 42, "search", 16, "rerun2")
    assert row2["final_val_loss"] == row["final_val_loss"]                 # bit-identical when run twice in one process


# ---------------------------------------------------------------- notebook 04 (Task 7 part)
def test_notebook04_embeds_the_tuner_verbatim_and_has_no_errors():
    import nbformat
    nb = nbformat.read(ROOT / "notebooks" / "04_tuning_regularization.ipynb", 4)
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert SEARCH_SRC.strip() in code                                      # the notebook contains the exact module source
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
    assert errors == []
    assert sum(1 for c in nb.cells if c.cell_type == "code" and any(o.output_type == "display_data" for o in c.get("outputs", []))) >= 3

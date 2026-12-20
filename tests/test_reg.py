"""Stage 5 / Task 8 tests: regularisation experiment design, integrity of the SAVED results in results/regularization/,
selection rule (deterministic tie-break), early-stopping invariants, penalty gradients, grouped paired bootstrap, and 'test split never loaded'."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import dnn  # noqa: E402
import reg_experiments as RE  # noqa: E402
import reg_report as RP  # noqa: E402

REG = ROOT / "results" / "regularization"
RUNS = pd.read_csv(REG / "reg_runs.csv")
HIST = pd.read_csv(REG / "reg_hist.csv")

# the intended design, written out independently of the code under test
GRID = {"l2": [1e-5, 1e-4, 1e-3, 1e-2], "l1": [1e-6, 1e-5, 1e-4, 1e-3], "dropout": [0.1, 0.2, 0.3, 0.5], "early_stopping": [3, 5, 10]}


# ------------------------------------------------------------------ design
def test_experiment_plan_matches_the_intended_grid():
    ex = RE.experiments()
    assert len(ex) == 2 + sum(len(v) for v in GRID.values()) == 17
    assert 3 * len(ex) == 51
    assert ex[0][0] == "baseline" and ex[0][2] == {}
    by = {}
    for fam, _, over in ex:
        by.setdefault(fam, []).append(over)
    assert [o["l2"] for o in by["l2"]] == GRID["l2"] and [o["l1"] for o in by["l1"]] == GRID["l1"]
    assert [o["dropout"] for o in by["dropout"]] == GRID["dropout"] and [o["es_patience"] for o in by["early_stopping"]] == GRID["early_stopping"]
    assert by["underfit_ref"] == [dict(hidden=(2,))]
    assert RE.SEEDS == [42, 43, 44]
    assert RE.BASE == dict(hidden=(64, 32), activation="relu", init="he", optimizer="Adam", lr=0.001, batch_size=32, epochs=50)


def test_each_technique_changes_exactly_one_thing():
    for fam, _, over in RE.experiments():
        if fam in ("l2", "l1", "dropout", "early_stopping"):
            assert len(over) == 1


# ------------------------------------------------------------------ saved-result integrity
def test_all_54_runs_present_once_with_no_gaps():
    expected = {f"{f}_{s}_s{sd}" for f, s, _ in RE.experiments() for sd in RE.SEEDS}
    assert len(expected) == 51
    got = list(RUNS.run_id)
    assert len(got) == len(set(got)) == 54, "duplicate or missing run rows"
    assert expected <= set(got)
    comb = RUNS[RUNS.family == "combined"]
    assert len(comb) == 3 and set(comb.seed) == set(RE.SEEDS) and comb.setting.nunique() == 1
    assert set(HIST.run_id) == set(got)


def test_no_missing_values_or_divergence_in_key_columns():
    key = ["final_train_loss", "final_val_loss", "final_train_macro_f1", "final_val_macro_f1", "n_updates", "train_time_s", "epochs_run", "init_hash"]
    assert RUNS[key].notna().all().all()
    assert not RUNS.diverged.any()
    assert np.isfinite(RUNS[["final_train_loss", "final_val_loss", "w_l1_norm", "w_l2_norm"]].to_numpy()).all()
    assert RUNS.final_val_macro_f1.between(0, 1).all() and RUNS.final_train_macro_f1.between(0, 1).all()


def test_every_run_shares_the_baseline_setup_except_the_one_changed_factor():
    for c, v in [("activation", "relu"), ("init", "he"), ("optimizer", "Adam"), ("lr", 0.001), ("batch_size", 32), ("epochs_requested", 50)]:
        assert (RUNS[c] == v).all(), c
    assert (RUNS[RUNS.family != "underfit_ref"].hidden == "(64, 32)").all()
    assert (RUNS[RUNS.family == "underfit_ref"].hidden == "(2,)").all()
    for fam in ("baseline", "underfit_ref"):
        assert (RUNS[RUNS.family == fam][["l1", "l2", "dropout"]] == 0).all().all()
    for fam, col in [("l2", "l2"), ("l1", "l1"), ("dropout", "dropout")]:
        g = RUNS[RUNS.family == fam]
        others = [c for c in ("l1", "l2", "dropout") if c != col]
        assert (g[others] == 0).all().all() and (g[col] > 0).all() and g.es_patience.isna().all()
    # same seed -> same initial weights for every network with the baseline architecture
    same_arch = RUNS[RUNS.family != "underfit_ref"]
    assert (same_arch.groupby("seed").init_hash.nunique() == 1).all()
    assert same_arch.groupby("init_hash").seed.nunique().eq(1).all()


def test_updates_match_epochs_for_all_runs():
    steps = int(np.ceil(2809 / 32))
    assert (RUNS.n_updates == RUNS.epochs_run * steps).all()
    full = RUNS[RUNS.es_patience.isna()]
    assert (full.epochs_run == 50).all() and not full.stopped_early.any()


def test_history_rows_match_epochs_run_and_are_epoch_ordered():
    cnt = HIST.groupby("run_id").epoch.agg(["count", "min", "max"])
    r = RUNS.set_index("run_id")
    assert (cnt["count"] == r.epochs_run.reindex(cnt.index)).all()
    assert (cnt["min"] == 1).all() and (cnt["max"] == cnt["count"]).all()
    assert HIST[["train_loss", "val_loss", "val_macro_f1"]].notna().all().all()


def test_baseline_reproduces_stage4_adam_exactly():
    m = pd.read_csv(ROOT / "results" / "dnn" / "main_adam.csv").set_index("seed")
    b = RUNS[RUNS.family == "baseline"].set_index("seed")
    assert set(b.index) == set(m.index) == {42, 43, 44}
    for sd in b.index:
        assert b.loc[sd, "init_hash"] == m.loc[sd, "init_hash"]
        assert b.loc[sd, "n_updates"] == m.loc[sd, "n_updates"] == 4400
        for c in ("final_train_loss", "final_val_loss", "final_val_macro_f1"):
            assert abs(b.loc[sd, c] - m.loc[sd, c]) < 1e-6, (sd, c)


# ------------------------------------------------------------------ selection rule
def test_pick_best_prefers_lowest_loss_and_breaks_exact_ties_by_fewest_updates():
    g = pd.DataFrame(dict(setting=["patience=10", "patience=3", "patience=5"], vl=[0.65, 0.65, 0.65], vf=[0.78] * 3, upd=[1290.0, 675.0, 850.0]))
    for perm in ([0, 1, 2], [2, 1, 0], [1, 2, 0]):            # result must not depend on row order or on string sort order
        assert RE.pick_best(g.iloc[perm]).setting == "patience=3"
    g2 = pd.DataFrame(dict(setting=["a", "b"], vl=[0.70, 0.69], vf=[0.7, 0.7], upd=[10.0, 9999.0]))
    assert RE.pick_best(g2).setting == "b"                    # a real difference in loss beats cost


def test_saved_selection_matches_recomputation_and_uses_no_test_split():
    saved = json.load(open(REG / "reg_selected.json"))
    assert saved["uses_test_split"] is False
    assert RE.select() == saved["selected"]
    assert saved["selected"]["early_stopping"]["setting"] == "patience=3"
    assert saved["selected"]["early_stopping"]["n_settings_tied_on_val_loss"] == 3


def test_combined_run_uses_the_selected_settings():
    sel = json.load(open(REG / "reg_selected.json"))["selected"]
    c = RUNS[RUNS.family == "combined"]
    assert (c.l2 == float(sel["l2"]["setting"].split("=")[1])).all()
    assert (c.dropout == float(sel["dropout"]["setting"].split("=")[1])).all()
    assert (c.es_patience == int(sel["early_stopping"]["setting"].split("=")[1])).all()
    assert (c.l1 == 0).all()


# ------------------------------------------------------------------ early stopping invariants (saved runs)
def test_early_stopping_restores_the_best_validation_loss_epoch():
    es = RUNS[RUNS.es_patience.notna()]
    assert es.stopped_early.all()
    # evaluating the restored weights reproduces the best validation loss seen during training
    assert np.allclose(es.final_val_loss, es.min_val_loss_history, atol=1e-5)
    assert (es.best_epoch == es.min_val_loss_epoch_history).all()
    # stopped exactly `patience` epochs after the best epoch
    assert (es.epochs_run == es.best_epoch + es.es_patience).all()


def test_early_stopping_patiences_restore_identical_weights_but_cost_differs():
    es = RUNS[RUNS.family == "early_stopping"]
    for sd, g in es.groupby("seed"):
        assert g.final_val_loss.nunique() == 1 and g.final_val_macro_f1.nunique() == 1 and g.best_epoch.nunique() == 1
        g = g.sort_values("es_patience")
        assert g.n_updates.is_monotonic_increasing and g.n_updates.nunique() == 3


def test_baseline_overfits_in_loss_and_underfit_reference_is_worse_than_baseline():
    b = RUNS[RUNS.family == "baseline"]
    bh = HIST[HIST.run_id.str.startswith("baseline_none")]
    for rid, g in bh.groupby("run_id"):
        assert g.val_loss.iloc[-1] > g.val_loss.min() + 0.3          # validation loss rises long after its minimum
        assert g.train_loss.iloc[-1] < g.train_loss.iloc[0]
    u = RUNS[RUNS.family == "underfit_ref"]
    assert u.final_train_macro_f1.mean() < b.final_train_macro_f1.mean() - 0.05
    assert u.final_val_macro_f1.mean() < b.final_val_macro_f1.mean() - 0.04


# ------------------------------------------------------------------ what L1 / L2 do (saved weights statistics)
def test_stronger_l2_gives_smaller_weights_and_stronger_l1_gives_more_near_zero_weights():
    l2 = RUNS[RUNS.family == "l2"].groupby("l2").w_l2_norm.mean().sort_index()
    assert l2.is_monotonic_decreasing and l2.iloc[-1] < RUNS[RUNS.family == "baseline"].w_l2_norm.mean()
    l1 = RUNS[RUNS.family == "l1"].groupby("l1")
    assert l1["w_l1_norm"].mean().sort_index().is_monotonic_decreasing
    sp = l1["w_frac_abs_lt_1e-3"].mean().sort_index()
    assert sp.is_monotonic_increasing and sp.iloc[-1] > 10 * RUNS[RUNS.family == "baseline"]["w_frac_abs_lt_1e-3"].mean()


# ------------------------------------------------------------------ penalty gradients and dropout (tiny live network)
def _tiny(l1=0.0, l2=0.0, dropout=0.0):
    return dnn.DNN(6, 3, (5, 4), "tanh", "xavier", l1=l1, l2=l2, dropout=dropout, seed=0, dtype=np.float64)


def test_l2_and_l1_add_exactly_their_gradient_terms_to_the_weight_grads_only():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(12, 6)), rng.integers(0, 3, 12)
    base = _tiny()
    for l1, l2 in [(0.0, 0.3), (0.2, 0.0), (0.2, 0.3)]:
        net = _tiny(l1, l2)
        for a, b in zip(net.W, base.W):
            assert np.array_equal(a, b)                        # same seed -> same weights
        _, _, g0 = base.loss_and_grads(X, y, train=False)
        _, _, g1 = net.loss_and_grads(X, y, train=False)
        for k, W in enumerate(base.W):
            assert np.allclose(g1[2 * k] - g0[2 * k], l2 * W + l1 * np.sign(W))
            assert np.array_equal(g1[2 * k + 1], g0[2 * k + 1])   # biases are not penalised
        t0, d0, _ = base.loss_and_grads(X, y, train=False)
        t1, d1, _ = net.loss_and_grads(X, y, train=False)
        assert np.isclose(d1, d0)
        assert np.isclose(t1 - d1, sum(0.5 * l2 * np.sum(W * W) + l1 * np.sum(np.abs(W)) for W in base.W))


def test_penalty_is_zero_without_regularisation_and_positive_with():
    assert _tiny().penalty() == 0.0
    assert _tiny(l2=0.1).penalty() > 0 and _tiny(l1=0.1).penalty() > 0


def test_dropout_is_inverted_scaled_off_at_inference_and_seeded():
    net = _tiny(dropout=0.4)
    X = np.random.default_rng(2).normal(size=(2000, 6))
    m1 = net.sample_masks(2000, np.random.default_rng(5))
    m2 = net.sample_masks(2000, np.random.default_rng(5))
    for a, b in zip(m1, m2):
        assert np.array_equal(a, b)
        assert set(np.unique(a)) <= {0.0, 1 / 0.6}
        assert abs(a.mean() - 1.0) < 0.05                        # expectation preserved
    l_eval_1, _ = net.forward(X, train=False)
    l_eval_2, _ = net.forward(X, train=False)
    assert np.array_equal(l_eval_1, l_eval_2)                    # inference is deterministic (no dropout)
    l_train, _ = net.forward(X, train=True, rng=np.random.default_rng(9))
    assert not np.allclose(l_train, l_eval_1)


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_invalid_dropout_rate_is_rejected(bad):
    with pytest.raises(ValueError):
        dnn.DNN(4, 2, (3,), dropout=bad)


def test_fit_with_early_stopping_stops_and_restores_best_weights_live():
    import optimizers as O
    rng = np.random.default_rng(3)
    X = rng.normal(size=(120, 6)); y = (X[:, 0] + 0.3 * rng.normal(size=120) > 0).astype(int)
    Xv = rng.normal(size=(60, 6)); yv = (Xv[:, 0] > 0).astype(int)
    net = dnn.DNN(6, 2, (32,), "relu", "he", seed=1)
    H = dnn.fit(net, X, y, Xv, yv, O.make_optimizer("Adam", 0.05, batch_size=16), 200, seed=1,
                early_stopping=dict(patience=3, min_delta=0.0, monitor="val_loss", restore_best=True))
    m = H["meta"]
    assert m["stopped_early"] and m["epochs_run"] == m["best_epoch"] + 3 < 200
    assert abs(net.evaluate(Xv, yv)[0] - min(H["val_loss"])) < 1e-5


# ------------------------------------------------------------------ validation predictions and the grouped paired bootstrap
VP = pd.read_csv(REG / "val_preds.csv")


def test_saved_val_predictions_reproduce_the_logged_scores_and_share_labels():
    assert set(VP.config) == set(RP.HEAD) and set(VP.seed) == {42, 43, 44}
    assert (VP.groupby(["config", "seed"]).size() == 601).all()
    assert VP.groupby("config").seed_id.nunique().eq(168).all()
    y0 = VP[(VP.config == "baseline") & (VP.seed == 42)].sort_values("row")
    for _, g in VP.groupby(["config", "seed"]):
        g = g.sort_values("row")
        assert np.array_equal(g.y_true.to_numpy(), y0.y_true.to_numpy()) and np.array_equal(g.seed_id.to_numpy(), y0.seed_id.to_numpy())
    key = {"baseline": ("baseline", "none")}
    sel = json.load(open(REG / "reg_selected.json"))["selected"]
    key.update({k: (k, sel[k]["setting"]) for k in ("l2", "l1", "dropout", "early_stopping")})
    key["combined"] = ("combined", RUNS[RUNS.family == "combined"].setting.iloc[0])
    for k, (fam, st) in key.items():
        for sd in (42, 43, 44):
            g = VP[(VP.config == k) & (VP.seed == sd)].sort_values("row")
            logged = RUNS[(RUNS.family == fam) & (RUNS.setting == st) & (RUNS.seed == sd)].final_val_macro_f1.iloc[0]
            assert abs(dnn.macro_f1(g.y_true, g.y_pred, 7) - logged) < 1e-9


def test_report_macro_f1_matches_the_scratch_and_sklearn_definitions():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(4)
    y, p = rng.integers(0, 7, 300), rng.integers(0, 7, 300)
    assert abs(RP.macro_f1_from_preds(y, p) - dnn.macro_f1(y, p, 7)) < 1e-12
    assert abs(RP.macro_f1_from_preds(y, p) - f1_score(y, p, average="macro", labels=range(7), zero_division=0)) < 1e-12


def test_bootstrap_weights_of_one_reproduce_the_plain_score_and_groups_stay_together():
    rng = np.random.default_rng(6)
    y, p = rng.integers(0, 7, 200), rng.integers(0, 7, 200)
    grp = np.repeat(np.arange(40), 5)
    G = RP._counts(y, p, grp)
    assert G.shape == (40, 3, 7)
    assert abs(RP._macro_f1_from_counts(np.ones((1, 40)), G)[0] - dnn.macro_f1(y, p, 7)) < 1e-12
    w = np.zeros((1, 40)); w[0, 3] = 2                          # resample = group 3 twice: exactly its 5 rows duplicated
    sub = grp == 3
    assert abs(RP._macro_f1_from_counts(w, G)[0] - dnn.macro_f1(np.r_[y[sub], y[sub]], np.r_[p[sub], p[sub]], 7)) < 1e-12


def test_bootstrap_table_is_consistent_with_logged_runs():
    bt = pd.read_csv(REG / "reg_bootstrap.csv").set_index("config")
    s = RP.summary(RUNS).set_index("family")
    assert abs(bt.loc["baseline", "val_macro_f1_mean_over_seeds"] - s.loc["baseline", "final_val_macro_f1_mean"]) < 1e-9
    assert bt.loc["baseline", "diff_vs_baseline"] == 0 and bt.loc["baseline", "diff_ci95_lo"] == 0
    for k in bt.index:
        assert bt.loc[k, "ci95_lo"] < bt.loc[k, "val_macro_f1_mean_over_seeds"] < bt.loc[k, "ci95_hi"]
        assert bt.loc[k, "n_groups"] == 168


def test_bootstrap_of_identical_predictions_gives_zero_difference():
    vp = VP[VP.config.isin(["baseline"])].copy()
    vp2 = vp.copy(); vp2["config"] = "l2"
    both = pd.concat([vp, vp2] + [vp.assign(config=k) for k in ("l1", "dropout", "early_stopping", "combined")])
    bt = RP.bootstrap(both, n_boot=200, seed=1).set_index("config")
    assert (bt.diff_vs_baseline.abs() < 1e-12).all() and (bt.diff_ci95_lo.abs() < 1e-12).all() and (bt.diff_ci95_hi.abs() < 1e-12).all()


def test_findings_file_agrees_with_the_csvs():
    f = json.load(open(REG / "reg_findings.json"))
    s = pd.read_csv(REG / "reg_summary.csv")
    assert f["n_runs"] == len(RUNS) == 54 and f["n_diverged"] == 0 and f["uses_test_split"] is False
    assert abs(f["baseline"]["final_val_f1"] - s[s.family == "baseline"].final_val_macro_f1_mean.iloc[0]) < 1e-9
    assert f["early_stopping_patiences_identical"] is True


# ------------------------------------------------------------------ the test split is never loaded
@pytest.mark.parametrize("fname", ["reg_experiments.py", "reg_report.py"])
def test_task8_code_never_touches_the_test_split(fname):
    src = (SRC / fname).read_text(encoding="utf-8")
    for bad in ('split == "test"', "split=='test'", '"Xte"', "'Xte'", '"yte"', "test_idx", "splits.csv"):
        assert bad not in src, (fname, bad)
    d = RE.load_xy()
    assert sorted(d) == ["Xtr", "Xva", "val_is_variant", "ytr", "yva"] and len(d["yva"]) == 601 and len(d["ytr"]) == 2809


def test_report_module_imports_no_model_code():
    src = (SRC / "reg_report.py").read_text(encoding="utf-8")
    for bad in ("import dnn", "import reg_experiments", "dnn_experiments", "sklearn"):
        assert bad not in src


# ------------------------------------------------------------------ notebook 04, Part B
def test_notebook04_part_b_embeds_the_runner_verbatim_runs_without_errors_and_shows_figures():
    import nbformat
    nb = nbformat.read(ROOT / "notebooks" / "04_tuning_regularization.ipynb", 4)
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert (SRC / "reg_experiments.py").read_text(encoding="utf-8").strip() in code
    assert not [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
    md = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    assert "Part B - Task 8" in md and "not yet in this notebook" not in md and "NOT in this notebook yet" not in md
    shown = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "display_data")
    assert shown >= 7                                           # 3 tuning figures + learning curves, sweeps, before/after, time
    text = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "stream")
    assert "max relative error" in text and "init_hash_equal" in text


def test_runner_cli_is_skipped_when_embedded_in_a_notebook():
    src = (SRC / "reg_experiments.py").read_text(encoding="utf-8")
    assert '__main__" and sys.argv[0].endswith("reg_experiments.py")' in src

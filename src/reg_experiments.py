"""Stage 5, Task 8: L1, L2, inverted dropout and early stopping on the scratch DNN, against the Stage-4 baseline.

Uses ONLY the train and validation splits (dnn_experiments.load_xy); the test split is never loaded.
Controlled design: every run uses the Stage-4 setup (2000-64-32-7, ReLU, He init, Adam lr 0.001, batch 32, up to 50 epochs,
float32), the same partitions, and seeds 42/43/44 (same seed -> same initial weights, same batch order, same dropout stream).
Only the regularisation setting changes. The baseline is re-run here and checked against results/dnn/main_adam.csv.
Metrics are computed AFTER training (so early-stopping runs are scored with the restored best weights) in eval mode (no dropout).
Selection of the strength inside each family: lowest mean final validation loss over the 3 seeds.
CLI (from src/):  python reg_experiments.py run [--budget-s 230] | combined | status
Outputs in results/regularization/: reg_runs.csv (one row per run), reg_hist.csv (per-epoch curves), reg_selected.json.
"""
import argparse
import json
import platform
import sys
import time

import numpy as np
import pandas as pd

import dnn
import optimizers as O
from dnn_experiments import load_xy
from schema import LABELS, RESULTS

OUT = RESULTS / "regularization"
OUT.mkdir(parents=True, exist_ok=True)
BASE = dict(hidden=(64, 32), activation="relu", init="he", optimizer="Adam", lr=0.001, batch_size=32, epochs=50)
SEEDS = [42, 43, 44]
GRID = {"l2": [1e-5, 1e-4, 1e-3, 1e-2], "l1": [1e-6, 1e-5, 1e-4, 1e-3], "dropout": [0.1, 0.2, 0.3, 0.5],
        "early_stopping": [3, 5, 10]}            # early-stopping values = patience (epochs), monitor val loss, restore best weights
RUN_COLS = ["run_id", "family", "setting", "seed", "hidden", "activation", "init", "optimizer", "lr", "batch_size", "epochs_requested",
            "l1", "l2", "dropout", "es_patience", "n_params", "init_hash", "epochs_run", "stopped_early", "best_epoch", "n_updates",
            "train_time_s", "eval_time_s", "ms_per_update", "final_train_loss", "final_train_acc", "final_train_macro_f1",
            "final_val_loss", "final_val_acc", "final_val_macro_f1", "final_val_clean_macro_f1", "gen_gap_loss", "gen_gap_f1",
            "min_val_loss_epoch_history", "min_val_loss_history", "w_l1_norm", "w_l2_norm", "w_frac_abs_lt_1e-3", "diverged", "env"]


def experiments():
    """(run family, setting label, overrides) for every run of the sweep, baseline first."""
    ex = [("baseline", "none", {}), ("underfit_ref", "hidden=(2,)", dict(hidden=(2,)))]
    ex += [("l2", f"l2={v:g}", dict(l2=v)) for v in GRID["l2"]]
    ex += [("l1", f"l1={v:g}", dict(l1=v)) for v in GRID["l1"]]
    ex += [("dropout", f"p={v:g}", dict(dropout=v)) for v in GRID["dropout"]]
    ex += [("early_stopping", f"patience={v}", dict(es_patience=v)) for v in GRID["early_stopping"]]
    return ex


def run_one(family, setting, over, seed, run_id):
    d = load_xy()
    c = dict(BASE, l1=0.0, l2=0.0, dropout=0.0, es_patience=None)
    c.update(over)
    net = dnn.DNN(d["Xtr"].shape[1], len(LABELS), c["hidden"], c["activation"], c["init"], l1=c["l1"], l2=c["l2"],
                  dropout=c["dropout"], seed=seed)
    init_hash = net.param_hash()
    opt = O.make_optimizer(c["optimizer"], c["lr"], batch_size=c["batch_size"])
    es = None if c["es_patience"] is None else dict(patience=int(c["es_patience"]), min_delta=0.0, monitor="val_loss", restore_best=True)
    H = dnn.fit(net, d["Xtr"], d["ytr"], d["Xva"], d["yva"], opt, c["epochs"], seed=seed, early_stopping=es)
    m = H["meta"]
    hist = pd.DataFrame({k: v for k, v in H.items() if k != "meta"})
    hist.insert(0, "run_id", run_id)
    row = {k: np.nan for k in RUN_COLS}
    W = np.concatenate([w.ravel() for w in net.W]).astype(np.float64)
    row.update(run_id=run_id, family=family, setting=setting, seed=seed, hidden=str(c["hidden"]), activation=c["activation"], init=c["init"],
               optimizer=c["optimizer"], lr=c["lr"], batch_size=m["batch_size"], epochs_requested=c["epochs"], l1=c["l1"], l2=c["l2"],
               dropout=c["dropout"], es_patience=c["es_patience"], n_params=net.n_params(), init_hash=init_hash, epochs_run=m["epochs_run"],
               stopped_early=m["stopped_early"], best_epoch=m["best_epoch"] if es else np.nan, n_updates=m["n_updates"],
               train_time_s=round(m["train_time_s"], 3), eval_time_s=round(m["eval_time_s"], 3),
               ms_per_update=round(1000 * m["train_time_s"] / max(m["n_updates"], 1), 4), diverged=m["diverged"],
               env=f"python {platform.python_version()} numpy {np.__version__} 1 CPU")
    if not m["diverged"]:
        tl, ta, _ = net.evaluate(d["Xtr"], d["ytr"])
        vl, va, vf = net.evaluate(d["Xva"], d["yva"])
        pr_tr, pr_va = net.predict(d["Xtr"]), net.predict(d["Xva"])
        tf = dnn.macro_f1(d["ytr"], pr_tr, len(LABELS))
        clean = ~d["val_is_variant"]
        ok = hist.dropna(subset=["val_loss"])
        row.update(final_train_loss=tl, final_train_acc=ta, final_train_macro_f1=tf, final_val_loss=vl, final_val_acc=va, final_val_macro_f1=vf,
                   final_val_clean_macro_f1=dnn.macro_f1(d["yva"][clean], pr_va[clean], len(LABELS)), gen_gap_loss=vl - tl, gen_gap_f1=tf - vf,
                   min_val_loss_history=ok.val_loss.min(), min_val_loss_epoch_history=int(ok.loc[ok.val_loss.idxmin(), "epoch"]),
                   w_l1_norm=float(np.abs(W).sum()), w_l2_norm=float(np.sqrt((W * W).sum())), **{"w_frac_abs_lt_1e-3": float((np.abs(W) < 1e-3).mean())})
    return row, hist


def _append(rows_path, hist_path, row, hist):
    pd.DataFrame([row])[RUN_COLS].to_csv(rows_path, mode="a", header=not rows_path.exists(), index=False)
    hist.to_csv(hist_path, mode="a", header=not hist_path.exists(), index=False)


def run(budget_s=None, plan=None, tag=""):
    rp, hp = OUT / "reg_runs.csv", OUT / "reg_hist.csv"
    done = set(pd.read_csv(rp).run_id) if rp.exists() else set()
    t0 = time.perf_counter()
    for family, setting, over in (plan or experiments()):
        for seed in SEEDS:
            rid = f"{family}_{setting}_s{seed}"
            if rid in done:
                continue
            if budget_s is not None and time.perf_counter() - t0 > budget_s:
                print("time budget reached; re-run to continue.")
                return
            row, hist = run_one(family, setting, over, seed, rid)
            _append(rp, hp, row, hist)
            print(f"{rid:34s} ep {row['epochs_run']:>2.0f} upd {row['n_updates']:>5.0f} train F1 {row['final_train_macro_f1']:.3f} val loss {row['final_val_loss']:.3f} "
                  f"F1 {row['final_val_macro_f1']:.3f} {row['train_time_s']:.1f}s")
    print("done")


def pick_best(g):
    """Deterministic tie-break: lowest mean final val loss; exact ties -> fewest mean updates."""
    return g.sort_values(["vl", "upd", "setting"], ascending=[True, True, True], kind="mergesort").iloc[0]


def select():
    """Best strength per family (lowest mean final val loss; ties -> fewest mean updates), written to reg_selected.json."""
    r = pd.read_csv(OUT / "reg_runs.csv")
    sel = {}
    for fam in ("l2", "l1", "dropout", "early_stopping"):
        g = r[r.family == fam].groupby("setting").agg(
            vl=("final_val_loss", "mean"),
            vf=("final_val_macro_f1", "mean"),
            upd=("n_updates", "mean"),
        ).reset_index()
        b = pick_best(g)
        n_tied = int((g.vl == b.vl).sum())
        sel[fam] = dict(setting=b.setting, mean_val_loss=float(b.vl), mean_val_macro_f1=float(b.vf),
                        n_settings_tied_on_val_loss=n_tied)
    json.dump(dict(rule="lowest mean final val loss over seeds 42/43/44 within each family; exact ties -> fewest mean updates",
                   selected=sel, uses_test_split=False),
              open(OUT / "reg_selected.json", "w"), indent=2)
    return sel


def headline_configs():
    """The 6 headline configurations (baseline, best per family, combined) mapped to (family, setting, overrides)."""
    sel = json.load(open(OUT / "reg_selected.json"))["selected"]
    l2 = float(sel["l2"]["setting"].split("=")[1])
    l1 = float(sel["l1"]["setting"].split("=")[1])
    p = float(sel["dropout"]["setting"].split("=")[1])
    pat = int(sel["early_stopping"]["setting"].split("=")[1])
    comb_st = f"l2={l2:g}+p={p:g}+patience={pat}"
    return [
        ("baseline", "none", {}),
        ("l2", sel["l2"]["setting"], dict(l2=l2)),
        ("l1", sel["l1"]["setting"], dict(l1=l1)),
        ("dropout", sel["dropout"]["setting"], dict(dropout=p)),
        ("early_stopping", sel["early_stopping"]["setting"], dict(es_patience=pat)),
        ("combined", comb_st, dict(l2=l2, dropout=p, es_patience=pat)),
    ]


def val_predictions():
    """Re-train the 6 headline configs x 3 seeds deterministically and save validation predictions."""
    from splits import load_dataset
    df = load_dataset()
    va = df[df.split == "val"].reset_index(drop=True)
    d = load_xy()
    runs = pd.read_csv(OUT / "reg_runs.csv")
    parts = []
    for fam, st, over in headline_configs():
        for seed in SEEDS:
            c = dict(BASE, l1=0.0, l2=0.0, dropout=0.0, es_patience=None)
            c.update(over)
            net = dnn.DNN(d["Xtr"].shape[1], len(LABELS), c["hidden"], c["activation"], c["init"],
                          l1=c["l1"], l2=c["l2"], dropout=c["dropout"], seed=seed)
            opt = O.make_optimizer(c["optimizer"], c["lr"], batch_size=c["batch_size"])
            es = None if c["es_patience"] is None else dict(patience=int(c["es_patience"]), min_delta=0.0,
                                                             monitor="val_loss", restore_best=True)
            dnn.fit(net, d["Xtr"], d["ytr"], d["Xva"], d["yva"], opt, c["epochs"], seed=seed, early_stopping=es)
            pred = net.predict(d["Xva"])
            vl, _, vf = net.evaluate(d["Xva"], d["yva"])
            ref = runs[(runs.family == fam) & (runs.setting == st) & (runs.seed == seed)].iloc[0]
            assert abs(vl - ref.final_val_loss) < 1e-4 and abs(vf - ref.final_val_macro_f1) < 1e-4, (fam, st, seed, vl, ref.final_val_loss, vf, ref.final_val_macro_f1)
            parts.append(pd.DataFrame(dict(config=fam, seed=seed, row=np.arange(len(va)),
                                           seed_id=va["seed_id"].values, y_true=d["yva"], y_pred=pred)))
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(OUT / "val_preds.csv", index=False)
    print(f"wrote val_preds.csv: {len(out)} rows")


def combined():
    """Best L2 + best dropout + best early-stopping patience together (3 seeds)."""
    sel = select()
    l2 = float(sel["l2"]["setting"].split("=")[1])
    p = float(sel["dropout"]["setting"].split("=")[1])
    pat = int(sel["early_stopping"]["setting"].split("=")[1])
    plan = [("combined", f"l2={l2:g}+p={p:g}+patience={pat}", dict(l2=l2, dropout=p, es_patience=pat))]
    run(plan=plan)
    print("combined plan:", plan[0][1])


def status():
    p = OUT / "reg_runs.csv"
    n = len(pd.read_csv(p)) if p.exists() else 0
    total = 3 * len(experiments()) + 3
    print(f"reg_runs {n} of {total} (51 sweep + 3 combined)")


if __name__ == "__main__" and sys.argv[0].endswith("reg_experiments.py"):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "combined", "valpreds", "status"])
    ap.add_argument("--budget-s", type=float, default=None)
    a = ap.parse_args()
    {"run": lambda: run(a.budget_s), "combined": combined, "valpreds": val_predictions, "status": status}[a.cmd]()

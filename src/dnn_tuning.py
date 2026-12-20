"""Stage 5, Task 7: our own hyper-parameter search for the scratch DNN (no sklearn search classes).

Uses ONLY the train and validation splits (via dnn_experiments.load_xy); the test split is never loaded.
Three phases, all resumable (each finished run is appended to its CSV; re-running skips what exists):
  search   random search: N distinct configurations sampled from the PDF's suggested space, one run each (seed 42),
           selected by FINAL-epoch validation macro-F1 (tie-break: lower final validation loss).
  confirm  the top-K search configurations are re-run with seeds 43 and 44 (42 is reused); best = highest MEAN val macro-F1.
           This removes most of the winner's curse of picking the maximum of N single noisy runs.
  ofat     one-factor-at-a-time around the confirmed best configuration, 3 seeds per value (impact of each hyper-parameter).
CLI (from src/):  python dnn_tuning.py search [--n 40] [--budget-s 240] | confirm [--k 5] | ofat [--budget-s 240] | status
Outputs in results/tuning/.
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

OUT = RESULTS / "tuning"
OUT.mkdir(parents=True, exist_ok=True)

# The PDF's suggested space (Task 7). "neurons" = neurons in EVERY hidden layer (width is shared across layers).
SPACE = dict(
    layers=[1, 2, 3, 4], neurons=[16, 32, 64, 128], lr=[0.1, 0.01, 0.001, 0.0001], batch_size=[16, 32, 64, 128],
    epochs=[50, 100, 200], activation=["sigmoid", "tanh", "relu", "leaky_relu"], init=["random", "xavier", "he"],
    optimizer=["Mini-Batch GD", "Momentum", "RMSProp", "Adam"], momentum=[0.8, 0.9, 0.99])
KEYS = list(SPACE)
SEARCH_SEED = 2024          # seeds the CONFIGURATION sampler only
TRAIN_SEED = 42             # init + shuffling seed of every search trial (same for all trials, so trials are paired)
CONFIRM_SEEDS = [42, 43, 44]
# Selection rule (stated once, used everywhere): highest final-epoch val macro-F1; ties -> lower final val loss.
RUN_COLS = (["run_id", "phase", "trial", "search_seed", "train_seed"] + KEYS +
            ["hidden", "n_params", "init_hash", "final_train_loss", "final_train_acc", "final_train_macro_f1",
             "final_val_loss", "final_val_acc", "final_val_macro_f1", "final_val_clean_macro_f1", "best_val_loss",
             "best_val_loss_epoch", "best_val_macro_f1", "n_updates", "ms_per_update", "train_time_s", "eval_time_s",
             "wall_s", "diverged", "env"])


def n_possible():
    """Size of the full grid (momentum only matters for the Momentum optimiser)."""
    base = int(np.prod([len(SPACE[k]) for k in KEYS if k not in ("optimizer", "momentum")]))
    return base * (len(SPACE["optimizer"]) - 1 + len(SPACE["momentum"]))


def effective(cfg):
    """Canonical form: momentum is only meaningful for the Momentum optimiser."""
    c = dict(cfg)
    if c["optimizer"] != "Momentum":
        c["momentum"] = None
    return c


def sample_configs(n, seed=SEARCH_SEED):
    """n DISTINCT configurations, deterministic in `seed` (independent of how the run is chunked or resumed)."""
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        c = effective({k: SPACE[k][int(rng.integers(len(SPACE[k])))] for k in KEYS})
        key = tuple(c[k] for k in KEYS)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def run_config(cfg, seed, phase, trial, run_id):
    """Train one configuration on train, evaluate on val. Returns (row dict, history DataFrame)."""
    cfg = effective(cfg)
    d = load_xy()
    hidden = (int(cfg["neurons"]),) * int(cfg["layers"])
    t_wall = time.perf_counter()
    net = dnn.DNN(d["Xtr"].shape[1], len(LABELS), hidden, cfg["activation"], cfg["init"], seed=seed)
    init_hash = net.param_hash()
    kw = dict(beta=cfg["momentum"]) if cfg["optimizer"] == "Momentum" else {}
    opt = O.make_optimizer(cfg["optimizer"], cfg["lr"], batch_size=int(cfg["batch_size"]), **kw)
    H = dnn.fit(net, d["Xtr"], d["ytr"], d["Xva"], d["yva"], opt, int(cfg["epochs"]), seed=seed)
    m = H["meta"]
    hist = pd.DataFrame({k: v for k, v in H.items() if k != "meta"})
    ok = hist.dropna(subset=["val_loss"])
    row = {c: np.nan for c in RUN_COLS}
    row.update(run_id=run_id, phase=phase, trial=trial, search_seed=SEARCH_SEED, train_seed=seed, hidden=str(hidden),
               n_params=net.n_params(), init_hash=init_hash, n_updates=m["n_updates"], train_time_s=round(m["train_time_s"], 3),
               eval_time_s=round(m["eval_time_s"], 3), ms_per_update=round(1000 * m["train_time_s"] / max(m["n_updates"], 1), 4),
               diverged=m["diverged"], env=f"python {platform.python_version()} numpy {np.__version__} 1 CPU")
    row.update({k: cfg[k] for k in KEYS})
    if len(ok) and not m["diverged"]:
        last = ok.iloc[-1]
        pred_tr, pred_va = net.predict(d["Xtr"]), net.predict(d["Xva"])
        clean = ~d["val_is_variant"]
        row.update(final_train_loss=last.train_loss, final_train_acc=last.train_acc,
                   final_train_macro_f1=dnn.macro_f1(d["ytr"], pred_tr, len(LABELS)),
                   final_val_loss=last.val_loss, final_val_acc=last.val_acc, final_val_macro_f1=last.val_macro_f1,
                   final_val_clean_macro_f1=dnn.macro_f1(d["yva"][clean], pred_va[clean], len(LABELS)),
                   best_val_loss=ok.val_loss.min(), best_val_loss_epoch=int(ok.loc[ok.val_loss.idxmin(), "epoch"]),
                   best_val_macro_f1=ok.val_macro_f1.max())
    row["wall_s"] = round(time.perf_counter() - t_wall, 3)
    hist.insert(0, "run_id", run_id)
    return row, hist


def _append(rows_path, hist_path, row, hist):
    pd.DataFrame([row])[RUN_COLS].to_csv(rows_path, mode="a", header=not rows_path.exists(), index=False)
    hist.to_csv(hist_path, mode="a", header=not hist_path.exists(), index=False)


def _done_ids(path):
    return set(pd.read_csv(path).run_id) if path.exists() else set()


def rank(df):
    """Order by the selection rule (diverged / NaN runs last)."""
    d = df[~df.diverged.astype(bool)].dropna(subset=["final_val_macro_f1"])
    return d.sort_values(["final_val_macro_f1", "final_val_loss"], ascending=[False, True])


def _time_left(t0, budget):
    return budget is None or (time.perf_counter() - t0) < budget


def search(n=40, budget_s=None):
    rp, hp = OUT / "search_trials.csv", OUT / "search_hist.csv"
    cfgs, done, t0 = sample_configs(n), _done_ids(rp), time.perf_counter()
    json.dump(dict(space=SPACE, n_trials=n, n_possible_configs=n_possible(), search_seed=SEARCH_SEED, train_seed=TRAIN_SEED,
                   selection="final-epoch val macro-F1, tie-break lower final val loss", sampler="uniform over each list, distinct configs",
                   note="momentum is drawn for every trial but only used (and recorded) when optimizer == Momentum"),
              open(OUT / "search_config.json", "w"), indent=2)
    for i, cfg in enumerate(cfgs):
        rid = f"search_{i:03d}"
        if rid in done:
            continue
        if not _time_left(t0, budget_s):
            print(f"time budget reached; {len(_done_ids(rp))}/{n} trials done. Re-run to continue.")
            return
        row, hist = run_config(cfg, TRAIN_SEED, "search", i, rid)
        _append(rp, hp, row, hist)
        print(f"{rid} {cfg['optimizer']:13s} L{cfg['layers']}x{cfg['neurons']:<3d} lr={cfg['lr']:<7} bs={cfg['batch_size']:<3d} ep={cfg['epochs']:<3d} "
              f"{cfg['activation']:10s} {cfg['init']:6s} -> val F1 {row['final_val_macro_f1']:.3f} loss {row['final_val_loss']:.3f} "
              f"{row['wall_s']:.1f}s diverged={row['diverged']}")
    print(f"search complete: {len(_done_ids(rp))}/{n} trials")


def confirm(k=5):
    s = rank(pd.read_csv(OUT / "search_trials.csv"))
    top = s.head(k)
    rp, hp = OUT / "confirm_runs.csv", OUT / "confirm_hist.csv"
    done = _done_ids(rp)
    for _, r in top.iterrows():
        cfg = {kk: (None if pd.isna(r[kk]) else r[kk]) for kk in KEYS}
        cfg = {kk: (int(v) if kk in ("layers", "neurons", "batch_size", "epochs") else v) for kk, v in cfg.items()}
        for seed in CONFIRM_SEEDS:
            rid = f"confirm_t{int(r.trial):03d}_s{seed}"
            if rid in done:
                continue
            row, hist = run_config(cfg, seed, "confirm", int(r.trial), rid)
            _append(rp, hp, row, hist)
            print(f"{rid} -> val F1 {row['final_val_macro_f1']:.3f} loss {row['final_val_loss']:.3f} {row['wall_s']:.1f}s")
    c = pd.read_csv(rp)
    c = c[c.trial.isin(top.trial)]
    g = c.groupby("trial").agg(n_seeds=("train_seed", "nunique"), val_f1_mean=("final_val_macro_f1", "mean"),
                               val_f1_std=("final_val_macro_f1", lambda x: x.std(ddof=0)), val_loss_mean=("final_val_loss", "mean"),
                               train_f1_mean=("final_train_macro_f1", "mean"), time_mean_s=("wall_s", "mean")).reset_index()
    g = g.merge(s[["trial", "final_val_macro_f1"]].rename(columns={"final_val_macro_f1": "search_val_f1_seed42"}), on="trial")
    g = g.merge(s[["trial"] + KEYS], on="trial").sort_values(["val_f1_mean", "val_loss_mean"], ascending=[False, True])
    g.insert(0, "rank_confirmed", range(1, len(g) + 1))
    g.to_csv(OUT / "confirm_summary.csv", index=False)
    best = g.iloc[0]
    cfg = {kk: (None if pd.isna(best[kk]) else best[kk]) for kk in KEYS}
    cfg = {kk: (int(v) if kk in ("layers", "neurons", "batch_size", "epochs") else (float(v) if kk in ("lr", "momentum") and v is not None else v))
           for kk, v in cfg.items()}
    json.dump(dict(config=cfg, selected_from_trial=int(best.trial), val_macro_f1_mean_3seeds=float(best.val_f1_mean),
                   val_macro_f1_std_3seeds=float(best.val_f1_std), rule="highest mean final-epoch val macro-F1 over seeds 42/43/44 among the top-k search trials",
                   uses_test_split=False), open(OUT / "best_config.json", "w"), indent=2)
    print(g[["rank_confirmed", "trial", "search_val_f1_seed42", "val_f1_mean", "val_f1_std", "val_loss_mean"] + KEYS].to_string(index=False))
    print("best:", cfg)


def ofat_configs(center):
    """Vary one hyper-parameter at a time around `center`. Momentum values are run with the Momentum optimiser."""
    out, seen = [], set()
    for k in KEYS:
        for v in SPACE[k]:
            c = dict(center)
            if k == "momentum":
                c.update(optimizer="Momentum")
            c[k] = v
            if c["optimizer"] == "Momentum" and c.get("momentum") is None:
                c["momentum"] = 0.9                    # default coefficient when the optimiser factor switches to Momentum
            c = effective(c)
            key = tuple(c[kk] for kk in KEYS)
            if key in seen:
                continue
            seen.add(key)
            out.append((k, v, c, c == effective(center)))
    return out


def ofat(budget_s=None):
    center = json.load(open(OUT / "best_config.json"))["config"]
    rp, hp = OUT / "ofat_runs.csv", OUT / "ofat_hist.csv"
    done, t0 = _done_ids(rp), time.perf_counter()
    for k, v, c, is_center in ofat_configs(center):
        for seed in CONFIRM_SEEDS:
            rid = f"ofat_{k}_{v}_s{seed}"
            if rid in done:
                continue
            if not _time_left(t0, budget_s):
                print("time budget reached; re-run `ofat` to continue.")
                return
            row, hist = run_config(c, seed, "ofat", -1, rid)
            row["phase"] = f"ofat:{k}" + (":center" if is_center else "")
            _append(rp, hp, row, hist)
            print(f"{rid:34s} val F1 {row['final_val_macro_f1']:.3f} loss {row['final_val_loss']:.3f} {row['wall_s']:.1f}s diverged={row['diverged']}")
    print("ofat complete")


def status():
    for f in ("search_trials", "confirm_runs", "ofat_runs"):
        p = OUT / f"{f}.csv"
        print(f, len(pd.read_csv(p)) if p.exists() else 0)


if __name__ == "__main__" and sys.argv[0].endswith("dnn_tuning.py"):     # not when the source is embedded in notebook 04
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["search", "confirm", "ofat", "status"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--budget-s", type=float, default=None)
    a = ap.parse_args()
    {"search": lambda: search(a.n, a.budget_s), "confirm": lambda: confirm(a.k), "ofat": lambda: ofat(a.budget_s), "status": status}[a.cmd]()

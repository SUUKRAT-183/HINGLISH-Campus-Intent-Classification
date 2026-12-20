"""Stage 5, Task 7 report: summary tables and figures computed from the SAVED results in results/tuning/ (no training here).

Run from src/:  python tuning_report.py
Writes results/tuning/ofat_summary.csv, results/tuning/search_marginals.csv, results/tuning/search_summary.json and
results/figures/12_tuning_random_search.png, 13_tuning_ofat.png, 14_tuning_curves.png.
Pure pandas/numpy/matplotlib; imports nothing from the model code, so it cannot touch the test split.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schema import RESULTS

T = RESULTS / "tuning"
FIG = RESULTS / "figures"
KEYS = ["layers", "neurons", "lr", "batch_size", "epochs", "activation", "init", "optimizer", "momentum"]
COLLAPSE = 0.06       # val macro-F1 below this = the network predicts (almost) one class (majority-class baseline is 0.037)


def ofat_summary():
    """Per factor value: mean/std over the 3 seeds. The centre run is added to every factor; momentum 0.9 = the Momentum optimiser default."""
    o = pd.read_csv(T / "ofat_runs.csv")
    best = json.load(open(T / "best_config.json"))["config"]
    centre = o[o.phase.str.endswith(":center")]
    rows = []
    for f in KEYS:
        sub = o[o.phase == f"ofat:{f}"]
        if f == "momentum":                                   # 0.8 and 0.99 from this factor, 0.9 from optimizer=Momentum (default beta)
            sub = pd.concat([sub, o[(o.phase == "ofat:optimizer") & (o.optimizer == "Momentum")]])
            sub = sub.assign(value=sub.momentum)
        else:
            sub = pd.concat([sub, centre]).assign(value=lambda d: d[f])
        for v, g in sub.groupby("value"):
            rows.append(dict(factor=f, value=v, is_centre=(f != "momentum" and v == best[f]), n_runs=len(g),
                             val_f1_mean=g.final_val_macro_f1.mean(), val_f1_std=g.final_val_macro_f1.std(ddof=0),
                             val_loss_mean=g.final_val_loss.mean(), train_f1_mean=g.final_train_macro_f1.mean(),
                             best_val_loss_mean=g.best_val_loss.mean(), n_updates=g.n_updates.mean(), train_time_s_mean=g.train_time_s.mean(),
                             n_collapsed=int((g.final_val_macro_f1 < COLLAPSE).sum())))
    s = pd.DataFrame(rows)
    s.to_csv(T / "ofat_summary.csv", index=False)
    return s


def search_marginals():
    """Mean val macro-F1 of the 40 random-search trials grouped by one hyper-parameter value (CONFOUNDED: values co-vary, exploratory)."""
    t = pd.read_csv(T / "search_trials.csv")
    rows = [dict(factor=f, value=v, n_trials=len(g), val_f1_mean=g.final_val_macro_f1.mean(), val_f1_max=g.final_val_macro_f1.max(),
                 n_collapsed=int((g.final_val_macro_f1 < COLLAPSE).sum()))
            for f in KEYS if f != "momentum" for v, g in t.groupby(f)]
    m = t[t.optimizer == "Momentum"]
    rows += [dict(factor="momentum", value=v, n_trials=len(g), val_f1_mean=g.final_val_macro_f1.mean(), val_f1_max=g.final_val_macro_f1.max(),
                  n_collapsed=int((g.final_val_macro_f1 < COLLAPSE).sum())) for v, g in m.groupby("momentum")]
    s = pd.DataFrame(rows)
    s.to_csv(T / "search_marginals.csv", index=False)
    return s


def search_summary():
    t = pd.read_csv(T / "search_trials.csv")
    cfg = json.load(open(T / "search_config.json"))
    out = dict(n_trials=int(len(t)), n_possible_configs=cfg["n_possible_configs"], fraction_of_space=len(t) / cfg["n_possible_configs"],
               n_collapsed=int((t.final_val_macro_f1 < COLLAPSE).sum()), n_diverged_flag=int(t.diverged.sum()),
               val_f1_median=float(t.final_val_macro_f1.median()), val_f1_max=float(t.final_val_macro_f1.max()),
               total_train_s=float(t.train_time_s.sum()), total_wall_s=float(t.wall_s.sum()), train_seed=sorted(t.train_seed.unique().tolist()),
               n_trials_val_f1_ge_0_75=int((t.final_val_macro_f1 >= 0.75).sum()))
    json.dump(out, open(T / "search_summary.json", "w"), indent=2)
    return out


COL = {"Mini-Batch GD": "tab:blue", "Momentum": "tab:orange", "RMSProp": "tab:green", "Adam": "tab:red"}


def fig_search(t, marg):
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.15], hspace=0.42)
    ax = fig.add_subplot(gs[0])
    ax.scatter(t.trial, t.final_val_macro_f1, c=[COL[o] for o in t.optimizer], s=45, zorder=3)
    ax.plot(t.trial, t.final_val_macro_f1.cummax(), color="k", lw=1.2, label="best so far")
    for o, c in COL.items():
        ax.scatter([], [], c=c, label=o)
    ax.axhline(0.037, color="grey", ls=":", lw=1); ax.text(39.5, 0.05, "majority-class F1 0.037", ha="right", fontsize=8, color="grey")
    ax.set(xlabel="trial index", ylabel="final-epoch val macro-F1", title="Random search: 40 distinct configurations (seed 42, validation only)")
    ax.legend(ncol=5, fontsize=8, loc="center", bbox_to_anchor=(0.5, 0.33))
    sub = gs[1].subgridspec(1, 8, wspace=0.45)
    for i, f in enumerate(["layers", "neurons", "lr", "batch_size", "epochs", "activation", "init", "optimizer"]):
        a = fig.add_subplot(sub[i]); g = marg[marg.factor == f]
        a.bar(range(len(g)), g.val_f1_mean, color="tab:blue", alpha=0.7)
        a.set_xticks(range(len(g))); a.set_xticklabels([str(v).replace("Mini-Batch GD", "MBGD").replace("leaky_relu", "lrelu") for v in g.value], rotation=60, fontsize=7)
        a.set_title(f, fontsize=9); a.set_ylim(0, 0.8)
        for k, (_, r) in enumerate(g.iterrows()):
            a.text(k, 0.01, f"n={int(r.n_trials)}", ha="center", fontsize=6, rotation=90, color="white")
        if i == 0:
            a.set_ylabel("mean val macro-F1 of trials\n(confounded, exploratory)")
    fig.savefig(FIG / "12_tuning_random_search.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_ofat(s):
    fig, axs = plt.subplots(3, 3, figsize=(13, 10)); o = pd.read_csv(T / "ofat_runs.csv")
    for a, f in zip(axs.ravel(), KEYS):
        g = s[s.factor == f].reset_index(drop=True)
        a.errorbar(range(len(g)), g.val_f1_mean, yerr=g.val_f1_std, fmt="o-", capsize=4, color="tab:blue")
        for k, r in g.iterrows():
            if r.is_centre:
                a.plot(k, r.val_f1_mean, "o", ms=13, mfc="none", mec="k")
            a.text(k, 0.02, f"{int(r.n_collapsed)}/{int(r.n_runs)} collapsed" if r.n_collapsed else "", ha="center", fontsize=7, color="tab:red")
        a.set_xticks(range(len(g))); a.set_xticklabels([str(v).replace("Mini-Batch GD", "MBGD") for v in g.value], fontsize=8)
        a.set_title(f + (" (Momentum optimiser)" if f == "momentum" else ""), fontsize=10); a.set_ylim(0, 0.85); a.axhline(0.037, color="grey", ls=":", lw=1)
        a.set_ylabel("val macro-F1 (mean ± std, 3 seeds)", fontsize=8)
    fig.suptitle("One-factor-at-a-time around the confirmed best configuration (circled = centre)", y=0.995)
    fig.tight_layout(); fig.savefig(FIG / "13_tuning_ofat.png", dpi=150); plt.close(fig)


def fig_curves():
    o, h = pd.read_csv(T / "ofat_runs.csv"), pd.read_csv(T / "ofat_hist.csv")
    cen = o[o.phase.str.endswith(":center")]
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.5), sharex="col")
    for j, (f, title) in enumerate([("activation", "activation function"), ("lr", "learning rate"), ("batch_size", "batch size")]):
        runs = pd.concat([o[(o.phase == f"ofat:{f}")], cen])
        runs = runs[runs.train_seed == 42].drop_duplicates("run_id")
        for _, r in runs.sort_values(f).iterrows():
            hh = h[h.run_id == r.run_id]
            lab = str(r[f]) + (" (centre)" if r.phase.endswith(":center") else "")
            axs[0, j].plot(hh.epoch, hh.val_loss, label=lab); axs[1, j].plot(hh.epoch, hh.val_macro_f1, label=lab)
        axs[0, j].set_title(f"validation curves by {title} (seed 42)"); axs[0, j].set_ylabel("val loss"); axs[1, j].set_ylabel("val macro-F1"); axs[1, j].set_xlabel("epoch")
        axs[0, j].set_ylim(0, 3); axs[0, j].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "14_tuning_curves.png", dpi=150); plt.close(fig)


def main():
    t = pd.read_csv(T / "search_trials.csv")
    s, m, ss = ofat_summary(), search_marginals(), search_summary()
    fig_search(t, m); fig_ofat(s); fig_curves()
    print(json.dumps(ss, indent=1)); print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

"""Stage 5, Task 8 report: tables and figures computed from the SAVED results in results/regularization/ (no training here).

Run from src/:  python reg_report.py
Writes results/regularization/reg_summary.csv, reg_paired.csv, reg_bootstrap.csv, reg_findings.json and
results/figures/15_reg_learning_curves.png, 16_reg_strength_sweeps.png, 17_reg_before_after.png, 18_reg_time.png.
Pure pandas/numpy/matplotlib; imports nothing from the model code, so it cannot touch the test split.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schema import RESULTS

R = RESULTS / "regularization"
FIG = RESULTS / "figures"
N_CLASSES = 7
BOOT = 4000
RNG_SEED = 2025
FAMILIES = ["baseline", "underfit_ref", "l2", "l1", "dropout", "early_stopping", "combined"]
HEAD = ["baseline", "l2", "l1", "dropout", "early_stopping", "combined"]      # headline keys, same as reg_experiments.headline_configs()
NOISE = 0.04          # |difference in val macro-F1| below this is not interpreted (val CI about +-0.06, 601 rows / 168 seeds)
COL = dict(baseline="#444444", underfit_ref="#999999", l2="#1f77b4", l1="#ff7f0e", dropout="#2ca02c", early_stopping="#d62728", combined="#9467bd")


# ---------------------------------------------------------------- tables
def load():
    return pd.read_csv(R / "reg_runs.csv"), pd.read_csv(R / "reg_hist.csv")


def summary(r):
    """One row per (family, setting): mean/std over the seeds (ddof=0) of the final metrics, plus differences from the baseline mean."""
    agg = {"n_seeds": ("seed", "nunique")}
    for c in ["final_train_loss", "final_val_loss", "final_train_macro_f1", "final_val_macro_f1", "final_val_clean_macro_f1", "gen_gap_loss", "gen_gap_f1",
              "epochs_run", "n_updates", "train_time_s", "w_l1_norm", "w_l2_norm", "w_frac_abs_lt_1e-3"]:
        agg[c + "_mean"] = (c, "mean")
        if c in ("final_val_loss", "final_val_macro_f1", "final_train_macro_f1", "train_time_s"):
            agg[c + "_std"] = (c, lambda x: float(np.std(x, ddof=0)))
    s = r.groupby(["family", "setting"], sort=False).agg(**agg).reset_index()
    base = s[s.family == "baseline"].iloc[0]
    s["d_val_loss_vs_base"] = s.final_val_loss_mean - base.final_val_loss_mean
    s["d_val_f1_vs_base"] = s.final_val_macro_f1_mean - base.final_val_macro_f1_mean
    s["d_gap_f1_vs_base"] = s.gen_gap_f1_mean - base.gen_gap_f1_mean
    s["order"] = s.family.map({f: i for i, f in enumerate(FAMILIES)})
    return s.sort_values(["order"], kind="mergesort").drop(columns="order").reset_index(drop=True)


def paired(r):
    """Per-seed paired differences vs the baseline run of the SAME seed (same init, same batch order). Only measures training-seed effects."""
    b = r[r.family == "baseline"].set_index("seed")
    rows = []
    for (fam, st), g in r[r.family != "baseline"].groupby(["family", "setting"], sort=False):
        g = g.set_index("seed")
        dl = (g.final_val_loss - b.final_val_loss.reindex(g.index)).to_numpy()
        df = (g.final_val_macro_f1 - b.final_val_macro_f1.reindex(g.index)).to_numpy()
        dg = (g.gen_gap_f1 - b.gen_gap_f1.reindex(g.index)).to_numpy()
        rows.append(dict(family=fam, setting=st, n_seeds=len(g), d_val_loss_mean=dl.mean(), d_val_loss_min=dl.min(), d_val_loss_max=dl.max(),
                         d_val_f1_mean=df.mean(), d_val_f1_min=df.min(), d_val_f1_max=df.max(), d_val_f1_all_seeds_positive=bool((df > 0).all()),
                         d_val_f1_all_seeds_negative=bool((df < 0).all()), d_gap_f1_mean=dg.mean()))
    return pd.DataFrame(rows)


def _counts(y, p, groups):
    """Per-group, per-class (tp, fp, fn) counts -> array (n_groups, 3, C); resampling groups = summing rows with integer weights."""
    ug, gi = np.unique(groups, return_inverse=True)
    out = np.zeros((len(ug), 3, N_CLASSES))
    for c in range(N_CLASSES):
        np.add.at(out[:, 0, c], gi, ((p == c) & (y == c)))
        np.add.at(out[:, 1, c], gi, ((p == c) & (y != c)))
        np.add.at(out[:, 2, c], gi, ((p != c) & (y == c)))
    return out


def _macro_f1_from_counts(w, G):
    """w: (B, n_groups) resample weights; G: (n_groups, 3, C). Returns (B,) macro-F1, same definition as dnn.macro_f1 (0 if a class has no support/predictions)."""
    t = np.einsum("bg,gkc->bkc", w, G)
    tp, fp, fn = t[:, 0], t[:, 1], t[:, 2]
    d = 2 * tp + fp + fn
    return np.where(d == 0, 0.0, 2 * tp / np.where(d == 0, 1, d)).mean(axis=1)


def macro_f1_from_preds(y, p):
    G = _counts(np.asarray(y), np.asarray(p), np.zeros(len(y), dtype=int))
    return float(_macro_f1_from_counts(np.ones((1, 1)), G)[0])


def bootstrap(vp, n_boot=BOOT, seed=RNG_SEED):
    """Paired grouped bootstrap on the validation set: resample seed_id groups (a seed and its variants stay together), recompute each
    config's macro-F1 averaged over the 3 training seeds, and take the difference to the baseline on the SAME resample."""
    ug = np.unique(vp.seed_id)
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)) for _ in range(n_boot)]).astype(float)
    per = {}
    for key, g in vp.groupby("config"):
        f = []
        for sd, h in g.groupby("seed"):
            h = h.sort_values("row")
            order = {u: i for i, u in enumerate(ug)}
            G = _counts(h.y_true.to_numpy(), h.y_pred.to_numpy(), h.seed_id.map(order).to_numpy())
            f.append(_macro_f1_from_counts(w, G))
        per[key] = np.mean(f, axis=0)
    rows = []
    for key in HEAD:
        d = per[key] - per["baseline"]
        pt = np.mean([macro_f1_from_preds(h.sort_values("row").y_true, h.sort_values("row").y_pred) for _, h in vp[vp.config == key].groupby("seed")])
        rows.append(dict(config=key, val_macro_f1_mean_over_seeds=pt, ci95_lo=np.percentile(per[key], 2.5), ci95_hi=np.percentile(per[key], 97.5),
                         diff_vs_baseline=pt - np.mean([macro_f1_from_preds(h.sort_values("row").y_true, h.sort_values("row").y_pred)
                                                        for _, h in vp[vp.config == "baseline"].groupby("seed")]),
                         diff_ci95_lo=np.percentile(d, 2.5), diff_ci95_hi=np.percentile(d, 97.5), n_boot=n_boot, n_groups=len(ug),
                         ci_excludes_zero=bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)))
    return pd.DataFrame(rows)


def findings(r, s, p, bt):
    """Machine-readable facts the notebook and docs quote; every number comes from the saved results."""
    g = lambda fam, col: s[s.family == fam].set_index("setting")[col]
    b = s[s.family == "baseline"].iloc[0]
    h = pd.read_csv(R / "reg_hist.csv")
    bh = h[h.run_id.str.startswith("baseline_none")].groupby("epoch").agg(tl=("train_loss", "mean"), vl=("val_loss", "mean"), vf=("val_macro_f1", "mean"))
    sel = json.load(open(R / "reg_selected.json"))["selected"]
    out = dict(
        baseline=dict(final_val_loss=b.final_val_loss_mean, final_val_f1=b.final_val_macro_f1_mean, final_train_f1=b.final_train_macro_f1_mean,
                      gap_f1=b.gen_gap_f1_mean, min_mean_val_loss=float(bh.vl.min()), epoch_of_min_mean_val_loss=int(bh.vl.idxmin()),
                      val_loss_at_epoch_50=float(bh.vl.iloc[-1]), train_loss_at_epoch_50=float(bh.tl.iloc[-1]), max_mean_val_f1=float(bh.vf.max()),
                      epoch_of_max_mean_val_f1=int(bh.vf.idxmax())),
        selected=sel,
        paired_all_seeds_improve_f1=p[p.d_val_f1_all_seeds_positive].apply(lambda x: f"{x.family}:{x.setting}", axis=1).tolist(),
        paired_all_seeds_hurt_f1=p[p.d_val_f1_all_seeds_negative].apply(lambda x: f"{x.family}:{x.setting}", axis=1).tolist(),
        bootstrap_ci_excludes_zero=bt[bt.ci_excludes_zero & (bt.config != "baseline")].config.tolist(),
        early_stopping_patiences_identical=bool(r[r.family == "early_stopping"].groupby("seed").final_val_loss.nunique().eq(1).all()),
        n_runs=int(len(r)), n_diverged=int(r.diverged.sum()), noise_threshold_f1=NOISE, uses_test_split=False)
    json.dump(out, open(R / "reg_findings.json", "w"), indent=2, default=float)
    return out


# ---------------------------------------------------------------- figures
def _curve(h, prefix, col):
    g = h[h.run_id.str.startswith(prefix)]
    a = g.pivot(index="epoch", columns="run_id", values=col)
    return a.index.to_numpy(), a.mean(axis=1).to_numpy(), a.min(axis=1).to_numpy(), a.max(axis=1).to_numpy(), a.count(axis=1).to_numpy()


def fig_curves(r, h):
    sel = json.load(open(R / "reg_selected.json"))["selected"]
    comb = r[r.family == "combined"].setting.iloc[0]
    panels = [("underfit_ref", "hidden=(2,)", "Underfitting reference: hidden = (2,)"), ("baseline", "none", "Baseline 2000-64-32-7, no regularisation"),
              ("l2", sel["l2"]["setting"], f"L2: {sel['l2']['setting']}"), ("l1", sel["l1"]["setting"], f"L1: {sel['l1']['setting']}"),
              ("dropout", sel["dropout"]["setting"], f"Dropout: {sel['dropout']['setting']}"),
              ("early_stopping", sel["early_stopping"]["setting"], f"Early stopping: {sel['early_stopping']['setting']}"), ("combined", comb, f"Combined: {comb}")]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.5), sharey=True)
    ax = ax.ravel()
    for a, (fam, st, title) in zip(ax, panels):
        pref = f"{fam}_{st}_s"
        for col, ls, lab in (("train_loss", "-", "train"), ("val_loss", "--", "validation")):
            x, m, lo, hi, n = _curve(h, pref, col)
            a.plot(x, m, ls, color=COL[fam], lw=2, label=lab)
            a.fill_between(x, lo, hi, color=COL[fam], alpha=0.12)
        rr = r[(r.family == fam) & (r.setting == st)]
        if fam in ("early_stopping", "combined"):
            a.axvline(rr.best_epoch.mean(), color="k", lw=1, ls=":", label=f"restored epoch (mean {rr.best_epoch.mean():.1f})")
        a.set_title(f"{title}\nfinal val F1 {rr.final_val_macro_f1.mean():.3f} | train F1 {rr.final_train_macro_f1.mean():.3f}", fontsize=9)
        a.set_xlabel("epoch"); a.set_xlim(0, 50); a.set_ylim(0, 1.9); a.grid(alpha=0.25); a.legend(fontsize=8)
    ax[0].set_ylabel("cross-entropy (data term, eval mode)"); ax[4].set_ylabel("cross-entropy (data term, eval mode)")
    ax[7].axis("off")
    ax[7].text(0, 0.5, "Lines: mean over seeds 42/43/44;\nband = min..max over seeds.\nTrain loss is measured in eval mode\n(no dropout) after each epoch.\nIdentical Adam lr 0.001, batch 32,\nsame init and batch order per seed.", fontsize=9, va="center")
    fig.suptitle("Fig. 15 - Learning curves: underfitting reference, overfitting baseline and each regularisation technique (validation data)", y=1.0)
    fig.tight_layout(); fig.savefig(FIG / "15_reg_learning_curves.png", dpi=140, bbox_inches="tight"); plt.close(fig)


def fig_sweeps(r, s):
    b = s[s.family == "baseline"].iloc[0]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7), sharey="row")
    for j, (fam, lab) in enumerate([("l2", "L2 lambda"), ("l1", "L1 lambda"), ("dropout", "dropout rate p"), ("early_stopping", "patience (epochs)")]):
        g = s[s.family == fam].copy()
        g["x"] = g.setting.str.split("=").str[1].astype(float)
        g = g.sort_values("x")
        a = ax[0, j]
        a.errorbar(g.x, g.final_val_loss_mean, g.final_val_loss_std, color=COL[fam], marker="o", capsize=3)
        a.axhline(b.final_val_loss_mean, color="k", ls="--", lw=1, label="baseline")
        a.set_title(fam.replace("_", " ")); a.grid(alpha=0.25)
        a = ax[1, j]
        a.errorbar(g.x, g.final_val_macro_f1_mean, g.final_val_macro_f1_std, color=COL[fam], marker="o", capsize=3, label="validation")
        a.errorbar(g.x, g.final_train_macro_f1_mean, g.final_train_macro_f1_std, color=COL[fam], marker="s", ls=":", capsize=3, alpha=0.7, label="train")
        a.axhline(b.final_val_macro_f1_mean, color="k", ls="--", lw=1, label="baseline val")
        a.axhline(b.final_train_macro_f1_mean, color="k", ls=":", lw=1, label="baseline train")
        a.set_xlabel(lab)
        if fam != "dropout" and fam != "early_stopping":
            a.set_xscale("log"); ax[0, j].set_xscale("log")
        a.grid(alpha=0.25)
        if j == 0:
            a.legend(fontsize=8)
    ax[0, 0].set_ylabel("final validation loss"); ax[1, 0].set_ylabel("macro-F1")
    fig.suptitle("Fig. 16 - Strength sweeps (mean +- std over 3 seeds; early-stopping patiences give identical results; dashed = baseline)", y=1.0)
    fig.tight_layout(); fig.savefig(FIG / "16_reg_strength_sweeps.png", dpi=140, bbox_inches="tight"); plt.close(fig)


def fig_before_after(r, bt):
    labs = dict(baseline="Baseline\n(before)", l2="L2", l1="L1", dropout="Dropout", early_stopping="Early\nstopping", combined="Combined")
    sel = json.load(open(R / "reg_selected.json"))["selected"]
    key = {k: (k, sel[k]["setting"]) for k in ("l2", "l1", "dropout", "early_stopping")}
    key["baseline"] = ("baseline", "none")
    key["combined"] = ("combined", r[r.family == "combined"].setting.iloc[0])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for i, k in enumerate(HEAD):
        g = r[(r.family == key[k][0]) & (r.setting == key[k][1])].sort_values("seed")
        for a, col in zip(ax, ["final_val_macro_f1", "final_val_loss", "gen_gap_f1"]):
            a.bar(i, g[col].mean(), color=COL[k], alpha=0.75)
            a.scatter(np.full(len(g), i), g[col], color="k", s=14, zorder=3)
    b = bt.set_index("config")
    for i, k in enumerate(HEAD):
        ax[0].plot([i, i], [b.loc[k, "ci95_lo"], b.loc[k, "ci95_hi"]], color="0.35", lw=1.2, zorder=2)
    ax[0].set_ylim(0.6, 0.86); ax[0].set_title("val macro-F1 (bars: mean of 3 seeds, dots: seeds,\ngrey line: 95% grouped-bootstrap CI over val groups)", fontsize=9)
    ax[1].set_title("final validation loss"); ax[2].set_title("generalisation gap = train macro-F1 - val macro-F1")
    for a in ax:
        a.set_xticks(range(len(HEAD))); a.set_xticklabels([labs[k] for k in HEAD], fontsize=9); a.grid(alpha=0.25, axis="y")
    fig.suptitle("Fig. 17 - Before vs after regularisation (selected strength per technique; selection and early-stopping epoch use validation data, so optimistic)", y=1.03, fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "17_reg_before_after.png", dpi=140, bbox_inches="tight"); plt.close(fig)


def fig_time(r):
    sel = json.load(open(R / "reg_selected.json"))["selected"]
    key = {"baseline": ("baseline", "none"), "l2": ("l2", sel["l2"]["setting"]), "l1": ("l1", sel["l1"]["setting"]), "dropout": ("dropout", sel["dropout"]["setting"]),
           "early_stopping": ("early_stopping", sel["early_stopping"]["setting"]), "combined": ("combined", r[r.family == "combined"].setting.iloc[0])}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for i, k in enumerate(HEAD):
        g = r[(r.family == key[k][0]) & (r.setting == key[k][1])]
        for a, col in zip(ax, ["train_time_s", "n_updates", "ms_per_update"]):
            a.bar(i, g[col].mean(), yerr=g[col].std(ddof=0), color=COL[k], alpha=0.75, capsize=3)
    for a, t in zip(ax, ["training time (s, mean +- std of 3 seeds)", "parameter updates", "ms per update"]):
        a.set_title(t); a.set_xticks(range(len(HEAD))); a.set_xticklabels(HEAD, rotation=25, fontsize=8); a.grid(alpha=0.25, axis="y")
    fig.suptitle("Fig. 18 - Cost of regularisation (single-CPU wall-clock, float32; early stopping and combined train for fewer epochs)", y=1.03, fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "18_reg_time.png", dpi=140, bbox_inches="tight"); plt.close(fig)


def main():
    r, h = load()
    s, p = summary(r), paired(r)
    vp = pd.read_csv(R / "val_preds.csv")
    bt = bootstrap(vp)
    s.to_csv(R / "reg_summary.csv", index=False); p.to_csv(R / "reg_paired.csv", index=False); bt.to_csv(R / "reg_bootstrap.csv", index=False)
    out = findings(r, s, p, bt)
    fig_curves(r, h); fig_sweeps(r, s); fig_before_after(r, bt); fig_time(r)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(s[["family", "setting", "final_val_loss_mean", "final_val_macro_f1_mean", "final_train_macro_f1_mean", "gen_gap_f1_mean", "epochs_run_mean"]].round(4).to_string())
    print(bt.round(4).to_string())
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

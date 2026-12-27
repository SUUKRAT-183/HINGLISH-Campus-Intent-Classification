# %% [markdown]
# # Notebook 03: scratch DNN (Task 5) and optimiser comparison (Task 6)
# **Scope of this notebook (Stage 4).** (1) The complete NumPy-only implementation is defined *in this notebook* (Part A optimisers, Part B network); the cells are byte-identical to `src/optimizers.py` and `src/dnn.py` (a pytest checks this) and those two files import only `numpy` and the standard library (a second pytest scans their imports and fails on TensorFlow, Keras, PyTorch, JAX, autograd, sklearn or `MLPClassifier`). (2) Correctness checks: numerical gradient check and optimiser unit tests. (3) A controlled comparison of six optimisers: same architecture, same initial weights, same shuffling seeds, same partitions.
# Stage 5 (hyper-parameter search, L1/L2/dropout/early-stopping experiments) and Stage 6 (test evaluation) come later. **The test split is not used here**: `dnn_experiments.load_xy()` only builds train and validation matrices.
# Caveats that apply to everything below: the data is synthetic (LLM-drafted seeds + program-generated variants) and the labels are drafting labels (166 of 1,133 seeds human-reviewed, the rest checked against the annotation guide); the validation set has 601 rows (168 seeds), so macro-F1 carries a 95% CI of about +-0.06 (Stage 3); small gaps are noise.

# %% [include] ../src/optimizers.py

# %% [include] ../src/dnn.py

# %% [markdown]
# ## 1. Correctness checks
# ### 1.1 Banned-import scan (same scanner as `tests/test_dnn.py`)

# %%
import sys, json, platform, time, hashlib, ast
sys.path.insert(0, "../src"); sys.path.insert(0, "../tests")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import test_dnn as T
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})
for f in ("dnn.py", "optimizers.py"):
    src = open(f"../src/{f}", encoding="utf-8").read()
    mods = sorted({(n.module or "").split(".")[0] if isinstance(n, ast.ImportFrom) else a.name.split(".")[0]
                   for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in (n.names if isinstance(n, ast.Import) else [None])})
    print(f"{f}: imports = {mods}; banned/non-stdlib findings = {T.scan_imports(src)}")
print("scanner self-test, flags all of:", all(T.scan_imports(s) for s in ["import torch", "import tensorflow.keras", "from jax import grad", "import autograd.numpy", "from sklearn.neural_network import MLPClassifier"]))

# %% [markdown]
# ### 1.2 Numerical gradient check (float64, tiny network 6-5-4-3, 8 samples)
# Relative error `||g_num - g_ana|| / (||g_num|| + ||g_ana||)` over all 74 parameters, central differences with h = 1e-5. Rows marked `+reg` add L1 = 0.01, L2 = 0.02 and a fixed inverted-dropout mask (rate 0.3). Biases are set to small non-zero random values first: with zero biases a ReLU unit whose input is all zero (e.g. all upstream units dropped) sits exactly on the kink z = 0, where the numerical derivative is not defined. (My first run without this showed relative errors of about 0.3 for ReLU/Leaky ReLU for exactly that reason; sigmoid/tanh were already about 1e-7 to 1e-10.)

# %%
rng = np.random.default_rng(0)
Xg, yg = rng.standard_normal((8, 6)), rng.integers(0, 3, 8)
rows = []
for act in ("sigmoid", "tanh", "relu", "leaky_relu"):
    for init in ("random", "xavier", "he"):
        for reg in (False, True):
            net = DNN(6, 3, (5, 4), act, init, l1=0.01 if reg else 0, l2=0.02 if reg else 0, dropout=0.3 if reg else 0, seed=1, dtype=np.float64)
            for b in net.b:
                b[...] = rng.normal(0, 0.1, b.shape)
            masks = net.sample_masks(8, np.random.default_rng(5)) if reg else None
            res = gradient_check(net, Xg, yg, masks=masks, train=reg)
            rows.append(dict(activation=act, init=init, setting="+reg (L1, L2, dropout mask)" if reg else "plain", n_params=net.n_params(),
                             max_rel_err=max(r[1] for r in res), max_abs_diff=max(r[2] for r in res)))
GC = pd.DataFrame(rows)
GC.to_csv("../results/dnn/gradcheck.csv", index=False)
print(GC.assign(max_rel_err=GC.max_rel_err.map("{:.1e}".format), max_abs_diff=GC.max_abs_diff.map("{:.1e}".format)).to_string(index=False))
print("\nworst relative error over all", len(GC), "checks: %.2e  (pass threshold 1e-5)" % GC.max_rel_err.max())

# %% [markdown]
# ### 1.3 Optimiser unit tests (hand-computed steps, update counts, quadratic bowl)

# %%
def one_step(opt, p0, g):
    q = [np.array(p0, dtype=np.float64)]; opt.init(q); opt.step(q, [np.array(g, dtype=np.float64)]); return q[0], opt, q
checks = {}
checks["Batch GD / SGD / Mini-Batch GD: w - lr*g"] = all(np.allclose(one_step(c(0.1), [1.0, 2.0], [0.5, -1.0])[0], [0.95, 2.1]) for c in (BatchGD, SGD, MiniBatchGD))
_, o, q = one_step(Momentum(0.1, 0.9), [1.0], [1.0]); o.step(q, [np.array([1.0])])
checks["Momentum, two steps (v=-0.1, then -0.19)"] = np.allclose(q[0], 1.0 - 0.1 - 0.19)
w, *_ = one_step(RMSProp(0.01, 0.9, 1e-8), [1.0], [2.0])
checks["RMSProp, first step"] = np.allclose(w, 1.0 - 0.01 * 2.0 / (np.sqrt(0.4) + 1e-8))
w, *_ = one_step(Adam(0.01), [1.0, 1.0], [3.0, -0.001])
checks["Adam, bias-corrected first step = lr*sign(g)"] = np.allclose(w, [0.99, 1.01], atol=1e-6)
checks["batch sizes: BGD=n, SGD=1, MBGD=32 (n=2809)"] = (BatchGD(.1).batch_size(2809), SGD(.1).batch_size(2809), MiniBatchGD(.1, 32).batch_size(2809)) == (2809, 1, 32)
for k, v in checks.items():
    print(("PASS " if v else "FAIL ") + k)
A = np.diag([1.0, 4.0]); quad = []
for name, lr in [("Batch GD", .1), ("SGD", .05), ("Mini-Batch GD", .1), ("Momentum", .05), ("RMSProp", .05), ("Adam", .1)]:
    w = [np.array([3.0, -2.0])]; opt = make_optimizer(name, lr); opt.init(w); f0 = 0.5 * w[0] @ A @ w[0]
    for _ in range(400):
        opt.step(w, [A @ w[0]])
    quad.append(dict(optimizer=name, lr=lr, updates=opt.n_updates, f_start=f0, f_end=0.5 * w[0] @ A @ w[0]))
print(pd.DataFrame(quad).round(6).to_string(index=False))
print("\nfull pytest suite for this stage: tests/test_dnn.py (run `python -m pytest tests -q`).")

# %% [markdown]
# ### 1.4 The code in this notebook is the code in `src/` (identical weights, identical training)
# The experiments below were run by `src/dnn_experiments.py`, which imports the modules. To show that the cells above behave identically, train the same small network with the notebook-defined classes and with the imported modules and compare a hash of the final weights.

# %%
import dnn as dnn_mod, optimizers as opt_mod
import dnn_experiments as E
from schema import LABELS
d = E.load_xy()
print("train", d["Xtr"].shape, d["Xtr"].dtype, "| val", d["Xva"].shape, "| labels", LABELS, "| class counts train", np.bincount(d["ytr"]).tolist())
def tiny(DNN_cls, fit_fn, Adam_cls):
    net = DNN_cls(2000, 7, (64, 32), "relu", "he", seed=42)
    H = fit_fn(net, d["Xtr"], d["ytr"], d["Xva"], d["yva"], Adam_cls(0.001, batch_size=32), 3, seed=42)
    return net.param_hash(), H
(h1, H1), (h2, H2) = tiny(DNN, fit, Adam), tiny(dnn_mod.DNN, dnn_mod.fit, opt_mod.Adam)
print("notebook-defined classes :", h1, "| val loss per epoch", np.round(H1["val_loss"], 4))
print("imported src modules      :", h2, "| val loss per epoch", np.round(H2["val_loss"], 4))
print("identical:", h1 == h2)

# %% [markdown]
# ## 2. Experimental design (Task 6)
# * **Network** (same for every optimiser): 2000 -> 64 -> 32 -> 7, ReLU hidden units, He initialisation, softmax + categorical cross-entropy; 130,375 parameters. Input = TF-IDF char_wb 2-5 grams, Chi2 top-2000 columns (vectoriser and selector fitted on the **train split only**, Stage 2 decision; dense float32, 21.4 MB).
# * **Same partitions**: 2,809 train / 601 val rows (grouped by `seed_id`, stratified by label, seed 42). No regularisation in this stage (L1 = L2 = dropout = 0, no early stopping), so the fixed-budget curves show raw optimiser behaviour including overfitting.
# * **Same initial weights**: `DNN(seed=s)` is created once per (seed, optimiser) and the SHA-256 prefix of the initial weights is stored in every result row; the check below shows that all six optimisers started from the same weights for each seed. The shuffle order is also seeded (`fit(seed=s)`), so optimisers with equal batch size see identical batches.
# * **Compute budget**: 50 epochs for every optimiser (smallest epoch value of the PDF grid). Hence the number of updates differs by design: Batch GD 50, Mini-Batch GD / Momentum / RMSProp / Adam 4,400 (88 batches of 32 x 50), SGD 140,450 (2,809 x 50). A supplementary run gives Batch GD the same 4,400 updates as the mini-batch methods.
# * **Learning rate**: swept over the PDF grid {0.1, 0.01, 0.001, 0.0001} separately for each optimiser (seed 42, validation only); the selection rule is the **lowest validation loss reached at any epoch**. The selected value is then re-run with seeds 42, 43, 44 (seed 42 is the same deterministic run as in the sweep). Momentum coefficient 0.9; RMSProp rho 0.9; Adam beta1 0.9, beta2 0.999; eps 1e-8; batch size 32 for the four mini-batch-type methods.
# * **Timing**: `train_s` = only the update loop (perf_counter); monitoring forward passes are separate (`eval_s`). Single runs on 1 shared CPU core, float32; compare orders of magnitude, not small differences.
# * **Metrics**: per epoch train/val loss (cross-entropy only, eval mode) and accuracy, val macro-F1. Convergence = epochs / updates / seconds to the first epoch with train loss <= 0.5 and to val macro-F1 >= 0.70; stability = number of epochs where train loss increased, largest single-epoch increase, std of val macro-F1 over the last 10 epochs.

# %%
cfg = {k: v for k, v in E.CFG.items()}
print(json.dumps(cfg, default=str, indent=1))
M = pd.concat([pd.read_csv(f"../results/dnn/main_{E.slug(n)}.csv") for n in E.OPT_NAMES])
init_check = M.groupby("seed").init_hash.nunique()
print("\ndistinct initial-weight hashes per seed across the six optimisers (must all be 1):", init_check.to_dict())
print("initial weights:", M.groupby("seed").init_hash.first().to_dict(), "| parameters:", int(M.n_params.iloc[0]))
print("environment:", M.env.iloc[0])

# %% [markdown]
# ## 3. Learning-rate sweep (validation only, seed 42, 50 epochs)

# %%
S = pd.concat([pd.read_csv(f"../results/dnn/sweep_{E.slug(n)}.csv") for n in E.OPT_NAMES])
SH = pd.concat([pd.read_csv(f"../results/dnn/sweep_hist_{E.slug(n)}.csv") for n in E.OPT_NAMES])
tab = S.pivot(index="optimizer", columns="lr", values="best_val_loss").loc[E.OPT_NAMES]
tab_f1 = S.pivot(index="optimizer", columns="lr", values="final_val_macro_f1").loc[E.OPT_NAMES]
sel = {n: E.select_lr(n) for n in E.OPT_NAMES}
print("best validation loss over 50 epochs (rows: optimiser, columns: lr)\n", tab.round(3).to_string())
print("\nfinal-epoch (epoch 50) val macro-F1\n", tab_f1.round(3).to_string())
print("\nselected lr (lowest best-epoch val loss):", sel)
print("ln(7) = %.3f is the loss of a uniform prediction" % np.log(7))
S[["optimizer", "lr", "batch_size", "epochs_run", "n_updates", "train_time_s", "best_val_loss", "best_val_loss_epoch", "final_val_loss", "final_val_macro_f1", "best_val_macro_f1", "diverged"]].round(4).to_csv("../results/dnn/lr_sweep_summary.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for n in E.OPT_NAMES:
    s = S[S.optimizer == n].sort_values("lr")
    axes[0].plot(s.lr, s.best_val_loss, "o-", label=n); axes[1].plot(s.lr, s.final_val_macro_f1, "o-", label=n)
for a, t in zip(axes, ["best validation loss within 50 epochs (lower is better)", "final-epoch val macro-F1 (higher is better)"]):
    a.set_xscale("log"); a.set_xlabel("learning rate"); a.set_title(t, fontsize=10)
axes[0].axhline(np.log(7), ls=":", c="grey"); axes[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig("../results/figures/09_dnn_lr_sweep.png", dpi=150); plt.show()

# %% [markdown]
# ## 4. Main comparison: selected lr, seeds 42/43/44 (mean +- std over seeds)
# Std over three seeds only measures initialisation/shuffling noise, not the validation-set sampling noise (CI about +-0.06 for macro-F1), so gaps of a few points are within noise.

# %%
MH = pd.concat([pd.read_csv(f"../results/dnn/main_hist_{E.slug(n)}.csv") for n in E.OPT_NAMES])
MH["optimizer"] = MH.run_id.str.rsplit("_lr", n=1).str[0].map({E.slug(n): n for n in E.OPT_NAMES})
MH["seed"] = MH.run_id.str.rsplit("_s", n=1).str[1].astype(int)
cols = ["lr", "batch_size", "epochs_run", "n_updates", "train_time_s", "ms_per_update", "final_train_loss", "final_val_loss", "final_val_acc",
        "final_val_macro_f1", "final_val_clean_macro_f1", "best_val_loss", "best_val_loss_epoch", "best_val_macro_f1",
        "epochs_to_trainloss", "updates_to_trainloss", "epochs_to_valf1", "updates_to_valf1", "seconds_to_valf1",
        "train_loss_increase_epochs", "max_train_loss_jump", "val_f1_std_last10"]
agg = M.groupby("optimizer")[cols].agg(["mean", "std"]).loc[E.OPT_NAMES]
flat = pd.DataFrame({c: [f"{agg[c]['mean'][n]:.4g}" if c in ("lr", "batch_size", "epochs_run", "n_updates") else
                         ("n/a (never reached)" if np.isnan(agg[c]['mean'][n]) else f"{agg[c]['mean'][n]:.3f} +- {agg[c]['std'][n]:.3f}") for n in E.OPT_NAMES] for c in cols}, index=E.OPT_NAMES)
print(flat.T.to_string())
agg.round(4).to_csv("../results/dnn/main_summary_mean_std.csv")
M.to_csv("../results/dnn/main_all_runs.csv", index=False)

# %% [markdown]
# ### 4.1 Optimiser comparison plot (mandatory: Mini-Batch GD, Momentum, Adam highlighted; the other three shown thinner)
# Curves = mean over three seeds, shaded = min/max.

# %%
def curve(opt, col, x="epoch"):
    p = MH[MH.optimizer == opt].pivot(index=x if x != "train_s" else "epoch", columns="seed", values=col)
    return p.index.to_numpy(), p.mean(axis=1).to_numpy(), p.min(axis=1).to_numpy(), p.max(axis=1).to_numpy()
colors = {"Batch GD": "#7f7f7f", "SGD": "#8c564b", "Mini-Batch GD": "#1f77b4", "Momentum": "#2ca02c", "RMSProp": "#9467bd", "Adam": "#d62728"}
main3 = ("Mini-Batch GD", "Momentum", "Adam")
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
for r, col in enumerate(["train_loss", "val_loss"]):
    for n in E.OPT_NAMES:
        x, m, lo, hi = curve(n, col)
        axes[r, 0].plot(x, m, color=colors[n], lw=2.2 if n in main3 else 1.1, alpha=1 if n in main3 else .7, label=n)
        axes[r, 0].fill_between(x, lo, hi, color=colors[n], alpha=.15)
    axes[r, 0].set_yscale("log"); axes[r, 0].set_xlabel("epoch"); axes[r, 0].set_ylabel(col.replace("_", " ") + " (cross-entropy)")
    axes[r, 0].set_title(f"{col.replace('_', ' ')} vs epoch (all six, same 50-epoch budget)", fontsize=10)
    # versus cumulative update-loop time
    for n in E.OPT_NAMES:
        t = MH[MH.optimizer == n].groupby("epoch").train_s.mean().to_numpy(); _, m, _, _ = curve(n, col)
        axes[r, 1].plot(t, m, color=colors[n], lw=2.2 if n in main3 else 1.1, alpha=1 if n in main3 else .7, label=n)
    axes[r, 1].set_xscale("log"); axes[r, 1].set_yscale("log"); axes[r, 1].set_xlabel("cumulative training time (s, log)")
    axes[r, 1].set_title(f"{col.replace('_', ' ')} vs wall-clock time", fontsize=10)
axes[0, 0].legend(fontsize=8)
fig.tight_layout(); fig.savefig("../results/figures/10_dnn_optimizer_comparison.png", dpi=150); plt.show()

# %% [markdown]
# ### 4.2 Validation macro-F1, parameter updates and training time

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for n in E.OPT_NAMES:
    x, m, lo, hi = curve(n, "val_macro_f1"); axes[0].plot(x, m, color=colors[n], lw=2 if n in main3 else 1.1, label=n); axes[0].fill_between(x, lo, hi, color=colors[n], alpha=.15)
    u = MH[MH.optimizer == n].groupby("epoch").updates.mean().to_numpy(); axes[1].plot(u, m, color=colors[n], lw=2 if n in main3 else 1.1, label=n)
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("val macro-F1"); axes[0].set_title("val macro-F1 vs epoch", fontsize=10); axes[0].legend(fontsize=8)
axes[1].set_xscale("log"); axes[1].set_xlabel("parameter updates (log)"); axes[1].set_title("val macro-F1 vs number of updates", fontsize=10)
tm = agg["train_time_s"]["mean"]; ts = agg["train_time_s"]["std"]
axes[2].bar(range(6), tm, yerr=ts, color=[colors[n] for n in E.OPT_NAMES]); axes[2].set_xticks(range(6)); axes[2].set_xticklabels(E.OPT_NAMES, rotation=30, ha="right", fontsize=8)
axes[2].set_yscale("log"); axes[2].set_ylabel("training time, 50 epochs (s, log)"); axes[2].set_title("training time (mean +- std, 3 seeds)", fontsize=10)
for i, n in enumerate(E.OPT_NAMES):
    axes[2].text(i, tm[n] * 1.15, f"{int(agg['n_updates']['mean'][n]):,} upd", ha="center", fontsize=7)
fig.tight_layout(); fig.savefig("../results/figures/11_dnn_f1_updates_time.png", dpi=150); plt.show()

# %% [markdown]
# ## 5. Supplementary: Batch GD with the same number of updates as the mini-batch methods
# In the 50-epoch budget Batch GD makes only 50 updates. Here it gets 4,400 updates (4,400 full-batch epochs), seed 42, lr in {0.1, 0.01, 0.001}; monitoring every 20 epochs.

# %%
B = pd.read_csv("../results/dnn/bgd_ext.csv")
print(B[["lr", "batch_size", "epochs_run", "n_updates", "train_time_s", "ms_per_update", "best_val_loss", "best_val_loss_epoch", "final_val_loss", "final_val_macro_f1", "epochs_to_valf1", "seconds_to_valf1"]].round(4).to_string(index=False))
ref = M[(M.optimizer == "Mini-Batch GD") & (M.seed == 42)].iloc[0]
print(f"\nreference, Mini-Batch GD lr=0.1 seed 42: 4400 updates in {ref.train_time_s:.1f}s, best val loss {ref.best_val_loss:.4f}, final val macro-F1 {ref.final_val_macro_f1:.3f}")

# %% [markdown]
# ## 6. Observations (validation set only; every number is from the tables above)
# 1. **Batch GD did not converge in the equal-epoch budget**: 50 updates leave the validation loss at 1.910 +- 0.003 (a uniform prediction is ln 7 = 1.946) and macro-F1 at 0.247 +- 0.073. This is a budget effect (few updates), not evidence that full-batch gradients are bad: with 4,400 updates its best validation loss was 0.678 at lr 0.1 (one seed), comparable to Mini-Batch GD's 0.697 +- 0.006, but it needed 81.7 s against 1.9 s (17.9 ms vs 0.44 ms per update, because every update touches all 2,809 rows).
# 2. **SGD (batch size 1)** made 140,450 updates in 43.4 +- 2.4 s, about 10 to 23 times the time of the mini-batch methods, for similar accuracy (final val macro-F1 0.762 +- 0.010). It needed 19.3 epochs (about 17 s) to reach val macro-F1 0.70, versus 7.7 epochs (0.3 s) for Mini-Batch GD. Its epoch-to-epoch training loss was very smooth (an increase in 0.3 of 50 epochs on average), but only because its selected lr is small (0.001) and its best val loss was still at epoch 48-50, i.e. it is budget-limited as well.
# 3. **Adaptive methods converge fastest per epoch**: RMSProp and Adam reach train loss 0.5 in 3 and 2 epochs and val macro-F1 0.70 in 2 epochs (0.12-0.13 s), against about 8 epochs for Mini-Batch GD and Momentum and 19 for SGD. They also overfit fastest: best validation loss at epoch 4.7 (0.673 RMSProp, 0.651 Adam), but by epoch 50 train loss is 0.07-0.08 and validation loss has risen to 1.61 (RMSProp) and 1.17 (Adam). The GD-family runs finish with a lower final validation loss (0.70-0.86) because they are slower to overfit, not because they fit better. The five mini-batch-type methods have best-epoch val loss between 0.65 and 0.70, which is the useful comparison; the fixed-budget final loss is mostly an overfitting measurement. This motivates early stopping and regularisation (Stage 5).
# 4. **Classification performance is not separable among the five methods that trained.** Best-epoch val macro-F1: SGD 0.769, Mini-Batch GD 0.791, Momentum 0.795, RMSProp 0.781, Adam 0.785 (std over seeds <= 0.010); final-epoch: 0.749 (Adam) to 0.787 (Momentum). The spread (about 0.04) is smaller than the +-0.06 validation CI, so treat the ranking as noise. Best-epoch numbers are optimistic (the epoch is chosen on the same validation set) and are not a test estimate. For reference Stage 3 gave SVM 0.796 and Logistic Regression 0.787 on the same validation split, so the untuned-architecture DNN is in the same range, not clearly better or worse.
# 5. **Stability.** Plain Mini-Batch GD at lr 0.1 is the noisiest: training loss rose in 18 of 50 epochs, with a largest one-epoch jump of 0.27 +- 0.21 and a val-macro-F1 std of 0.026 over the last 10 epochs. Momentum (lr 0.01) was calmer (jump 0.046, F1 std 0.013). RMSProp and Adam had tiny loss jumps (<= 0.005) and F1 std 0.004-0.005, though their train loss is already near zero by then. Batch GD is perfectly monotone, but only because it barely moves.
# 6. **Learning-rate sensitivity differs by method** (figure 09): Batch GD, Mini-Batch GD and Momentum want large steps (0.1, 0.1, 0.01) and degrade sharply when lr is 100-1000 times smaller; RMSProp and Adam work over a wide range (best val loss within 0.65-0.75 for 0.01-0.0001) but Adam at lr 0.1 is clearly worse (best val loss 0.995, final macro-F1 0.644).
# **Limitations.** (a) lr was selected on a single seed and on validation loss; Mini-Batch GD's best lr (0.1) is at the edge of the grid and SGD's best epoch is at the end of the budget, so their numbers may improve with a wider grid or more epochs. (b) Only three seeds and one architecture; the full architecture/activation/initialisation search is Stage 5. (c) Timings are single runs on one shared CPU in float32; per-update time for the same optimiser varied by up to 2.6x between learning rates in the sweep (e.g. RMSProp 9.7 s at lr 0.1 vs 3.7 s at lr 0.0001 for the same 4,400 updates; cause not investigated), so only order-of-magnitude differences (SGD and Batch GD vs the rest) are reliable. (d) Equal epochs means unequal updates; the matched-update Batch GD run (one seed) is supplementary. (e) Synthetic data and partly human-reviewed labels; ~168 validation seed queries.

# %% [markdown]
# ## 7. Files produced
# `src/optimizers.py`, `src/dnn.py`, `src/dnn_experiments.py`, `tests/test_dnn.py`; `results/dnn/` (gradcheck.csv, lr_sweep_summary.csv, sweep_*.csv, main_*.csv, main_all_runs.csv, main_summary_mean_std.csv, bgd_ext.csv and histories); figures 09-11.

# %% [markdown]
# # Notebook 04: hyper-parameter tuning (Task 7) and regularisation (Task 8)
# Part A covers Task 7 (custom random search, confirmation on 3 seeds, and one-factor-at-a-time study).
# Part B covers Task 8 (L1, L2, inverted dropout, early stopping, and combined recipe from scratch against the Stage-4 Adam baseline).
#
# Rules that apply throughout: the **test split is never loaded** (`dnn_experiments.load_xy()` only builds train and validation matrices; `tests/test_tuning.py` asserts this); the tuner below is our own code (no sklearn search class); vectorizer and Chi2 selector are fitted on train only (Stage 2/4 pipeline, unchanged).
# Caveats: the data are synthetic (LLM-drafted seeds + program-generated variants), the labels are drafting labels (166 of 1,133 seeds human-reviewed, the rest checked against the annotation guide), and the validation set has 601 rows (168 seeds), so a macro-F1 difference below about 0.06 is within sampling noise even when the seed-to-seed spread is much smaller.
#
# The notebook **loads the saved results** in `results/tuning/` (the 40 trials, 15 confirmation runs and 75 OFAT runs were executed once with the CLI below); it does not re-run them. Cell 3 re-runs one saved trial to show that the code reproduces its log row.

# %% [markdown]
# ## A0. The tuner (verbatim `src/dnn_tuning.py`)
# Design: (1) `SPACE` is the search space suggested in the PDF; (2) `sample_configs(n, seed)` draws `n` *distinct* configurations from a seeded NumPy generator, so the list is the same however the run is chunked or resumed; (3) `run_config` trains one configuration on train and scores it on validation; (4) every run is appended to a CSV with its configuration, seed, losses, metrics, updates and timings; (5) `rank` implements the selection rule; (6) `confirm` and `ofat` follow.

# %%
import sys
sys.path.insert(0, "../src"); sys.path.insert(0, "../tests")

# %% [include] ../src/dnn_tuning.py

# %% [markdown]
# ## A1. Reproducibility and "no ready-made search" checks

# %%
import json, ast, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display
import test_tuning as TT
import tuning_report as R
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)

print("full grid size (momentum only counts for the Momentum optimiser):", n_possible(), "-> 40 trials =", f"{40 / n_possible():.4%}", "of the space")
a, b = sample_configs(40), sample_configs(40)
logged = pd.read_csv("../results/tuning/search_trials.csv")
same_as_log = all(all((pd.isna(logged.loc[logged.trial == i, k].iloc[0]) if c[k] is None else logged.loc[logged.trial == i, k].iloc[0] == c[k]) for k in KEYS)
                  for i, c in enumerate(a))
print("sampler is deterministic:", a == b, "| first 10 configs unchanged when asking for 40:", sample_configs(10) == a[:10],
      "| logged configs == sampler output:", same_as_log)
src = open("../src/dnn_tuning.py", encoding="utf-8").read()
print("forbidden search/CV classes or imports in dnn_tuning.py:", TT.forbidden_search_usage(src),
      "| scanner flags RandomizedSearchCV:", bool(TT.forbidden_search_usage("from sklearn.model_selection import RandomizedSearchCV")))
d = load_xy()
print("arrays the tuner can see:", sorted(d), "| train rows", len(d["ytr"]), "| val rows", len(d["yva"]), "(no test arrays)")
t0 = time.perf_counter()
r16 = logged[logged.trial == 16].iloc[0]
cfg16 = {k: (None if pd.isna(r16[k]) else r16[k]) for k in KEYS}
cfg16 = {k: (int(v) if k in ("layers", "neurons", "batch_size", "epochs") else v) for k, v in cfg16.items()}
row16, _ = run_config(cfg16, 42, "search", 16, "rerun_demo")
print(f"re-run of logged trial 16 ({time.perf_counter() - t0:.1f}s): init hash same = {row16['init_hash'] == r16.init_hash}; updates {row16['n_updates']} vs {r16.n_updates}; "
      f"val loss {row16['final_val_loss']:.6f} vs logged {r16.final_val_loss:.6f}; val F1 {row16['final_val_macro_f1']:.4f} vs {r16.final_val_macro_f1:.4f}")

# %% [markdown]
# ## A2. Search space and protocol
# * **Space** (PDF): layers 1-4, neurons per hidden layer 16/32/64/128 (same width in every layer), lr 0.1/0.01/0.001/0.0001, batch 16/32/64/128, epochs 50/100/200, activation sigmoid/tanh/ReLU/Leaky ReLU, init random/Xavier/He, optimiser Mini-Batch GD/Momentum/RMSProp/Adam, momentum 0.8/0.9/0.99 (used only by Momentum). Loss: softmax + categorical cross-entropy; input: Chi2-2000 of TF-IDF char_wb 2-5 (Stage 2 choice); float32.
# * **Search:** 40 distinct configurations (config-sampler seed 2024), each trained once with seed 42 for both initial weights and batch order. Budget: 357 s of pure training, 403 s wall.
# * **Selection rule (fixed before looking at results):** highest *final-epoch* validation macro-F1, ties broken by lower final validation loss. Final epoch (not best epoch) is used so that the number of epochs is a real hyper-parameter; early stopping is a Task 8 technique and is not used here.
# * **Confirmation:** the top 5 search configurations are re-run with seeds 43 and 44 (seed 42 is the search run); the winner is the highest *mean* over 3 seeds. This reduces, but does not remove, the optimism of "best of 40 noisy single runs".
# * **OFAT:** around the winner, each hyper-parameter takes each value of the PDF grid with the others fixed, 3 seeds each (25 configurations, 75 runs). Momentum values 0.8/0.99 are run with the Momentum optimiser; the 0.9 point is the Momentum-optimiser run with the default 0.9.

# %%
s = R.search_summary()
print(json.dumps(s, indent=1))
cols = ["trial", "optimizer", "layers", "neurons", "lr", "batch_size", "epochs", "activation", "init", "momentum", "n_updates", "train_time_s", "wall_s",
        "final_train_loss", "final_train_macro_f1", "final_val_loss", "final_val_macro_f1", "best_val_loss", "best_val_loss_epoch", "train_seed"]
print("\nTop 10 of 40 trials (every trial, with all columns, is in results/tuning/search_trials.csv):")
print(logged.sort_values(["final_val_macro_f1", "final_val_loss"], ascending=[False, True]).head(10)[cols].round(4).to_string(index=False))

# %%
marg = R.search_marginals(); tr = pd.read_csv("../results/tuning/search_trials.csv")
R.fig_search(tr, marg)
display(Image("../results/figures/12_tuning_random_search.png"))

# %% [markdown]
# **Reading figure 12 (random search).** 9 of 40 trials reached val macro-F1 >= 0.75 and 10 of 40 collapsed to roughly a one-class prediction (F1 about 0.037, the majority-class level); the median trial scored 0.708. Seven of the ten collapsed trials used the Momentum optimiser (7 of its 11 trials). The bottom bar panels average the 40 trials by value of one hyper-parameter; they are **confounded** (all hyper-parameters change at once, 6-16 trials per bar), so they are only a rough hint and are not used for any conclusion. The OFAT study below is the controlled view.

# %% [markdown]
# ## A3. Confirmation of the top 5 (3 seeds each)

# %%
cs = pd.read_csv("../results/tuning/confirm_summary.csv")
print(cs[["rank_confirmed", "trial", "search_val_f1_seed42", "val_f1_mean", "val_f1_std", "val_loss_mean", "train_f1_mean", "time_mean_s"] + KEYS].round(4).to_string(index=False))
best = json.load(open("../results/tuning/best_config.json")); print("\nselected:", best)

# %% [markdown]
# **Result.** Winner (trial 10): one hidden layer of 128 ReLU units, random init, plain Mini-Batch GD with lr 0.1, batch 32, 100 epochs: mean val macro-F1 **0.789** (std over the 3 seeds 0.004). The other four confirmed configurations scored 0.762, 0.761, 0.750 and 0.740. Caveats: (i) the winner's lr 0.1 is the **edge of the grid**, so larger values were not tried; (ii) the seed spread (about 0.004-0.04) only measures initialisation and batch-order noise, not validation-sampling noise (about +-0.06), so the ranking among configurations 2-5 is not resolved; (iii) the validation score of the selected configuration is optimistic because it was chosen as the best of 40; the untouched test split (Stage 6) is the only unbiased estimate; (iv) for context, Stage 4 reported Momentum 0.787, Adam 0.749 (final epoch, 50 epochs) and Stage 3 SVM 0.796, LR 0.787 on this validation set: the tuned DNN is **not distinguishable** from those, i.e. tuning did not produce a demonstrable gain over the Stage 4 setup.

# %% [markdown]
# ## A4. One-factor-at-a-time study around the winner (3 seeds per value)

# %%
ofat = R.ofat_summary()
print(ofat.drop(columns=["is_centre"]).round(4).to_string(index=False))
R.fig_ofat(ofat); display(Image("../results/figures/13_tuning_ofat.png"))

# %%
R.fig_curves(); display(Image("../results/figures/14_tuning_curves.png"))

# %% [markdown]
# ## A5. Observations (validation set only; every number is in the tables above)
# All statements are about **this** network, this data and a **fixed epoch budget**; differences below about 0.02 macro-F1 are not distinguishable from seed noise, and anything below about 0.06 is within validation sampling noise.
# * **Learning rate (with plain Mini-Batch GD, 100 epochs):** 0.1 -> 0.789, 0.01 -> 0.415, 0.001 and 0.0001 -> about 0.04 (all 6 runs predict essentially one class; train F1 0.04). These small-lr runs had simply not left the initial plateau within 100 epochs (final val loss 1.94-1.95 vs ln 7 = 1.946); they are budget-limited, not proof that small lrs never work. Best lr is on the grid edge.
# * **Depth:** 1 layer 0.789, 2 layers 0.713, 3 and 4 layers collapsed in 3/3 seeds each (F1 0.037). With `random` init (N(0, 0.01^2)) and plain GD this is consistent with the signal vanishing through the deeper stack, but I did not test that explanation; deeper nets with Xavier/He init were not tried in OFAT (one 4-layer Adam/leaky-ReLU/Xavier configuration reached 0.741 in the search, but with val loss 57).
# * **Width:** 16 -> 0.767, 32 -> 0.782, 64 -> 0.782, 128 -> 0.789: a weak upward trend; the 32/64/128 values are within seed noise of each other.
# * **Batch size (fixed 100 epochs, so the number of updates changes 8x):** 16 -> 0.779, 32 -> 0.789, 64 -> 0.752, 128 -> 0.697, with 17,600 / 8,800 / 4,400 / 2,200 updates. Larger batches did worse here, but batch size and update count are confounded in this design.
# * **Epochs:** 50 -> 0.754, 100 -> 0.789, 200 -> 0.777. At 200 epochs train F1 is 0.961 and final val loss 0.744 vs best-epoch val loss 0.672 (mild overfitting); best-epoch val loss is essentially the same for 100 and 200 epochs (0.673 vs 0.672).
# * **Activation:** ReLU 0.789 and Leaky ReLU 0.789 are practically identical (same val F1 in every seed; val loss differs only in the 5th decimal; negative slope 0.01); tanh 0.787; sigmoid 0.653 +- 0.055 (train F1 0.736, i.e. under-fitted within 100 epochs).
# * **Initialisation:** random 0.789, He 0.784, Xavier 0.784: all within 0.006, not distinguishable. (At depth 1 the init scale matters little; it may matter more for deep nets, not tested.)
# * **Optimiser at the winner's lr 0.1:** Mini-Batch GD 0.789, Momentum 0.752, RMSProp 0.749, Adam 0.698. This is **not** a fair optimiser ranking: lr 0.1 was tuned for plain GD and is far too large for the adaptive methods (final val loss 14.4 for RMSProp and 19.1 for Adam, train F1 0.98 and 0.97, i.e. over-confident). The lr-tuned comparison is the Stage 4 one.
# * **Momentum coefficient (Momentum optimiser, lr 0.1):** 0.8 -> 0.774, 0.9 -> 0.752, 0.99 -> 0.530 with a huge spread (seed F1: 0.168 / 0.713 / 0.710). With lr 0.1, larger beta means a larger effective step, which is consistent with the instability, but this was not isolated.
# * **Compute:** the whole search used 357 s of training; the 75 OFAT runs 695 s (1.2 to 44.6 s of training per run; Adam/RMSProp at lr 0.1 were the slowest, about 40-45 s each; the cause of the slower per-update time was not investigated).
#
# **Limitations.** One search of 40 of 55,296 configurations (0.07%) with a single sampler seed; one-factor-at-a-time cannot see interactions (e.g. depth x init, lr x optimiser); selection and OFAT both use the same validation set; the epoch count is part of the search so no early stopping was used here; timings are single runs on one shared CPU; the data are synthetic and the labels only partly human-reviewed. The winner's lr is at the grid edge. **The test split was not used.**

# %% [markdown]
# ## A6. Files produced by Task 7
# `src/dnn_tuning.py` (tuner, CLI: `python dnn_tuning.py search --n 40 | confirm --k 5 | ofat | status`), `src/tuning_report.py` (tables and figures from saved results), `tests/test_tuning.py`,
# `results/tuning/` : `search_config.json`, `search_trials.csv` (+ `search_hist.csv`), `search_summary.json`, `search_marginals.csv`, `confirm_runs.csv` (+ `confirm_hist.csv`), `confirm_summary.csv`, `best_config.json`, `ofat_runs.csv` (+ `ofat_hist.csv`), `ofat_summary.csv`;
# figures `12_tuning_random_search.png`, `13_tuning_ofat.png`, `14_tuning_curves.png`.

# %% [markdown]
# ## Part B - Task 8: Regularisation from scratch (L1, L2, inverted dropout, early stopping)
# Validation data only; the test split is not loaded here. Every technique uses the Stage-4 setup (`2000-64-32-7`, ReLU, He init, Adam lr `0.001`, batch `32`, up to `50` epochs, seeds `42/43/44`). The notebook loads the 54 saved runs in `results/regularization/` (51 sweep + 3 combined).

# %% [markdown]
# ### B0. Experiment runner (verbatim `src/reg_experiments.py`)

# %%
# %% [include] ../src/reg_experiments.py

# %% [markdown]
# ### B1. Regularisation implementation in `src/dnn.py` and sanity checks

# %%
import inspect
import dnn as _dnn
import reg_report as RR

for fn in (_dnn.DNN.sample_masks, _dnn.DNN.penalty, _dnn.DNN.loss_and_grads):
    print(inspect.getsource(fn))

# Quick gradient check with L1 + L2 + inverted dropout (float64)
_rng = np.random.default_rng(0)
_X = _rng.standard_normal((8, 6))
_y = _rng.integers(0, 3, 8)
_net = _dnn.DNN(6, 3, (5, 4), "tanh", "xavier", l1=0.01, l2=0.02, dropout=0.3, seed=1, dtype=np.float64)
_masks = _net.sample_masks(len(_y), np.random.default_rng(5))
_gc = _dnn.gradient_check(_net, _X, _y, masks=_masks, train=True)
print(f"L1+L2+dropout gradient check max relative error: {max(r[1] for r in _gc):.2e}")

_runs = pd.read_csv("../results/regularization/reg_runs.csv")
_same_arch = _runs[_runs.family != "underfit_ref"]
_init_ok = bool((_same_arch.groupby("seed").init_hash.nunique() == 1).all())
print(f"init_hash_equal across baseline/regularised runs per seed: {_init_ok} ({len(_runs)} runs, {int(_runs.diverged.sum())} diverged)")

# %% [markdown]
# ### B2. Summary table, paired differences, and grouped bootstrap

# %%
_hist = pd.read_csv("../results/regularization/reg_hist.csv")
_reg_sum = pd.read_csv("../results/regularization/reg_summary.csv")
_reg_pair = pd.read_csv("../results/regularization/reg_paired.csv")
_reg_boot = pd.read_csv("../results/regularization/reg_bootstrap.csv")
_reg_sel = json.load(open("../results/regularization/reg_selected.json"))

print("Selected settings (lowest mean val loss, ties -> fewest updates):")
print(json.dumps(_reg_sel["selected"], indent=1))
print("\nSummary (mean over seeds 42/43/44):")
_show = ["family", "setting", "final_train_macro_f1_mean", "final_val_macro_f1_mean", "final_val_macro_f1_std",
         "final_val_loss_mean", "gen_gap_f1_mean", "epochs_run_mean", "n_updates_mean", "train_time_s_mean",
         "w_l2_norm_mean", "w_frac_abs_lt_1e-3_mean"]
print(_reg_sum[_show].round(4).to_string(index=False))
print("\nGrouped paired bootstrap vs baseline (168 val seed groups, 4,000 resamples):")
print(_reg_boot.round(4).to_string(index=False))

# %% [markdown]
# ### B3. Learning curves, strength sweeps, before/after comparison, and training cost

# %%
for _fig in ["15_reg_learning_curves.png", "16_reg_strength_sweeps.png", "17_reg_before_after.png", "18_reg_time.png"]:
    display(Image(f"../results/figures/{_fig}"))

# %% [markdown]
# ### B4. Takeaways and caveats (validation only)
# * **Overfitting baseline:** train macro-F1 reaches `0.972` vs val `0.749` (gap `0.223`), and val loss bottoms at `0.651` (epoch 5) before rising to `1.169` at epoch 50.
# * **Underfitting reference (`hidden=(2,)`):** capped at train F1 `0.844` / val F1 `0.668`, with loss still falling at epoch 50.
# * **L2 (`1e-3`) and L1 (`1e-3`):** cut final val loss to `0.695` and `0.730` respectively (`l2=1e-2` underfits at `0.737` F1). At `l1=1e-3`, ~95% of weights satisfy `|w| < 1e-3` vs `0.7%` at baseline (Adam keeps tiny non-zero weights rather than exact zeros).
# * **Dropout:** no gain at `p=0.1..0.5` on this small network and 50-epoch budget (`0.747-0.755` val F1), and it slows updates slightly due to mask sampling.
# * **Early stopping (`patience=3/5/10`):** all three patiences restore the exact same epoch-4/5 checkpoint (`val loss 0.651`, `val F1 0.783`) with `675/851/1,291` updates vs `4,400`. Tie-break selects `patience=3`.
# * **Combined (`L2=1e-3 + p=0.1 + patience=3`):** `val loss 0.637`, `val F1 0.783`, indistinguishable from early stopping alone.
# * **Noise caveat:** paired bootstrap CIs exclude 0 only narrowly for L2 and combined. None of these settings (`<=0.783`) separates clearly from Stage-4 Momentum (`0.787`), the Task-7 winner (`0.789`), or the SVM (`0.796`) on 168 validation seed groups.

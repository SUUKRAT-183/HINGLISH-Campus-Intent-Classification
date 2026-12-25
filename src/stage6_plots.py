"""Stage 6 figures (19-26) generated strictly from saved results in results/stage6/.

Run from src/:  python stage6_plots.py
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from schema import LABELS, RESULTS

S6 = RESULTS / "stage6"
FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SHORT_LAB = {"admission": "adm", "fees": "fees", "hostel": "hst", "exams": "exm",
             "placement": "plc", "scholarships": "sch", "out_of_scope": "oos"}
FAM_COL = {"ml": "#1f77b4", "dnn_s4": "#ff7f0e", "dnn_best": "#d62728", "dnn_supp": "#9467bd", "dummy": "#999999"}


def fig_ml_vs_dnn(res):
    """Fig 19: ML vs DNN performance on clean (168 seeds) and perturbed (601 rows) test sets."""
    df = res[res.family != "dummy"].copy().reset_index(drop=True)
    y = np.arange(len(df))
    h = 0.36
    fig, ax = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    for a, pref, title in [
        (ax[0], "clean", "Clean test (seeds only, n = 168)"),
        (ax[1], "pert", "Perturbed test (seeds + variants, n = 601)"),
    ]:
        f1 = df[f"{pref}_macro_f1"].to_numpy()
        lo = df[f"{pref}_ci95_lo"].to_numpy()
        hi = df[f"{pref}_ci95_hi"].to_numpy()
        cols = [FAM_COL.get(f, "#555555") for f in df.family]
        a.barh(y - h / 2, f1, height=h, color=cols, alpha=0.85, label="Macro-F1")
        a.errorbar(f1, y - h / 2, xerr=[np.maximum(0, f1 - lo), np.maximum(0, hi - f1)],
                   fmt="none", ecolor="0.2", capsize=2.5, lw=1.0)
        a.barh(y + h / 2, df[f"{pref}_accuracy"].to_numpy(), height=h, color=cols, alpha=0.35,
               edgecolor="0.3", lw=0.6, label="Accuracy")
        for i, v in enumerate(f1):
            a.text(min(hi[i] + 0.012, 0.96), y[i] - h / 2, f"{v:.3f}", va="center", fontsize=7.5)
        a.set_xlim(0.45, 1.02)
        a.set_title(title, fontsize=10)
        a.set_xlabel("score (error bars = 95% group-bootstrap CI on Macro-F1; DNN seed 42 CI)")
        a.grid(axis="x", alpha=0.25)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(df["model"], fontsize=9)
    ax[0].invert_yaxis()
    # legend patches
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=FAM_COL["ml"], label="Traditional ML"),
               Patch(facecolor=FAM_COL["dnn_s4"], label="Scratch DNN (Stage 4)"),
               Patch(facecolor=FAM_COL["dnn_best"], label="DNN-Best (Task 7)"),
               Patch(facecolor=FAM_COL["dnn_supp"], label="DNN-Adam-Reg (Task 8)"),
               Patch(facecolor="0.6", alpha=0.85, label="Solid: Macro-F1"),
               Patch(facecolor="0.6", alpha=0.35, edgecolor="0.3", label="Faint: Accuracy")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Fig. 19 - Final untouched test performance: traditional ML vs scratch DNN (blue/orange/red/purple)", y=0.99, fontsize=11)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(FIG / "19_final_ml_vs_dnn.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_confusion_matrices(cms):
    """Fig 20: Row-normalised confusion matrices (with counts) on clean and perturbed test."""
    models = ["SVM", "Logistic Regression", "DNN-Best", "DNN-Adam-Reg (supp.)"]
    slabs = [SHORT_LAB[l] for l in LABELS]
    fig, ax = plt.subplots(2, 4, figsize=(16, 7.8))
    for j, m in enumerate(models):
        for i, split_tag in enumerate(["clean", "perturbed"]):
            mat = np.array(cms[m][split_tag], dtype=float)
            row_sum = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
            norm = mat / row_sum
            a = ax[i, j]
            im = a.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for r in range(len(LABELS)):
                for c in range(len(LABELS)):
                    cnt = int(mat[r, c])
                    if cnt > 0:
                        txt_col = "white" if norm[r, c] > 0.55 else "black"
                        a.text(c, r, f"{cnt}", ha="center", va="center", color=txt_col, fontsize=7.5)
            a.set_xticks(range(len(LABELS))); a.set_xticklabels(slabs, fontsize=8, rotation=35)
            a.set_yticks(range(len(LABELS))); a.set_yticklabels(slabs, fontsize=8)
            acc = np.trace(mat) / mat.sum()
            a.set_title(f"{m}\n{split_tag} (n={int(mat.sum())}, acc={acc:.3f})", fontsize=9)
            if j == 0:
                a.set_ylabel("True label")
            if i == 1:
                a.set_xlabel("Predicted label")
    fig.suptitle("Fig. 20 - Confusion matrices on untouched test set (colour = row recall, text = count; DNN = seed 42)", y=0.99, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "20_confusion_matrices.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_time(res):
    """Fig 21: Training time and per-query inference latency across all models."""
    df = res[res.family != "dummy"].copy().reset_index(drop=True)
    y = np.arange(len(df))
    cols = [FAM_COL.get(f, "#555555") for f in df.family]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    ax[0].barh(y, np.maximum(df.train_time_s, 1e-3), color=cols, alpha=0.85)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("training time (s, log scale; DNN = mean of 3 seeds, update loop)")
    ax[0].set_title("Training fit time")
    for i, v in enumerate(df.train_time_s):
        ax[0].text(max(v, 1e-3) * 1.15, i, f"{v:.2f}s", va="center", fontsize=7.5)

    ax[1].barh(y, np.maximum(df.inference_ms_per_query, 1e-4), color=cols, alpha=0.85)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("inference time (ms / query, log scale, batch of 601 rows)")
    ax[1].set_title("Inference latency")
    for i, v in enumerate(df.inference_ms_per_query):
        ax[1].text(max(v, 1e-4) * 1.15, i, f"{v:.3f}ms", va="center", fontsize=7.5)

    for a in ax:
        a.grid(axis="x", alpha=0.25)
    ax[0].set_yticks(y); ax[0].set_yticklabels(df["model"], fontsize=9); ax[0].invert_yaxis()
    fig.suptitle("Fig. 21 - Training and inference time comparison (single CPU; ML includes vectoriser transform)", y=0.99, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "21_final_time_comparison.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_roc(roc_data):
    """Fig 22: Macro-averaged and per-class OvR ROC curves (perturbed test)."""
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.4))
    # Left: macro OvR comparison across headline models
    grid = np.linspace(0, 1, 201)
    for m, curves in roc_data.items():
        tprs = []
        aucs = []
        for lab, d in curves.items():
            tprs.append(np.interp(grid, d["fpr"], d["tpr"]))
            aucs.append(d["auc"])
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[0] = 0.0; mean_tpr[-1] = 1.0
        ax[0].plot(grid, mean_tpr, lw=2, label=f"{m} (macro AUC {np.mean(aucs):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax[0].set_xlabel("False Positive Rate"); ax[0].set_ylabel("True Positive Rate")
    ax[0].set_title("Macro-averaged OvR ROC (perturbed test, n=601)")
    ax[0].legend(fontsize=8, loc="lower right"); ax[0].grid(alpha=0.25)

    # Right: per-class curves for DNN-Best (seed 42)
    m_show = "DNN-Best"
    for lab in LABELS:
        d = roc_data[m_show][lab]
        ax[1].plot(d["fpr"], d["tpr"], lw=1.8, label=f"{lab} ({d['auc']:.3f})")
    ax[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax[1].set_xlabel("False Positive Rate"); ax[1].set_ylabel("True Positive Rate")
    ax[1].set_title(f"Per-class OvR ROC: {m_show} (seed 42, perturbed test)")
    ax[1].legend(fontsize=8, loc="lower right"); ax[1].grid(alpha=0.25)

    fig.suptitle("Fig. 22 - One-vs-rest ROC curves on untouched test set (SVM uses OvR margins; others use probabilities)", y=0.99, fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "22_roc_curves.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_robustness_transfer_wordchar(xs, wc, sub):
    """Fig 23: Cross-script transfer, word vs char features, and subgroup breakdown."""
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    # Panel A: Cross-script transfer (clean seeds)
    xc = xs[xs.eval_set == "clean"].copy()
    cats = ["dev_to_rom", "rom_to_dev"]
    models_x = xc["model"].unique().tolist()
    x = np.arange(len(cats))
    w = 0.25
    for k, mod in enumerate(models_x):
        vals = [xc[(xc.direction == c) & (xc.model == mod)]["macro_f1"].iloc[0] for c in cats]
        ax[0].bar(x + (k - 1) * w, vals, width=w, label=mod, alpha=0.85)
    ax[0].axhline(1 / 7, color="k", ls=":", lw=1, label="random (~0.143)")
    ax[0].set_xticks(x); ax[0].set_xticklabels(["Dev → Rom\n(n=126 seeds)", "Rom → Dev\n(n=42 seeds)"])
    ax[0].set_ylim(0, 0.65); ax[0].set_ylabel("Macro-F1 (clean test seeds)")
    ax[0].set_title("(a) Cross-script transfer\n(exploratory; scripts not unified)", fontsize=9.5)
    ax[0].legend(fontsize=7.5); ax[0].grid(axis="y", alpha=0.25)

    # Panel B: Word vs Char TF-IDF (LR) on key slices
    sl_order = ["clean_all", "code_mixed_clean", "english_clean", "hindi_clean", "spellvar_auto"]
    sl_lbl = ["Clean\nall", "Code-mix\n(clean)", "English\n(clean)", "Hindi\n(clean)", "Spellvar\n(auto)"]
    wl = wc[(wc.kind == "tfidf") & (wc.model == "Logistic Regression")].copy()
    x2 = np.arange(len(sl_order))
    for k, lvl in enumerate(["word", "char"]):
        vals = [wl[(wl.level == lvl) & (wl.slice == s)]["macro_f1"].iloc[0] for s in sl_order]
        ax[1].bar(x2 + (k - 0.5) * 0.36, vals, width=0.35, label=f"tfidf {lvl}", alpha=0.85)
    ax[1].set_xticks(x2); ax[1].set_xticklabels(sl_lbl, fontsize=8)
    ax[1].set_ylim(0.35, 0.95); ax[1].set_ylabel("Macro-F1 (7 labels)")
    ax[1].set_title("(b) Word (1-2) vs Char (char_wb 2-5)\nLogistic Regression (C=10)", fontsize=9.5)
    ax[1].legend(fontsize=8); ax[1].grid(axis="y", alpha=0.25)

    # Panel C: Key subgroups (clean test, SVM vs DNN-Best)
    sg_list = [("script_type", "romanized", "Rom."), ("script_type", "devanagari", "Dev.*"),
               ("mix_type", "code_mixed", "Code-mix"), ("mix_type", "english", "Eng.*"), ("mix_type", "hindi", "Hin.*"),
               ("length", "short_lt4", "<4 tok*"), ("length", "normal_ge4", "≥4 tok"),
               ("oov", "has_oov", "Has OOV"), ("tricky", "Y", "Tricky*")]
    x3 = np.arange(len(sg_list))
    for k, mod in enumerate(["SVM", "DNN-Best"]):
        vals = []
        for col, val, _ in sg_list:
            row = sub[(sub.model == mod) & (sub.eval_set == "clean") & (sub.subgroup_type == col) & (sub.subgroup == val)]
            vals.append(row["accuracy"].iloc[0] if len(row) else np.nan)
        ax[2].bar(x3 + (k - 0.5) * 0.36, vals, width=0.35, label=mod, alpha=0.85)
    ax[2].set_xticks(x3); ax[2].set_xticklabels([l for _, _, l in sg_list], rotation=30, fontsize=7.5)
    ax[2].set_ylim(0.3, 1.0); ax[2].set_ylabel("Accuracy (clean test seeds)")
    ax[2].set_title("(c) Subgroups (* = <50 seeds, exploratory)", fontsize=9.5)
    ax[2].legend(fontsize=8); ax[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Fig. 23 - Robustness study: cross-script transfer, word vs char features, and subgroup accuracy", y=1.01, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "23_robustness_transfer_wordchar.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_perturbations(pert):
    """Fig 24: Synthetic perturbation robustness (evaluation only, no spell_map)."""
    p_order = ["clean", "random_casing", "typos_mild_20pct", "typos_strong_40pct", "vowel_drop_50pct", "vowel_drop_100pct", "combined_mild"]
    p_lbl = ["Clean\n(168)", "Random\ncasing", "Typos\n20%", "Typos\n40%", "Vowel\ndrop 50%", "Vowel\ndrop 100%", "Combined\nmild"]
    models = ["SVM", "Logistic Regression", "Naive Bayes", "DNN-Best", "DNN-Adam-Reg (supp.)"]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    x = np.arange(len(p_order))
    for m in models:
        g = pert[(pert.model == m) & (pert.label == "synthetic_eval_only")].set_index("perturbation")
        y = [g.loc[p, "macro_f1"] for p in p_order]
        ax.plot(x, y, marker="o", lw=2, label=m)
    ax.set_xticks(x); ax.set_xticklabels(p_lbl, fontsize=9)
    ax.set_ylabel("Macro-F1 (synthetic eval-only test, 168 seeds)")
    ax.set_ylim(0.25, 0.90)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, ncol=3, loc="lower left")
    ax.set_title("Fig. 24 - Synthetic perturbation robustness (independent of lexicon spell_map; random casing identical to clean due to lower=True)")
    fig.tight_layout()
    fig.savefig(FIG / "24_robustness_perturbations.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_oos(oos_curve, oos_sel):
    """Fig 25: Out-of-scope confidence threshold coverage vs selective accuracy (val-selected tau)."""
    models = ["Logistic Regression", "DNN-Best", "DNN-Adam-Reg (supp.)"]
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for m in models:
        gv = oos_curve[(oos_curve.model == m) & (oos_curve.eval_set == "val")].sort_values("coverage")
        gt = oos_curve[(oos_curve.model == m) & (oos_curve.eval_set == "test_perturbed")].sort_values("coverage")
        tau = oos_sel[(oos_sel.model == m) & (oos_sel.eval_set == "val")]["selected_tau_val"].iloc[0]
        pt_v = gv[np.isclose(gv.threshold, tau)].iloc[0]
        pt_t = gt[np.isclose(gt.threshold, tau)].iloc[0]
        ax[0].plot(gv.coverage, gv.selective_accuracy, marker="o", ms=3.5, lw=1.8, label=f"{m} (val τ={tau:.2f})")
        ax[0].scatter([pt_v.coverage], [pt_v.selective_accuracy], s=70, edgecolor="k", zorder=5)
        ax[1].plot(gt.coverage, gt.selective_accuracy, marker="o", ms=3.5, lw=1.8, label=f"{m} (val τ={tau:.2f})")
        ax[1].scatter([pt_t.coverage], [pt_t.selective_accuracy], s=70, edgecolor="k", zorder=5)
    for a, ttl in [(ax[0], "Validation set (threshold τ chosen here)"), (ax[1], "Untouched test set (perturbed, n=601)")]:
        a.set_xlabel("Coverage (fraction answered, max P ≥ τ)")
        a.set_ylabel("Selective accuracy (on answered queries)")
        a.set_xlim(0.2, 1.03); a.set_ylim(0.7, 1.0)
        a.grid(alpha=0.25); a.legend(fontsize=8, loc="lower left"); a.set_title(ttl)
    fig.suptitle("Fig. 25 - Coverage vs selective accuracy (black-edged dot = val-selected τ maximising routed macro-F1 at coverage ≥ 0.70)", y=1.01, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG / "25_oos_coverage_accuracy.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_external(ext):
    """Fig 26: Deduplicated external scraped FAQ evaluation (SRC08, English-only, keyword labels)."""
    if ext is None or len(ext) == 0:
        return
    df = ext.sort_values("accuracy", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    h = 0.36
    ax.barh(y - h / 2, df["accuracy"], height=h, color="#1f77b4", alpha=0.85, label="6-class accuracy")
    ax.barh(y + h / 2, df["macro_f1_6class"], height=h, color="#ff7f0e", alpha=0.85, label="6-class macro-F1")
    for i, (a, f, oo) in enumerate(zip(df["accuracy"], df["macro_f1_6class"], df["predicted_oos"])):
        ax.text(max(a, f) + 0.012, i, f"acc {a:.2f} | OOS {int(oo)}/139", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(df["model"], fontsize=9)
    ax.set_xlim(0, 1.15); ax.set_xlabel("score on 139 deduplicated SRC08 English FAQ rows")
    ax.legend(fontsize=8.5, loc="lower right"); ax.grid(axis="x", alpha=0.25)
    ax.set_title("Fig. 26 - External FAQ check (SRC08, n=139; English-only, keyword-rule labels, no out_of_scope, fees n=7)")
    fig.tight_layout()
    fig.savefig(FIG / "26_external_faq_eval.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    res = pd.read_csv(S6 / "final_results.csv")
    cms = json.load(open(S6 / "confusion_matrices.json"))
    roc_data = json.load(open(S6 / "roc_curves.json"))
    xs = pd.read_csv(S6 / "robustness_cross_script.csv")
    wc = pd.read_csv(S6 / "robustness_word_vs_char.csv")
    sub = pd.read_csv(S6 / "robustness_subgroups.csv")
    pert = pd.read_csv(S6 / "robustness_perturbations.csv")
    oos_c = pd.read_csv(S6 / "oos_coverage_accuracy.csv")
    oos_s = pd.read_csv(S6 / "oos_selected_threshold.csv")
    ext = pd.read_csv(S6 / "external_eval_results.csv") if (S6 / "external_eval_results.csv").exists() else None

    fig_ml_vs_dnn(res)
    fig_confusion_matrices(cms)
    fig_time(res)
    fig_roc(roc_data)
    fig_robustness_transfer_wordchar(xs, wc, sub)
    fig_perturbations(pert)
    fig_oos(oos_c, oos_s)
    fig_external(ext)
    print("Generated figures 19-26 in", FIG)


if __name__ == "__main__":
    main()

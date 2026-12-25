"""Streamlit interface for the UCS551 Hinglish Campus Helpdesk Intent Classifier.

Run from the project root:
    streamlit run app.py

Reuses the canonical split (data/processed/splits.csv) and validation-selected configs from Stages 2-5.
The test split is never used for fitting models here.
"""
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import dnn  # noqa: E402
import features as F  # noqa: E402
import optimizers as O  # noqa: E402
from preprocess import InvalidQuery, prepare_query, tokenize  # noqa: E402
from schema import FLAGS, LABELS, MIX_TYPES, OOS_SUBTYPES, RANDOM_SEED, RESULTS  # noqa: E402
from splits import load_dataset  # noqa: E402
from textutils import script_profile  # noqa: E402

LAB2IDX = {l: i for i, l in enumerate(LABELS)}
ML_NAMES = ["Logistic Regression", "SVM", "Random Forest", "Naive Bayes", "KNN", "Decision Tree"]
DNN_NAMES = ["DNN-Best (Task 7)", "DNN-Adam-Reg (Task 8)"]
ALL_MODELS = ML_NAMES + DNN_NAMES

EXAMPLES = [
    ("Admission (Hinglish)", "B.Tech admission ke liye last date kya hai?"),
    ("Fees (tie-break: mess)", "mess charges kitne hain mahine ke?"),
    ("Hostel (facilities)", "hostel mein wifi aur laundry hai kya?"),
    ("Exams (Devanagari)", "एडमिट कार्ड कब आएगा?"),
    ("Placement (English)", "avg package kitna tha placements ka last year?"),
    ("Scholarships (typos)", "NSP schlrshp k liye apply kaise kren?"),
    ("Out of scope (smalltalk)", "namaste bhai, aaj mausam kaisa hai"),
    ("Invalid (emoji only)", "😀😀🔥"),
    ("Invalid (unsupported script)", "வணக்கம்"),
]

FIGURE_GROUPS = {
    "Stage 2 — EDA & Features": [
        "01_class_distribution.png",
        "02_length_script_by_label.png",
        "03_vocabulary.png",
        "04_leakage_nn_cosine.png",
        "05_preprocessing_ablation.png",
        "06_feature_comparison.png",
    ],
    "Stage 3 — Traditional ML": [
        "07_ml_cv_vs_val.png",
        "08_ml_hyperparameter_sensitivity.png",
    ],
    "Stage 4 — Scratch DNN & Optimisers": [
        "09_dnn_lr_sweep.png",
        "10_dnn_optimizer_comparison.png",
        "11_dnn_f1_updates_time.png",
    ],
    "Stage 5 — Tuning & Regularisation": [
        "12_tuning_random_search.png",
        "13_tuning_ofat.png",
        "14_tuning_curves.png",
        "15_reg_learning_curves.png",
        "16_reg_strength_sweeps.png",
        "17_reg_before_after.png",
        "18_reg_time.png",
    ],
    "Stage 6 — Final Eval & Robustness": [
        "19_final_ml_vs_dnn.png",
        "20_confusion_matrices.png",
        "21_final_time_comparison.png",
        "22_roc_curves.png",
        "23_robustness_transfer_wordchar.png",
        "24_robustness_perturbations.png",
        "25_oos_coverage_accuracy.png",
        "26_external_faq_eval.png",
    ],
}


def _make_ml_estimator(name):
    bp = json.load(open(RESULTS / "ml" / f"best_{name.lower().replace(' ', '_')}.json"))["best_params"]
    if name == "Logistic Regression":
        return LogisticRegression(C=bp["clf__C"], max_iter=2000, random_state=RANDOM_SEED)
    if name == "SVM":
        kw = dict(C=bp["clf__C"], kernel=bp["clf__kernel"], random_state=RANDOM_SEED)
        if "clf__gamma" in bp:
            kw["gamma"] = bp["clf__gamma"]
        return SVC(**kw)
    if name == "KNN":
        return KNeighborsClassifier(metric="cosine", algorithm="brute",
                                    n_neighbors=bp["clf__n_neighbors"], weights=bp["clf__weights"])
    if name == "Decision Tree":
        return DecisionTreeClassifier(criterion=bp["clf__criterion"], max_depth=bp["clf__max_depth"],
                                      min_samples_leaf=bp["clf__min_samples_leaf"],
                                      max_features=bp["clf__max_features"], random_state=RANDOM_SEED)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=bp["clf__n_estimators"], max_depth=bp["clf__max_depth"],
                                      max_features=bp["clf__max_features"], min_samples_leaf=bp["clf__min_samples_leaf"],
                                      random_state=RANDOM_SEED, n_jobs=1)
    if name == "Naive Bayes":
        cls = ComplementNB if "ComplementNB" in str(bp["clf"]) else MultinomialNB
        return cls(alpha=bp["clf__alpha"])
    raise ValueError(f"Unknown ML model: {name}")


def _align_proba(scores, classes):
    out = np.zeros((scores.shape[0], len(LABELS)), dtype=np.float64)
    for j, c in enumerate(classes):
        out[:, LAB2IDX[c]] = scores[:, j]
    return out


@st.cache_resource(show_spinner="Training ML and scratch NumPy DNN models on canonical train split...")
def load_bundle():
    df = load_dataset()
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    ytr_i = tr.label.map(LAB2IDX).to_numpy()
    yva_i = va.label.map(LAB2IDX).to_numpy()

    fc = json.load(open(RESULTS / "feature_config.json"))["ml"]
    ml_models = {}
    for name in ML_NAMES:
        pipe = Pipeline([
            ("vec", F.make_vectorizer(fc["kind"], fc["level"], min_df=fc["min_df"])),
            ("clf", _make_ml_estimator(name)),
        ])
        pipe.fit(tr["text_norm"], tr["label"])
        ml_models[name] = pipe

    # Scratch NumPy DNN pipeline (Chi2 top-2000 fitted on train only)
    fd = F.build_features(df, "tfidf", "char", "chi2", 2000)
    Xtr = fd["train"].toarray().astype(np.float32)
    Xva = fd["val"].toarray().astype(np.float32)

    best_t7 = json.load(open(RESULTS / "tuning" / "best_config.json"))["config"]
    reg_sel = json.load(open(RESULTS / "regularization" / "reg_selected.json"))["selected"]
    l2_val = float(reg_sel["l2"]["setting"].split("=")[1])
    p_val = float(reg_sel["dropout"]["setting"].split("=")[1])
    pat_val = int(reg_sel["early_stopping"]["setting"].split("=")[1])

    net_best = dnn.DNN(Xtr.shape[1], len(LABELS),
                       tuple([int(best_t7["neurons"])] * int(best_t7["layers"])),
                       best_t7["activation"], best_t7["init"], seed=RANDOM_SEED)
    dnn.fit(net_best, Xtr, ytr_i, Xva, yva_i,
            O.make_optimizer(best_t7["optimizer"], float(best_t7["lr"]), batch_size=int(best_t7["batch_size"])),
            epochs=int(best_t7["epochs"]), seed=RANDOM_SEED)

    net_reg = dnn.DNN(Xtr.shape[1], len(LABELS), (64, 32), "relu", "he",
                      l2=l2_val, dropout=p_val, seed=RANDOM_SEED)
    dnn.fit(net_reg, Xtr, ytr_i, Xva, yva_i,
            O.make_optimizer("Adam", 0.001, batch_size=32),
            epochs=50, seed=RANDOM_SEED,
            early_stopping=dict(patience=pat_val, min_delta=0.0, monitor="val_loss", restore_best=True))

    train_vocab = {tok for t in tr["text_norm"] for tok in tokenize(t)}

    return dict(
        ml_models=ml_models,
        dnn_models={"DNN-Best (Task 7)": net_best, "DNN-Adam-Reg (Task 8)": net_reg},
        dnn_vec=fd["vectorizer"],
        dnn_red=fd["reducer"],
        train_vocab=train_vocab,
        n_train=len(tr),
        n_val=len(va),
        n_test=int((df.split == "test").sum()),
    )


def predict_one(bundle, raw_text, threshold=0.40):
    """Validate, preprocess, and score one query with every ML and scratch DNN model."""
    norm = prepare_query(raw_text)
    toks = tokenize(norm)
    script, _ = script_profile(norm)
    oov = [t for t in toks if t not in bundle["train_vocab"]]
    x_dnn_sp = bundle["dnn_red"].transform(bundle["dnn_vec"].transform([norm]))
    chi2_nnz = int(x_dnn_sp.nnz)
    x_dnn = x_dnn_sp.toarray().astype(np.float32)

    preds = {}
    for name, pipe in bundle["ml_models"].items():
        lbl = str(pipe.predict([norm])[0])
        if hasattr(pipe, "predict_proba"):
            probs = _align_proba(pipe.predict_proba([norm]), pipe.classes_)[0]
            conf = float(probs.max())
            preds[name] = dict(label=lbl, conf=conf, score_type="probability", scores=probs,
                               routed="out_of_scope (low conf)" if conf < threshold else lbl)
        else:
            dec = _align_proba(pipe.decision_function([norm]), pipe.classes_)[0]
            preds[name] = dict(label=lbl, conf=None, score_type="decision margin (OvR)", scores=dec, routed=lbl)

    for name, net in bundle["dnn_models"].items():
        probs = net.predict_proba(x_dnn)[0].astype(np.float64)
        idx = int(probs.argmax())
        lbl = LABELS[idx]
        conf = float(probs[idx])
        preds[name] = dict(label=lbl, conf=conf, score_type="probability", scores=probs,
                           routed="out_of_scope (low conf)" if conf < threshold else lbl)

    return dict(norm=norm, tokens=toks, script=script, oov=oov, chi2_nnz=chi2_nnz, preds=preds)


@st.cache_data
def load_csv(rel_path):
    return pd.read_csv(ROOT / rel_path)


@st.cache_data
def load_json(rel_path):
    return json.load(open(ROOT / rel_path, encoding="utf-8"))


@st.cache_data
def load_text(rel_path):
    return (ROOT / rel_path).read_text(encoding="utf-8")


SEEDS_REV_PATH = ROOT / "data" / "annotation" / "seeds_reviewed.csv"
AUDIT_PATH = ROOT / "data" / "annotation" / "seeds_priority_audit.csv"


def _save_seeds_atomic(df):
    tmp = SEEDS_REV_PATH.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, SEEDS_REV_PATH)


def _render_annotation_tab():
    st.subheader("Human label review (`data/annotation/seeds_reviewed.csv`)")
    st.caption(
        "This tool does not invent labels or agreement. Only rows where you explicitly click "
        "**Confirm & Save** receive your human annotator code (`A`, `B`, or `A+B`). "
        "Cohen's kappa still requires a second person to fill `kappa_pilot_sheet_B.csv` / `kappa_main_sheet_B.csv`."
    )

    if not SEEDS_REV_PATH.exists():
        st.error(f"Missing file: `{SEEDS_REV_PATH}`")
        return

    df = pd.read_csv(SEEDS_REV_PATH, dtype=str, keep_default_na=False)
    audit_map = {}
    if AUDIT_PATH.exists():
        adf = pd.read_csv(AUDIT_PATH, dtype=str, keep_default_na=False)
        audit_map = dict(zip(adf["row_id"], adf["audit_reasons"]))

    reviewed_n = int((df["annotator"].str.strip() != "").sum())
    priority_mask = df["row_id"].isin(audit_map)
    priority_n = int(priority_mask.sum())
    priority_done = int((priority_mask & (df["annotator"].str.strip() != "")).sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reviewed seeds", f"{reviewed_n} / {len(df)}")
    m2.metric("Priority queue done", f"{priority_done} / {priority_n}")
    m3.metric("Remaining unreviewed", f"{len(df) - reviewed_n}")
    m4.metric("Changed vs intended", f"{int((df['label'] != df['label_intended']).sum())}")

    with st.expander("Annotation guide tie-break rules (quick reference)"):
        st.markdown(
            "1. **Money or charges of any kind -> `fees`** (hostel/mess fees, exam fee, late fines, refunds, plain fee waiver).\n"
            "2. **Rooms, rules, allotment, mess food, facilities -> `hostel`**.\n"
            "3. **Scholarship / aid / fellowship / education loan applications -> `scholarships`**.\n"
            "4. **Greetings, small talk, unrelated, or too vague to route -> `out_of_scope`** (`greeting`, `smalltalk`, `campus_other`, `offtopic`, `vague`).\n"
            "5. **Other campus services** (library, bus, canteen, clubs, fest, medical, bonafide/NOC) -> `out_of_scope / campus_other`.\n"
            "6. **Multi-intent:** label the main/first intent and set flag `multi_intent`. **Ambiguous:** pick closer label + flag `ambiguous`. **Uncertain:** flag `uncertain`."
        )

    c_ann, c_q, c_lbl = st.columns([0.8, 1.8, 1.0])
    ann_code = c_ann.selectbox("Your annotator code", ["A", "B", "A+B"], index=0, key="ann_code")
    queue_mode = c_q.selectbox(
        "Queue filter",
        [
            "Priority queue (166 tricky / short / boundary / flagged)",
            "Unreviewed only",
            "Reviewed only",
            "All seeds (1,133)",
        ],
        index=0,
        key="ann_queue_mode",
    )
    lbl_filter = c_lbl.selectbox("Filter by current label", ["All"] + LABELS, index=0, key="ann_lbl_filter")

    mask = np.ones(len(df), dtype=bool)
    if queue_mode.startswith("Priority"):
        mask &= priority_mask.to_numpy()
    elif queue_mode == "Unreviewed only":
        mask &= (df["annotator"].str.strip() == "").to_numpy()
    elif queue_mode == "Reviewed only":
        mask &= (df["annotator"].str.strip() != "").to_numpy()
    if lbl_filter != "All":
        mask &= (df["label"] == lbl_filter).to_numpy()

    idxs = np.where(mask)[0].tolist()
    if not idxs:
        st.success("No rows left in this filter.")
    else:
        pos_key = f"ann_pos_{queue_mode}_{lbl_filter}"
        jump_key = f"ann_jump_{queue_mode}_{lbl_filter}"
        if pos_key not in st.session_state or st.session_state[pos_key] >= len(idxs):
            first_unrev = next((k for k, ridx in enumerate(idxs) if df.at[ridx, "annotator"].strip() == ""), 0)
            st.session_state[pos_key] = first_unrev
            st.session_state[jump_key] = first_unrev + 1

        def _nav_prev():
            st.session_state[pos_key] = max(0, st.session_state[pos_key] - 1)
            st.session_state[jump_key] = st.session_state[pos_key] + 1

        def _nav_next():
            st.session_state[pos_key] = min(len(idxs) - 1, st.session_state[pos_key] + 1)
            st.session_state[jump_key] = st.session_state[pos_key] + 1

        def _nav_jump():
            st.session_state[pos_key] = int(st.session_state[jump_key]) - 1

        nav1, nav2, nav3 = st.columns([1.0, 2.0, 1.0])
        nav1.button("← Previous", key="ann_prev", on_click=_nav_prev, width="stretch")
        nav2.number_input(
            f"Item position (1 to {len(idxs)})",
            min_value=1,
            max_value=len(idxs),
            step=1,
            key=jump_key,
            on_change=_nav_jump,
        )
        nav3.button("Skip / Next →", key="ann_skip", on_click=_nav_next, width="stretch")

        ridx = idxs[st.session_state[pos_key]]
        row = df.iloc[ridx]
        rid = row["row_id"]

        st.markdown(f"### `{row['text']}`")
        meta_parts = [
            f"`row_id`: {rid}",
            f"`seed_id`: {row['seed_id']}",
            f"`script`: {row['script_type']}",
            f"`intended`: {row['label_intended']}",
            f"`tricky`: {row['tricky'] or 'no'}",
            f"`annotator`: {row['annotator'] or '(unreviewed)'}",
        ]
        st.caption("  |  ".join(meta_parts))
        if rid in audit_map:
            st.info(f"Audit flag(s): `{audit_map[rid]}`")

        e1, e2, e3, e4 = st.columns(4)
        cur_lbl = row["label"] if row["label"] in LABELS else row["label_intended"]
        new_lbl = e1.selectbox("Label", LABELS, index=LABELS.index(cur_lbl), key=f"lbl_{rid}")
        cur_flag = row["flag"] if row["flag"] in ([""] + FLAGS) else ""
        new_flag = e2.selectbox("Flag", [""] + FLAGS, index=([""] + FLAGS).index(cur_flag), key=f"flg_{rid}")
        cur_mix = row["mix_type"] if row["mix_type"] in MIX_TYPES else "code_mixed"
        new_mix = e3.selectbox("mix_type", MIX_TYPES, index=MIX_TYPES.index(cur_mix), key=f"mix_{rid}")
        if new_lbl == "out_of_scope":
            cur_oos = row["oos_subtype"] if row["oos_subtype"] in OOS_SUBTYPES else "vague"
            new_oos = e4.selectbox("oos_subtype", OOS_SUBTYPES, index=OOS_SUBTYPES.index(cur_oos), key=f"oos_{rid}")
        else:
            new_oos = ""
            e4.caption("`oos_subtype`: only for `out_of_scope`")

        def _save_row():
            df_live = pd.read_csv(SEEDS_REV_PATH, dtype=str, keep_default_na=False)
            match = df_live.index[df_live["row_id"] == rid]
            if len(match) == 0:
                return
            ri = match[0]
            lbl_v = st.session_state[f"lbl_{rid}"]
            flg_v = st.session_state[f"flg_{rid}"]
            mix_v = st.session_state[f"mix_{rid}"]
            oos_v = st.session_state.get(f"oos_{rid}", "") if lbl_v == "out_of_scope" else ""
            if mix_v != df_live.at[ri, "mix_type"]:
                df_live.at[ri, "mix_type_source"] = "human"
            df_live.at[ri, "label"] = lbl_v
            df_live.at[ri, "flag"] = flg_v
            df_live.at[ri, "oos_subtype"] = oos_v
            df_live.at[ri, "mix_type"] = mix_v
            df_live.at[ri, "annotator"] = st.session_state["ann_code"]
            df_live.at[ri, "date"] = date.today().isoformat()
            _save_seeds_atomic(df_live)
            st.session_state["ann_last_msg"] = f"Saved `{rid}` as `{lbl_v}` (annotator `{st.session_state['ann_code']}`)."
            if st.session_state[pos_key] < len(idxs) - 1:
                st.session_state[pos_key] += 1
            st.session_state[jump_key] = st.session_state[pos_key] + 1

        def _clear_row():
            df_live = pd.read_csv(SEEDS_REV_PATH, dtype=str, keep_default_na=False)
            match = df_live.index[df_live["row_id"] == rid]
            if len(match) == 0:
                return
            df_live.at[match[0], "annotator"] = ""
            _save_seeds_atomic(df_live)
            st.session_state["ann_last_msg"] = f"Cleared annotator for `{rid}`."

        b1, b2, _ = st.columns([1.4, 1.0, 2.0])
        b1.button("Confirm & Save row", type="primary", key=f"save_{rid}", on_click=_save_row, width="stretch")
        b2.button("Clear annotator", key=f"clr_{rid}", on_click=_clear_row, width="stretch")
        if st.session_state.get("ann_last_msg"):
            st.success(st.session_state["ann_last_msg"])

    st.divider()
    c_dl, c_rb = st.columns([1.0, 2.0])
    with c_dl:
        st.download_button(
            "Download seeds_reviewed.csv",
            df.to_csv(index=False).encode("utf-8"),
            file_name="seeds_reviewed.csv",
            mime="text/csv",
            width="stretch",
        )
    with c_rb:
        if st.button("Rebuild dataset.csv & run validate_dataset.py", width="stretch"):
            p1 = subprocess.run([sys.executable, "src/build_dataset.py"], cwd=ROOT, capture_output=True, text=True)
            p2 = subprocess.run([sys.executable, "src/validate_dataset.py", "data/processed/dataset.csv"],
                                cwd=ROOT, capture_output=True, text=True)
            st.code((p1.stdout or "") + (p1.stderr or "") + "\n--- validate_dataset.py ---\n" + (p2.stdout or "") + (p2.stderr or ""))
            st.caption("Note: if you changed any labels, re-run Stages 2–6 scripts/notebooks afterwards so metrics reflect the updated labels.")

    with st.expander("Recently reviewed rows"):
        rev = df[df["annotator"].str.strip() != ""]
        if len(rev) == 0:
            st.caption("No rows reviewed yet.")
        else:
            st.dataframe(rev[["row_id", "seed_id", "text", "label_intended", "label", "flag", "oos_subtype", "annotator", "date"]].tail(50),
                         hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="Hinglish Campus Intent Classifier", layout="wide")
    st.title("Hinglish Campus Helpdesk Intent Classification")
    st.caption("UCS551 Mini Project — Devanagari, Romanized, English, and code-mixed queries (7 intents). "
               "Data is synthetic (SRC07 + SRC06) with unverified drafting labels.")

    bundle = load_bundle()

    with st.sidebar:
        st.header("Controls")
        selected_model = st.selectbox("Primary model", ALL_MODELS, index=0)
        threshold = st.slider("Fallback confidence threshold (τ)", 0.15, 0.90, 0.40, 0.05,
                              help="Queries whose top class probability falls below τ are flagged as low-confidence "
                                   "and routed to out_of_scope / human helpdesk. Val-selected τ for LR = 0.40.")
        st.divider()
        st.markdown(f"**Canonical split (`splits.csv`)**  \n"
                    f"Train: `{bundle['n_train']}` rows  \n"
                    f"Val: `{bundle['n_val']}` rows  \n"
                    f"Test: `{bundle['n_test']}` rows (`168` seeds)")
        st.caption("Models here are fit on train only (ES uses val only). Test split stays untouched.")

    t1, t2, t3, t4, t5, t6 = st.tabs([
        "Live Classifier",
        "Results & Benchmarks",
        "Robustness & Diagnostics",
        "Figures & Error Analysis",
        "Report & Docs",
        "Annotation Review",
    ])

    # -------------------------------------------------------- Tab 1: Live Classifier
    with t1:
        st.subheader("Try a campus helpdesk query")
        st.write("Pick a quick example or type your own Hinglish, Devanagari, or English query:")
        if "query_input" not in st.session_state:
            st.session_state["query_input"] = EXAMPLES[0][1]

        btn_cols = st.columns(3)
        for i, (label, text) in enumerate(EXAMPLES):
            if btn_cols[i % 3].button(label, key=f"ex_{i}", width="stretch"):
                st.session_state["query_input"] = text

        raw_query = st.text_input("Query", key="query_input", placeholder="e.g., mess fees kab tak bharni hai?")

        if st.button("Classify query", type="primary") or raw_query != "":
            try:
                res = predict_one(bundle, raw_query, threshold=threshold)
                p = res["preds"][selected_model]

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Predicted intent", p["label"])
                c2.metric("Confidence" if p["conf"] is not None else "Score type",
                          f"{p['conf']:.3f}" if p["conf"] is not None else "OvR margin")
                c3.metric("Script / tokens", f"{res['script']} ({len(res['tokens'])} tok)")
                c4.metric("Chi2-2000 active features", f"{res['chi2_nnz']}")

                if p["conf"] is not None and p["conf"] < threshold:
                    st.warning(f"Low confidence ({p['conf']:.3f} < τ={threshold:.2f}) — fallback routing suggests **out_of_scope / human helpdesk**.")
                if res["script"] == "devanagari" and res["chi2_nnz"] <= 5:
                    st.info(f"Devanagari sparsity note: only **{res['chi2_nnz']}** of 2,000 `Chi2` features matched this query "
                            "(95.4% of Devanagari char n-grams were dropped during feature selection). "
                            "Sparse ML models (LR/SVM, 13,113 features) retain full Devanagari coverage.")

                st.caption(f"Normalized: `{res['norm']}`  |  OOV tokens vs train: `{res['oov'] if res['oov'] else 'none'}`")

                left, right = st.columns([1.05, 1.0])
                with left:
                    st.markdown(f"**{selected_model} — per-class {'probabilities' if p['score_type'] == 'probability' else 'OvR decision margins'}**")
                    score_df = pd.DataFrame({"intent": LABELS, "score": p["scores"]}).set_index("intent")
                    st.bar_chart(score_df)
                with right:
                    st.markdown("**All 8 models side by side**")
                    rows = []
                    for m in ALL_MODELS:
                        pm = res["preds"][m]
                        rows.append({
                            "Model": m,
                            "Prediction": pm["label"],
                            "Confidence": f"{pm['conf']:.3f}" if pm["conf"] is not None else "margin",
                            "Routed (τ)": pm["routed"],
                        })
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

            except InvalidQuery as e:
                st.error(f"Query rejected before inference — `{e}`")

        with st.expander("Batch classify multiple queries"):
            batch_default = "\n".join([
                "admission form kab aayega?",
                "hostel fees kitni hai?",
                "परीक्षा कब से शुरू हो रही है",
                "placement eligibility criteria",
                "😀😀",
                "scholarship status kaise check karein",
            ])
            batch_txt = st.text_area("One query per line", value=batch_default, height=140)
            if st.button("Run batch"):
                brows = []
                for line in batch_txt.splitlines():
                    try:
                        r = predict_one(bundle, line, threshold=threshold)
                        pm = r["preds"][selected_model]
                        brows.append({
                            "query": line,
                            "status": "ok",
                            "script": r["script"],
                            "prediction": pm["label"],
                            "confidence": round(pm["conf"], 3) if pm["conf"] is not None else None,
                            "routed": pm["routed"],
                            "chi2_nnz": r["chi2_nnz"],
                        })
                    except InvalidQuery as e:
                        brows.append({"query": line, "status": f"rejected: {e}", "script": "",
                                      "prediction": "", "confidence": None, "routed": "", "chi2_nnz": 0})
                bdf = pd.DataFrame(brows)
                st.dataframe(bdf, hide_index=True, width="stretch")
                st.download_button("Download batch results (CSV)", bdf.to_csv(index=False),
                                   file_name="batch_predictions.csv", mime="text/csv")

    # -------------------------------------------------------- Tab 2: Results & Benchmarks
    with t2:
        stats = load_json("results/dataset_stats.json")
        leak = load_json("results/leakage.json")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total rows", f"{stats['rows']:,}")
        k2.metric("Unique seed groups", f"{stats['seed_groups']:,}")
        k3.metric("Generated variants", f"{stats['variant_share'] * 100:.1f}%")
        k4.metric("Cross-split leaks", str(leak["seed_ids_in_more_than_one_split"] + leak["normalised_texts_in_more_than_one_split"]))

        st.subheader("Final untouched test set (Stage 6 / Task 9)")
        eval_view = st.radio("Test view", ["Clean test (168 seeds)", "Perturbed test (601 rows)"], horizontal=True)
        res_df = load_csv("results/stage6/final_results.csv")
        if eval_view.startswith("Clean"):
            cols = ["model", "val_macro_f1_mean", "clean_accuracy", "clean_precision_macro", "clean_recall_macro",
                    "clean_macro_f1", "clean_macro_f1_std", "clean_weighted_f1", "clean_ovr_auc", "train_time_s", "inference_ms_per_query"]
        else:
            cols = ["model", "val_macro_f1_mean", "pert_accuracy", "pert_precision_macro", "pert_recall_macro",
                    "pert_macro_f1", "pert_macro_f1_std", "pert_weighted_f1", "pert_ovr_auc", "train_time_s", "inference_ms_per_query"]
        st.dataframe(res_df[cols].round(4), hide_index=True, width="stretch")
        st.caption("DNN rows report mean ± std over seeds 42/43/44. SVM OvR AUC uses decision margins; other models use probabilities. "
                   "Clean test has only 168 seeds (22–25 per class), so small gaps are sampling noise.")

        with st.expander("Paired group-bootstrap differences vs SVM (test set)"):
            st.dataframe(load_csv("results/stage6/paired_bootstrap_vs_svm.csv").round(4), hide_index=True, width="stretch")

        c_a, c_b = st.columns(2)
        with c_a:
            st.subheader("Stage 3 — ML CV vs Val")
            st.dataframe(load_csv("results/ml_summary.csv")[
                ["model", "cv_macro_f1_mean", "cv_macro_f1_std", "val_macro_f1", "default_val_macro_f1", "train_fit_s"]
            ].round(4), hide_index=True, width="stretch")
        with c_b:
            st.subheader("Stage 5 — Task 7 Top-5 Confirmed (3 seeds)")
            st.dataframe(load_csv("results/tuning/confirm_summary.csv")[
                ["rank_confirmed", "trial", "val_f1_mean", "val_f1_std", "layers", "neurons", "lr", "batch_size", "epochs", "optimizer", "activation", "init"]
            ].round(4), hide_index=True, width="stretch")

        with st.expander("Stage 4 — Optimiser comparison (validation, 3 seeds)"):
            st.dataframe(load_csv("results/dnn/main_summary_mean_std.csv"), width="stretch")
        with st.expander("Stage 5 — Task 8 regularisation summary (54 runs, validation)"):
            st.dataframe(load_csv("results/regularization/reg_summary.csv")[
                ["family", "setting", "final_train_macro_f1_mean", "final_val_macro_f1_mean", "final_val_macro_f1_std",
                 "final_val_loss_mean", "gen_gap_f1_mean", "epochs_run_mean", "n_updates_mean", "train_time_s_mean"]
            ].round(4), hide_index=True, width="stretch")

    # -------------------------------------------------------- Tab 3: Robustness & Diagnostics
    with t3:
        st.subheader("Key diagnostic: Devanagari feature loss under Chi2-2000")
        diag = load_json("results/stage6/chi2_script_diagnostic.json")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Devanagari vocab dropped", f"{diag['devanagari_features_dropped_pct'] * 100:.1f}%",
                  f"{diag['chi2_devanagari_features']} / {diag['full_devanagari_features']} kept")
        d2.metric("Mean nnz (clean Dev)", f"{diag['clean_test_nnz']['devanagari']['chi2_nnz_mean']:.1f}",
                  f"from {diag['clean_test_nnz']['devanagari']['full_nnz_mean']:.1f} full")
        d3.metric("All-zero Dev test seeds", f"{diag['clean_test_nnz']['devanagari']['chi2_all_zero_rows']} / 42")
        d4.metric("DNN-Best: Rom vs Dev acc",
                  f"{diag['clean_script_accuracy']['DNN-Best']['romanized']:.3f} vs {diag['clean_script_accuracy']['DNN-Best']['devanagari']:.3f}")

        st.dataframe(pd.DataFrame(diag["clean_script_accuracy"]).T.round(3), width="stretch")

        st.subheader("(a) Cross-script transfer (exploratory; scripts not unified)")
        st.dataframe(load_csv("results/stage6/robustness_cross_script.csv")[
            ["direction", "model", "eval_set", "n_train_seeds", "n_test_seeds", "accuracy", "macro_f1", "exploratory"]
        ].round(4), hide_index=True, width="stretch")

        st.subheader("(b) Word vs character features (TF-IDF)")
        wc = load_csv("results/stage6/robustness_word_vs_char.csv")
        st.dataframe(wc[(wc.kind == "tfidf") & (wc.slice.isin(["clean_all", "code_mixed_clean", "spellvar_auto", "english_clean", "hindi_clean"]))].round(4),
                     hide_index=True, width="stretch")

        st.subheader("(c) Subgroup accuracy (clean test seeds)")
        sub = load_csv("results/stage6/robustness_subgroups.csv")
        sc = sub[(sub.eval_set == "clean") & (sub.model.isin(["SVM", "Logistic Regression", "DNN-Best", "DNN-Adam-Reg (supp.)"]))]
        st.dataframe(sc.pivot_table(index=["subgroup_type", "subgroup", "n_rows", "n_seed_groups", "exploratory"],
                                    columns="model", values="accuracy").round(3), width="stretch")

        st.subheader("(d) Synthetic perturbations (eval-only, independent of spell_map)")
        pert = load_csv("results/stage6/robustness_perturbations.csv")
        st.dataframe(pert.pivot_table(index=["perturbation", "label"], columns="model", values="macro_f1").round(3), width="stretch")

        c_o, c_e = st.columns(2)
        with c_o:
            st.subheader("(e) OOS confidence threshold (τ picked on val)")
            st.dataframe(load_csv("results/stage6/oos_selected_threshold.csv")[
                ["model", "selected_tau_val", "eval_set", "coverage", "selective_accuracy", "routed_macro_f1", "oos_auc_p_oos"]
            ].round(3), hide_index=True, width="stretch")
        with c_e:
            st.subheader("(f) External FAQ check (SRC08, n=139 deduped)")
            st.dataframe(load_csv("results/stage6/external_eval_results.csv")[
                ["model", "accuracy", "macro_f1_6class", "predicted_oos"]
            ].round(3), hide_index=True, width="stretch")
            st.caption("English-only, keyword-rule labels (circular), no out_of_scope, fees n=7.")

    # -------------------------------------------------------- Tab 4: Figures & Error Analysis
    with t4:
        st.subheader("Project figures (01–26)")
        grp = st.selectbox("Stage", list(FIGURE_GROUPS.keys()), index=4)
        fig_name = st.selectbox("Figure", FIGURE_GROUPS[grp])
        fig_path = RESULTS / "figures" / fig_name
        if fig_path.exists():
            st.image(str(fig_path), caption=fig_name, width="stretch")
        else:
            st.warning(f"Missing figure: {fig_path}")

        st.divider()
        st.subheader("Error analysis — all 40 clean test errors (read-only)")
        errs = load_csv("results/stage6/error_analysis_categorized.csv")
        fc1, fc2 = st.columns(2)
        causes = fc1.multiselect("Filter by cause", sorted(errs["cause"].unique()), default=sorted(errs["cause"].unique()))
        scripts = fc2.multiselect("Filter by script", sorted(errs["script_type"].unique()), default=sorted(errs["script_type"].unique()))
        filt = errs[errs["cause"].isin(causes) & errs["script_type"].isin(scripts)]
        st.caption(f"Showing {len(filt)} of {len(errs)} unique clean-test errors (SVM wrong: {int(errs.svm_wrong.sum())}, DNN-Best wrong: {int(errs.dnn_wrong.sum())}).")
        st.dataframe(filt[["text", "script_type", "label", "pred_svm", "pred_lr", "pred_dnn_best", "chi2_nnz", "cause", "note"]],
                     hide_index=True, width="stretch")

    # -------------------------------------------------------- Tab 5: Report & Docs
    with t5:
        doc_choice = st.selectbox("Document", [
            "docs/report.md",
            "docs/requirements_matrix.md",
            "docs/annotation_guide.md",
            "docs/ethics_privacy.md",
            "README.md",
        ])
        st.markdown(load_text(doc_choice))

    # -------------------------------------------------------- Tab 6: Annotation Review
    with t6:
        _render_annotation_tab()


if __name__ == "__main__":
    main()

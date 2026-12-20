"""Stage 4 experiment runner (Task 6): six optimisers, same architecture / initial weights / partitions.

Uses ONLY the train and val splits (the test split is never loaded into a matrix here).
CLI (from src/):  python dnn_experiments.py sweep "<optimizer>" | main "<optimizer>" | bgd_ext | all-sweep | all-main
Outputs in results/dnn/: sweep_<slug>.csv (+ sweep_hist_<slug>.csv), main_<slug>.csv (+ main_hist_<slug>.csv), bgd_ext.csv (+ bgd_ext_hist.csv)
"""
import sys
import time
import platform

import numpy as np
import pandas as pd

import dnn
import optimizers as O
import features as F
from schema import LABELS, RESULTS, RANDOM_SEED
from splits import load_dataset

OUT = RESULTS / "dnn"
OUT.mkdir(parents=True, exist_ok=True)

CFG = dict(hidden=(64, 32), activation="relu", init="he", epochs=50, batch_size=32, momentum=0.9,
           lr_grid=[0.1, 0.01, 0.001, 0.0001], seeds=[42, 43, 44], dtype="float32",
           features="tfidf char_wb 2-5, Chi2 top-2000 (fitted on train only)")
OPT_NAMES = ["Batch GD", "SGD", "Mini-Batch GD", "Momentum", "RMSProp", "Adam"]
THRESH_TRAIN_LOSS, THRESH_VAL_F1 = 0.5, 0.70


def slug(name):
    return name.lower().replace(" ", "_").replace("-", "")


_DATA = {}


def load_xy():
    """Dense float32 train/val matrices (train+val only) and integer labels."""
    if _DATA:
        return _DATA
    df = load_dataset()
    f = F.build_features(df, "tfidf", "char", "chi2", 2000)
    lab = {l: i for i, l in enumerate(LABELS)}
    tr, va = df[df.split == "train"], df[df.split == "val"]
    _DATA.update(Xtr=f["train"].toarray().astype(np.float32), ytr=tr.label.map(lab).to_numpy(),
                 Xva=f["val"].toarray().astype(np.float32), yva=va.label.map(lab).to_numpy(),
                 val_is_variant=va.is_variant.to_numpy())
    return _DATA


def history_frame(H, run_id):
    d = pd.DataFrame({k: v for k, v in H.items() if k != "meta"})
    d.insert(0, "run_id", run_id)
    return d


def summarise(H, net, d, extra):
    m, hist = H["meta"], pd.DataFrame({k: v for k, v in H.items() if k != "meta"})
    ok = hist.dropna(subset=["val_loss"])
    row = dict(extra)
    row.update(batch_size=m["batch_size"], epochs_requested=m["epochs_requested"], epochs_run=m["epochs_run"],
               n_updates=m["n_updates"], train_time_s=round(m["train_time_s"], 3), eval_time_s=round(m["eval_time_s"], 3),
               ms_per_update=round(1000 * m["train_time_s"] / max(m["n_updates"], 1), 4), diverged=m["diverged"])
    if len(ok):
        last, b_loss, b_f1 = ok.iloc[-1], ok.loc[ok.val_loss.idxmin()], ok.loc[ok.val_macro_f1.idxmax()]
        tl = hist.train_loss.to_numpy()
        diffs = np.diff(tl[np.isfinite(tl)])
        row.update(final_train_loss=last.train_loss, final_train_acc=last.train_acc, final_val_loss=last.val_loss,
                   final_val_acc=last.val_acc, final_val_macro_f1=last.val_macro_f1,
                   best_val_loss=b_loss.val_loss, best_val_loss_epoch=int(b_loss.epoch), best_val_macro_f1=b_f1.val_macro_f1,
                   best_val_macro_f1_epoch=int(b_f1.epoch))
        for tag, col, thr, below in [("trainloss", "train_loss", THRESH_TRAIN_LOSS, True), ("valf1", "val_macro_f1", THRESH_VAL_F1, False)]:
            hit = ok[ok[col] <= thr] if below else ok[ok[col] >= thr]
            if len(hit):
                h = hit.iloc[0]
                row.update({f"epochs_to_{tag}": int(h.epoch), f"updates_to_{tag}": int(h.updates), f"seconds_to_{tag}": round(h.train_s, 3)})
            else:
                row.update({f"epochs_to_{tag}": np.nan, f"updates_to_{tag}": np.nan, f"seconds_to_{tag}": np.nan})
        row.update(train_loss_increase_epochs=int((diffs > 0).sum()), max_train_loss_jump=float(diffs.max()) if len(diffs) else 0.0,
                   val_f1_std_last10=float(ok.val_macro_f1.tail(10).std(ddof=0)))
        pred = net.predict(d["Xva"])
        clean = ~d["val_is_variant"]
        row["final_val_clean_macro_f1"] = dnn.macro_f1(d["yva"][clean], pred[clean], len(LABELS))
    return row


def run_one(name, lr, seed, epochs=None, bs=None, eval_every=1, tag=""):
    d = load_xy()
    epochs = epochs or CFG["epochs"]
    bs = bs or CFG["batch_size"]
    net = dnn.DNN(d["Xtr"].shape[1], len(LABELS), CFG["hidden"], CFG["activation"], CFG["init"], seed=seed)
    init_hash = net.param_hash()                       # same seed -> identical initial weights for every optimiser
    kw = dict(beta=CFG["momentum"]) if name == "Momentum" else {}
    opt = O.make_optimizer(name, lr, batch_size=bs, **kw)
    H = dnn.fit(net, d["Xtr"], d["ytr"], d["Xva"], d["yva"], opt, epochs, seed=seed, eval_every=eval_every)
    extra = dict(optimizer=name, lr=lr, seed=seed, hidden=str(CFG["hidden"]), activation=CFG["activation"], init=CFG["init"],
                 momentum=CFG["momentum"] if name == "Momentum" else np.nan, dtype=CFG["dtype"], init_hash=init_hash, tag=tag,
                 n_params=net.n_params(), n_train=len(d["ytr"]), env=f"python {platform.python_version()} numpy {np.__version__} 1 CPU")
    return H, summarise(H, net, d, extra)


def _load_partial(sf, hf):
    if sf.exists() and hf.exists():
        return pd.read_csv(sf).to_dict("records"), [pd.read_csv(hf)]
    return [], []


def sweep(name):
    """Resumable (each learning rate is written as soon as it finishes)."""
    t0 = time.perf_counter()
    sf, hf = OUT / f"sweep_{slug(name)}.csv", OUT / f"sweep_hist_{slug(name)}.csv"
    rows, hists = _load_partial(sf, hf)
    done = {r["lr"] for r in rows}
    for lr in CFG["lr_grid"]:
        if lr in done:
            continue
        H, row = run_one(name, lr, RANDOM_SEED, tag="lr_sweep")
        rid = f"{slug(name)}_lr{lr}_s{RANDOM_SEED}"
        row["run_id"] = rid
        rows.append(row); hists.append(history_frame(H, rid))
        pd.DataFrame(rows).to_csv(sf, index=False); pd.concat(hists).to_csv(hf, index=False)
        print(f"  {name:14s} lr={lr:<7} updates={row['n_updates']:5d} train {row['train_time_s']:6.1f}s  best val loss {row.get('best_val_loss', float('nan')):.4f} "
              f"(ep {row.get('best_val_loss_epoch')}) final val F1 {row.get('final_val_macro_f1', float('nan')):.3f} diverged={row['diverged']}")
    print(f"{name}: sweep wall {time.perf_counter() - t0:.1f}s")


def select_lr(name):
    s = pd.read_csv(OUT / f"sweep_{slug(name)}.csv")
    s = s[~s.diverged].dropna(subset=["best_val_loss"])
    return float(s.loc[s.best_val_loss.idxmin(), "lr"])          # selection rule: lowest best-epoch validation loss


def main(name):
    lr = select_lr(name)
    rows, hists = [], []
    for seed in CFG["seeds"]:
        H, row = run_one(name, lr, seed, tag="main")
        rid = f"{slug(name)}_lr{lr}_s{seed}"
        row["run_id"] = rid
        rows.append(row); hists.append(history_frame(H, rid))
        print(f"  {name:14s} lr={lr} seed={seed} updates={row['n_updates']} train {row['train_time_s']:.1f}s final val loss {row['final_val_loss']:.4f} F1 {row['final_val_macro_f1']:.3f}")
    pd.DataFrame(rows).to_csv(OUT / f"main_{slug(name)}.csv", index=False)
    pd.concat(hists).to_csv(OUT / f"main_hist_{slug(name)}.csv", index=False)


def bgd_ext(updates_target=None):
    """Supplementary: Batch GD given the SAME NUMBER OF UPDATES as 30 epochs of mini-batch GD (matched-update comparison)."""
    n = len(load_xy()["ytr"])
    target = updates_target or CFG["epochs"] * int(np.ceil(n / CFG["batch_size"]))
    sf, hf = OUT / "bgd_ext.csv", OUT / "bgd_ext_hist.csv"
    rows, hists = _load_partial(sf, hf)
    done = {r["lr"] for r in rows}
    for lr in CFG["lr_grid"][:3]:                                  # 0.1, 0.01, 0.001 (0.0001 is far too slow for this budget)
        if lr in done:
            continue
        H, row = run_one("Batch GD", lr, RANDOM_SEED, epochs=target, eval_every=20, tag="bgd_matched_updates")
        row["run_id"] = f"batchgd_ext_lr{lr}"
        rows.append(row); hists.append(history_frame(H, row["run_id"]))
        pd.DataFrame(rows).to_csv(sf, index=False); pd.concat(hists).to_csv(hf, index=False)
        print(f"  Batch GD matched updates={row['n_updates']} lr={lr} train {row['train_time_s']:.1f}s best val loss {row['best_val_loss']:.4f} final F1 {row['final_val_macro_f1']:.3f}")


if __name__ == "__main__":
    cmd, arg = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    if cmd == "sweep":
        sweep(arg)
    elif cmd == "main":
        main(arg)
    elif cmd == "bgd_ext":
        bgd_ext()
    elif cmd == "all-sweep":
        [sweep(n) for n in OPT_NAMES]
    elif cmd == "all-main":
        [main(n) for n in OPT_NAMES]
    else:
        raise SystemExit(__doc__)

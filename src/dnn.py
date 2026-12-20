# %% [markdown]
# ## Part B. Fully connected DNN from scratch (Task 5), NumPy + standard library only
# Contents: activations (sigmoid, tanh, ReLU, Leaky ReLU), weight initialisation (random, Xavier, He), softmax + categorical cross-entropy,
# matrix-form forward propagation, **manual** backpropagation, L1/L2 penalties and inverted dropout (used in Stage 5), mini-batch training with
# shuffling, early stopping, prediction, per-epoch monitoring, and a numerical gradient checker.
# Conventions: `X` is `(n_samples, n_features)`; `y` is an integer class vector; layer `l` computes `Z = A_prev @ W + b`.
# The total loss is `mean cross-entropy + (l2/2) * sum(W^2) + l1 * sum(|W|)` (weights only, biases are not penalised).

# %%
"""Scratch fully connected DNN. Imports: standard library + NumPy only (enforced by tests/test_dnn.py)."""
import hashlib
import time

import numpy as np

LEAKY_ALPHA = 0.01

# %% [markdown]
# ### B1. Activation functions and their derivatives

# %%
def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))           # exact and overflow-free


class Activation:
    """forward(z) -> a ;  grad(z, a) -> da/dz (elementwise)."""

    def __init__(self, name):
        if name not in ("sigmoid", "tanh", "relu", "leaky_relu"):
            raise ValueError(f"unknown activation {name!r}")
        self.name = name

    def forward(self, z):
        n = self.name
        if n == "sigmoid":
            return _sigmoid(z)
        if n == "tanh":
            return np.tanh(z)
        if n == "relu":
            return np.maximum(z, 0)
        return np.where(z > 0, z, LEAKY_ALPHA * z)

    def grad(self, z, a):
        n = self.name
        if n == "sigmoid":
            return a * (1.0 - a)
        if n == "tanh":
            return 1.0 - a * a
        if n == "relu":
            return (z > 0).astype(z.dtype)
        return np.where(z > 0, 1.0, LEAKY_ALPHA).astype(z.dtype)

# %% [markdown]
# ### B2. Weight initialisation
# * `random`: N(0, 0.01^2), a small fixed scale that ignores the layer width;
# * `xavier` (Glorot, normal variant): N(0, 2/(fan_in+fan_out));
# * `he`: N(0, 2/fan_in).
# Biases start at 0.

# %%
def init_weights(fan_in, fan_out, method, rng, dtype=np.float32):
    if method == "random":
        std = 0.01
    elif method == "xavier":
        std = np.sqrt(2.0 / (fan_in + fan_out))
    elif method == "he":
        std = np.sqrt(2.0 / fan_in)
    else:
        raise ValueError(f"unknown init {method!r}")
    return (rng.standard_normal((fan_in, fan_out)) * std).astype(dtype)

# %% [markdown]
# ### B3. Softmax, categorical cross-entropy and metrics

# %%
def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)  # shift for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(logits, y):
    """Mean categorical cross-entropy computed from logits with log-sum-exp (no log(0))."""
    m = logits.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(logits - m).sum(axis=1))
    return float(np.mean(lse - logits[np.arange(len(y)), y]))


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def macro_f1(y_true, y_pred, n_classes):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    f1 = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        d = 2 * tp + fp + fn
        f1.append(0.0 if d == 0 else 2 * tp / d)
    return float(np.mean(f1))

# %% [markdown]
# ### B4. The network: forward pass, manual backward pass, regularisation hooks
# `forward` keeps, for every layer, the input, the pre-activation `Z`, the activation `A` and the inverted-dropout mask.
# With inverted dropout the kept units are scaled by `1/keep` **during training**, so inference needs no rescaling.
# Backward pass for softmax + cross-entropy: `dZ_L = (P - onehot(y)) / m`; then for each layer `dW = A_prev^T dZ (+ l2*W + l1*sign(W))`,
# `db = sum(dZ)`, `dA_prev = dZ W^T`, multiplied by the dropout mask and by the activation derivative.

# %%
class DNN:
    def __init__(self, n_in, n_out, hidden=(64, 32), activation="relu", init="he",
                 l1=0.0, l2=0.0, dropout=0.0, seed=42, dtype=np.float32):
        self.sizes = [int(n_in), *[int(h) for h in hidden], int(n_out)]
        self.n_classes = int(n_out)
        self.act = Activation(activation)
        self.init_method, self.l1, self.l2, self.dropout = init, float(l1), float(l2), float(dropout)
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.dtype, self.seed = dtype, seed
        rng = np.random.default_rng(seed)
        self.W = [init_weights(a, b, init, rng, dtype) for a, b in zip(self.sizes[:-1], self.sizes[1:])]
        self.b = [np.zeros(b, dtype=dtype) for b in self.sizes[1:]]

    # ---- parameters as one flat list [W0, b0, W1, b1, ...]; the arrays are updated IN PLACE by the optimisers
    @property
    def params(self):
        out = []
        for W, b in zip(self.W, self.b):
            out += [W, b]
        return out

    def n_params(self):
        return int(sum(p.size for p in self.params))

    def get_params(self):
        return [p.copy() for p in self.params]

    def set_params(self, values):
        for p, v in zip(self.params, values):
            p[...] = v

    def param_hash(self):
        h = hashlib.sha256()
        for p in self.params:
            h.update(np.ascontiguousarray(p).tobytes())
        return h.hexdigest()[:16]

    # ---- forward propagation
    def sample_masks(self, m, rng):
        """One inverted-dropout mask per hidden layer: Bernoulli(keep) / keep."""
        if self.dropout == 0.0:
            return [None] * (len(self.W) - 1)
        keep = 1.0 - self.dropout
        return [((rng.random((m, h)) < keep) / keep).astype(self.dtype) for h in self.sizes[1:-1]]

    def forward(self, X, train=False, masks=None, rng=None):
        """Returns (logits, cache). Dropout is applied only when train=True."""
        cache, A = [], X
        n_hidden = len(self.W) - 1
        if train and self.dropout > 0.0 and masks is None:
            masks = self.sample_masks(len(X), rng if rng is not None else np.random.default_rng())
        for l in range(n_hidden):
            Z = A @ self.W[l] + self.b[l]
            Aact = self.act.forward(Z)
            mask = masks[l] if (train and masks is not None) else None
            Aout = Aact * mask if mask is not None else Aact
            cache.append((A, Z, Aact, mask))
            A = Aout
        logits = A @ self.W[-1] + self.b[-1]
        cache.append((A, None, None, None))
        return logits, cache

    # ---- loss and manual back-propagation
    def penalty(self):
        pen = 0.0
        for W in self.W:
            if self.l2:
                pen += 0.5 * self.l2 * float(np.sum(W * W, dtype=np.float64))
            if self.l1:
                pen += self.l1 * float(np.sum(np.abs(W), dtype=np.float64))
        return pen

    def loss_and_grads(self, X, y, train=True, masks=None, rng=None, need_grads=True):
        """Returns (total_loss, data_loss, grads) with grads aligned with `self.params`."""
        logits, cache = self.forward(X, train=train, masks=masks, rng=rng)
        data_loss = cross_entropy(logits, y)
        total = data_loss + self.penalty()
        if not need_grads:
            return total, data_loss, None
        m = len(y)
        dZ = softmax(logits)
        dZ[np.arange(m), y] -= 1.0
        dZ /= m
        grads = [None] * (2 * len(self.W))
        for l in range(len(self.W) - 1, -1, -1):
            A_in = cache[l][0]
            dW = A_in.T @ dZ
            if self.l2:
                dW += self.l2 * self.W[l]
            if self.l1:
                dW += self.l1 * np.sign(self.W[l])
            grads[2 * l], grads[2 * l + 1] = dW, dZ.sum(axis=0)
            if l > 0:
                dA = dZ @ self.W[l].T                       # gradient w.r.t. the (post-dropout) output of layer l-1
                _, Zp, Ap, maskp = cache[l - 1]
                if maskp is not None:
                    dA = dA * maskp                         # dropout: gradient flows only through kept units, scaled by 1/keep
                dZ = dA * self.act.grad(Zp, Ap)
        return total, data_loss, grads

    # ---- prediction
    def predict_proba(self, X, batch=1024):
        out = [softmax(self.forward(X[i:i + batch], train=False)[0]) for i in range(0, len(X), batch)]
        return np.vstack(out)

    def predict(self, X, batch=1024):
        return self.predict_proba(X, batch).argmax(axis=1)

    def evaluate(self, X, y, batch=1024):
        """Eval-mode (no dropout) data loss, accuracy and macro-F1."""
        logits = np.vstack([self.forward(X[i:i + batch], train=False)[0] for i in range(0, len(X), batch)])
        pred = logits.argmax(axis=1)
        return cross_entropy(logits, y), accuracy(y, pred), macro_f1(y, pred, self.n_classes)

# %% [markdown]
# ### B5. Mini-batch training loop with shuffling, monitoring and early stopping
# Each epoch draws a fresh random permutation of the training rows (`np.random.default_rng(seed)`; the same seed gives the **same batch order** to every
# optimiser that uses the same batch size) and cuts it into batches of `optimizer.batch_size(n)`. After every epoch the network is evaluated in eval mode
# (no dropout) on the full training set and on the validation set. Only the update loop is timed as `train_s`; the monitoring forward passes are timed separately as `eval_s`.
# Early stopping (optional): stop when the monitored validation quantity has not improved by `min_delta` for `patience` evaluated epochs, then restore the best weights.

# %%
def fit(net, X, y, X_val, y_val, optimizer, epochs, seed=42, eval_every=1, early_stopping=None, verbose=0):
    """Train `net` in place. Returns a history dict. `early_stopping` = dict(patience=int, min_delta=float, monitor='val_loss'|'val_macro_f1', restore_best=True)."""
    n = len(X)
    bs = optimizer.batch_size(n)
    rng = np.random.default_rng(seed)
    drop_rng = np.random.default_rng(seed + 10_000)
    optimizer.init(net.params)
    keys = ["epoch", "updates", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1",
            "batch_loss_mean", "train_s", "eval_s"]
    H = {k: [] for k in keys}
    train_s = eval_s = 0.0
    es = early_stopping
    best, best_epoch, best_params, bad = None, 0, None, 0
    diverged, stopped_early = False, False
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        perm = rng.permutation(n)
        run_loss, n_batches = 0.0, 0
        for start in range(0, n, bs):
            idx = perm[start:start + bs]
            xb, yb = (X, y) if bs >= n else (X[idx], y[idx])
            total, _, grads = net.loss_and_grads(xb, yb, train=True, rng=drop_rng)
            optimizer.step(net.params, grads)
            run_loss += total
            n_batches += 1
        train_s += time.perf_counter() - t0
        if not np.isfinite(run_loss):
            diverged = True
            H["epoch"].append(ep); H["updates"].append(optimizer.n_updates)
            for k in keys[2:]:
                H[k].append(float("nan"))
            H["train_s"][-1] = train_s; H["eval_s"][-1] = eval_s
            break
        if ep % eval_every == 0 or ep == epochs:
            t1 = time.perf_counter()
            tl, ta, _ = net.evaluate(X, y)
            vl, va, vf = net.evaluate(X_val, y_val)
            eval_s += time.perf_counter() - t1
            for k, v in zip(keys, [ep, optimizer.n_updates, tl, ta, vl, va, vf, run_loss / n_batches, train_s, eval_s]):
                H[k].append(v)
            if verbose and (ep % verbose == 0 or ep == 1):
                print(f"epoch {ep:4d} | train loss {tl:.4f} acc {ta:.3f} | val loss {vl:.4f} acc {va:.3f} f1 {vf:.3f} | {train_s:.1f}s")
            if es is not None:
                score = vl if es.get("monitor", "val_loss") == "val_loss" else -vf
                if best is None or score < best - es.get("min_delta", 0.0):
                    best, best_epoch, bad = score, ep, 0
                    if es.get("restore_best", True):
                        best_params = net.get_params()
                else:
                    bad += 1
                    if bad >= es.get("patience", 10):
                        stopped_early = True
                        break
    if es is not None and es.get("restore_best", True) and best_params is not None:
        net.set_params(best_params)
    H["meta"] = dict(optimizer=optimizer.name, lr=optimizer.lr, batch_size=int(bs), epochs_requested=int(epochs),
                     epochs_run=int(H["epoch"][-1]) if H["epoch"] else 0, n_updates=int(optimizer.n_updates),
                     train_time_s=train_s, eval_time_s=eval_s, diverged=diverged, stopped_early=stopped_early,
                     best_epoch=int(best_epoch), seed=int(seed), early_stopping=es)
    return H

# %% [markdown]
# ### B6. Numerical gradient check
# Central differences `(L(w+h) - L(w-h)) / 2h` for **every** parameter, compared with the manual gradient through the relative error
# `||g_num - g_ana|| / (||g_num|| + ||g_ana||)`. Run it in float64 on a tiny network. With dropout, a fixed mask is passed so the loss is a deterministic function of the weights.

# %%
def gradient_check(net, X, y, h=1e-5, masks=None, train=False):
    """Returns a list of (parameter index, relative error, max abs difference). `net` should be float64."""
    _, _, grads = net.loss_and_grads(X, y, train=train, masks=masks)
    results = []
    for k, (p, g) in enumerate(zip(net.params, grads)):
        num = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = p[i]
            p[i] = old + h
            lp = net.loss_and_grads(X, y, train=train, masks=masks, need_grads=False)[0]
            p[i] = old - h
            lm = net.loss_and_grads(X, y, train=train, masks=masks, need_grads=False)[0]
            p[i] = old
            num[i] = (lp - lm) / (2 * h)
        denom = np.linalg.norm(num) + np.linalg.norm(g)
        rel = 0.0 if denom == 0 else float(np.linalg.norm(num - g) / denom)
        results.append((k, rel, float(np.max(np.abs(num - g)))))
    return results

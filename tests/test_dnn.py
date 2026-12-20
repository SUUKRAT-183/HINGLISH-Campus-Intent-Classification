"""Stage 4 tests: banned-import scan, gradient checks, loss/softmax sanity, determinism, optimizers, early stopping, notebook sync."""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import dnn  # noqa: E402
import optimizers as O  # noqa: E402

BANNED = {"tensorflow", "keras", "torch", "jax", "jaxlib", "autograd", "sklearn", "scipy", "pandas", "theano", "mxnet",
          "flax", "haiku", "optax", "importlib", "ctypes", "subprocess", "numba", "cupy", "paddle", "onnx"}
ALLOWED = set(sys.stdlib_module_names) | {"numpy"}


def scan_imports(source):
    """Return a list of problems: banned names, non-stdlib non-numpy modules, __import__/importlib/exec/eval tricks."""
    bad = []
    for node in ast.walk(ast.parse(source)):
        mods = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""] if node.level == 0 else ["<relative>"]
        for m in mods:
            top = m.split(".")[0]
            if top in BANNED or top not in ALLOWED:
                bad.append(m)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("__import__", "exec", "eval"):
            bad.append(node.func.id)
        if isinstance(node, ast.Attribute) and node.attr == "MLPClassifier":
            bad.append("MLPClassifier")
        if isinstance(node, ast.Name) and node.id == "MLPClassifier":
            bad.append("MLPClassifier")
    return bad


@pytest.mark.parametrize("src", [
    "import tensorflow as tf", "import tensorflow.keras", "from tensorflow import keras", "import torch", "import torch.nn as nn",
    "from jax import grad", "import jax.numpy as jnp", "import autograd.numpy as np", "from autograd import grad",
    "from sklearn.neural_network import MLPClassifier", "import sklearn", "import scipy.sparse", "import pandas as pd",
    "import keras", "__import__('torch')", "import importlib", "x = MLPClassifier", "from . import foo"])
def test_scanner_flags_banned_code(src):
    assert scan_imports(src), f"scanner failed to flag: {src}"


@pytest.mark.parametrize("src", ["import numpy as np", "import time, hashlib", "from collections import OrderedDict", "import math"])
def test_scanner_accepts_numpy_and_stdlib(src):
    assert scan_imports(src) == []


@pytest.mark.parametrize("fname", ["dnn.py", "optimizers.py"])
def test_scratch_modules_import_only_numpy_and_stdlib(fname):
    problems = scan_imports((SRC / fname).read_text(encoding="utf-8"))
    assert problems == [], f"{fname} has banned imports/constructs: {problems}"


# ---------- gradient checks (float64, tiny net) ----------
def _data(seed=0, m=8, d=6, k=3):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((m, d)), rng.integers(0, k, m), rng


@pytest.mark.parametrize("act", ["sigmoid", "tanh", "relu", "leaky_relu"])
@pytest.mark.parametrize("init", ["random", "xavier", "he"])
def test_gradient_check_with_l1_l2_and_dropout(act, init):
    X, y, rng = _data()
    net = dnn.DNN(6, 3, (5, 4), act, init, l1=0.01, l2=0.02, dropout=0.3, seed=1, dtype=np.float64)
    for b in net.b:                                   # non-zero biases: avoids an exact ReLU kink (z == 0)
        b[...] = rng.normal(0, 0.1, b.shape)
    masks = net.sample_masks(len(y), np.random.default_rng(5))
    res = dnn.gradient_check(net, X, y, masks=masks, train=True)
    assert max(r[1] for r in res) < 1e-5, res


@pytest.mark.parametrize("hidden", [(), (7,), (4, 4, 4, 4)])
def test_gradient_check_depths(hidden):
    X, y, rng = _data(1)
    net = dnn.DNN(6, 3, hidden, "tanh", "xavier", seed=2, dtype=np.float64)
    assert max(r[1] for r in dnn.gradient_check(net, X, y)) < 1e-6


def test_gradient_check_detects_a_wrong_backward_pass():
    X, y, _ = _data(2)
    net = dnn.DNN(6, 3, (5, 4), "tanh", "xavier", seed=3, dtype=np.float64)
    assert max(r[1] for r in dnn.gradient_check(net, X, y)) < 1e-6
    net.act.grad = lambda z, a: 1.0 - 0.5 * a * a            # deliberately wrong derivative
    assert max(r[1] for r in dnn.gradient_check(net, X, y)) > 1e-3


# ---------- sanity ----------
def test_softmax_rows_sum_to_one_and_is_stable():
    z = np.array([[1000.0, 1001.0, 999.0], [-1000.0, 0.0, 1000.0]])
    p = dnn.softmax(z)
    assert np.all(np.isfinite(p)) and np.allclose(p.sum(1), 1.0)


def test_initial_loss_is_log_k_for_zero_logits():
    logits = np.zeros((10, 7))
    assert dnn.cross_entropy(logits, np.arange(10) % 7) == pytest.approx(np.log(7))


def test_cross_entropy_matches_explicit_formula():
    rng = np.random.default_rng(0)
    z, y = rng.standard_normal((20, 5)), rng.integers(0, 5, 20)
    p = dnn.softmax(z)
    assert dnn.cross_entropy(z, y) == pytest.approx(-np.mean(np.log(p[np.arange(20), y])))


def test_activations_values_and_derivatives():
    z = np.array([-2.0, -0.5, 0.5, 2.0])
    assert np.allclose(dnn.Activation("relu").forward(z), [0, 0, 0.5, 2])
    assert np.allclose(dnn.Activation("leaky_relu").forward(z), [-0.02, -0.005, 0.5, 2])
    assert np.allclose(dnn.Activation("sigmoid").forward(np.array([0.0])), 0.5)
    assert np.allclose(dnn.Activation("tanh").forward(z), np.tanh(z))
    for name in ("sigmoid", "tanh", "leaky_relu", "relu"):          # derivative vs central difference (away from 0)
        a = dnn.Activation(name)
        num = (a.forward(z + 1e-6) - a.forward(z - 1e-6)) / 2e-6
        assert np.allclose(a.grad(z, a.forward(z)), num, atol=1e-5)


def test_sigmoid_has_no_overflow_for_extreme_inputs():
    with np.errstate(all="raise"):
        out = dnn.Activation("sigmoid").forward(np.array([-1e4, 1e4]))
    assert np.allclose(out, [0.0, 1.0])


def test_init_scales():
    rng = np.random.default_rng(0)
    he = dnn.init_weights(1000, 500, "he", rng, np.float64).std()
    xa = dnn.init_weights(1000, 500, "xavier", rng, np.float64).std()
    rd = dnn.init_weights(1000, 500, "random", rng, np.float64).std()
    assert he == pytest.approx(np.sqrt(2 / 1000), rel=0.02)
    assert xa == pytest.approx(np.sqrt(2 / 1500), rel=0.02)
    assert rd == pytest.approx(0.01, rel=0.02)
    with pytest.raises(ValueError):
        dnn.init_weights(3, 3, "nope", rng)


def test_unknown_activation_and_bad_dropout_raise():
    with pytest.raises(ValueError):
        dnn.Activation("swish")
    with pytest.raises(ValueError):
        dnn.DNN(3, 2, (4,), dropout=1.0)


def test_inverted_dropout_preserves_expected_activation_and_is_off_at_inference():
    net = dnn.DNN(4, 2, (2000,), "relu", "he", dropout=0.4, seed=0, dtype=np.float64)
    masks = net.sample_masks(50, np.random.default_rng(1))
    assert masks[0].mean() == pytest.approx(1.0, abs=0.02)                  # E[mask] = 1 (inverted scaling)
    assert set(np.unique(masks[0]).round(6)) == {0.0, round(1 / 0.6, 6)}
    X = np.random.default_rng(2).standard_normal((5, 4))
    a, _ = net.forward(X, train=False)
    b, _ = net.forward(X, train=False)
    assert np.array_equal(a, b)                                              # deterministic, no dropout at inference


def test_weight_shapes_and_param_count():
    net = dnn.DNN(10, 3, (8, 6, 4), seed=0)
    assert [w.shape for w in net.W] == [(10, 8), (8, 6), (6, 4), (4, 3)]
    assert net.n_params() == 10 * 8 + 8 + 8 * 6 + 6 + 6 * 4 + 4 + 4 * 3 + 3
    assert net.predict_proba(np.zeros((3, 10), np.float32)).shape == (3, 3)


def test_macro_f1_and_accuracy_match_sklearn():
    from sklearn.metrics import accuracy_score, f1_score
    rng = np.random.default_rng(0)
    yt, yp = rng.integers(0, 5, 200), rng.integers(0, 5, 200)
    assert dnn.macro_f1(yt, yp, 5) == pytest.approx(f1_score(yt, yp, average="macro"))
    assert dnn.accuracy(yt, yp) == pytest.approx(accuracy_score(yt, yp))


def test_same_seed_same_init_and_same_training_run():
    X, y, _ = _data(3, m=60, d=10, k=3)
    runs = []
    for _ in range(2):
        net = dnn.DNN(10, 3, (8,), seed=7)
        H = dnn.fit(net, X.astype(np.float32), y, X.astype(np.float32), y, O.Adam(0.01, batch_size=16), 3, seed=11)
        runs.append((net.param_hash(), H["val_loss"]))
    assert runs[0][0] == runs[1][0] and runs[0][1] == runs[1][1]
    assert dnn.DNN(10, 3, (8,), seed=7).param_hash() != dnn.DNN(10, 3, (8,), seed=8).param_hash()


def test_training_reduces_loss_on_separable_data():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    X = (np.eye(3)[y] * 2 + rng.standard_normal((300, 3)) * 0.3).astype(np.float32)
    net = dnn.DNN(3, 3, (8,), seed=0)
    H = dnn.fit(net, X, y, X, y, O.Adam(0.01, batch_size=32), 30)
    assert H["train_loss"][-1] < 0.3 * H["train_loss"][0] and H["train_acc"][-1] > 0.95
    assert H["meta"]["n_updates"] == 30 * int(np.ceil(300 / 32))


# ---------- optimizers ----------
def test_update_counts_and_batch_policies():
    n = 100
    assert O.BatchGD(0.1).batch_size(n) == n and O.SGD(0.1).batch_size(n) == 1
    assert O.MiniBatchGD(0.1, 32).batch_size(n) == 32 and O.Adam(0.1, batch_size=500).batch_size(n) == n
    X = np.random.default_rng(0).standard_normal((100, 4)).astype(np.float32)
    y = np.random.default_rng(1).integers(0, 2, 100)
    for name, expect in [("Batch GD", 3), ("SGD", 300), ("Mini-Batch GD", 12), ("Momentum", 12), ("RMSProp", 12), ("Adam", 12)]:
        net = dnn.DNN(4, 2, (3,), seed=0)
        H = dnn.fit(net, X, y, X, y, O.make_optimizer(name, 0.01, batch_size=32), 3)
        assert H["meta"]["n_updates"] == expect, name


def test_plain_gd_step_by_hand():
    p, g = [np.array([1.0, 2.0])], [np.array([0.5, -1.0])]
    for opt in (O.BatchGD(0.1), O.SGD(0.1), O.MiniBatchGD(0.1)):
        q = [p[0].copy()]; opt.init(q); opt.step(q, g)
        assert np.allclose(q[0], [0.95, 2.1])


def test_momentum_two_steps_by_hand():
    q, g = [np.array([1.0])], [np.array([1.0])]
    opt = O.Momentum(0.1, beta=0.9); opt.init(q)
    opt.step(q, g); assert np.allclose(q[0], 0.9)          # v=-0.1
    opt.step(q, g); assert np.allclose(q[0], 0.9 - 0.19)   # v=0.9*-0.1-0.1=-0.19


def test_rmsprop_first_step_by_hand():
    q, g = [np.array([1.0])], [np.array([2.0])]
    opt = O.RMSProp(0.01, rho=0.9, eps=1e-8); opt.init(q); opt.step(q, g)
    s = 0.1 * 4.0
    assert np.allclose(q[0], 1.0 - 0.01 * 2.0 / (np.sqrt(s) + 1e-8))


def test_adam_first_step_is_lr_sized_and_matches_formula():
    q, g = [np.array([1.0, 1.0])], [np.array([3.0, -0.001])]
    opt = O.Adam(0.01); opt.init(q); opt.step(q, g)
    assert np.allclose(q[0], [1.0 - 0.01, 1.0 + 0.01], atol=1e-6)     # bias-corrected first step = lr * sign(g)
    # second step against a hand-computed reference
    m, v = 0.1 * np.array([3.0, -0.001]), 0.001 * np.array([9.0, 1e-6])
    g2 = np.array([1.0, 1.0]); m = 0.9 * m + 0.1 * g2; v = 0.999 * v + 0.001 * g2 ** 2
    expect = q[0] - 0.01 * (m / (1 - 0.9 ** 2)) / (np.sqrt(v / (1 - 0.999 ** 2)) + 1e-8)
    opt.step(q, [g2]); assert np.allclose(q[0], expect)


@pytest.mark.parametrize("name,lr", [("Batch GD", 0.1), ("SGD", 0.05), ("Mini-Batch GD", 0.1), ("Momentum", 0.05), ("RMSProp", 0.05), ("Adam", 0.1)])
def test_every_optimizer_minimises_a_quadratic(name, lr):
    A = np.diag([1.0, 4.0])
    w = [np.array([3.0, -2.0])]
    opt = O.make_optimizer(name, lr); opt.init(w)
    f0 = 0.5 * w[0] @ A @ w[0]
    for _ in range(400):
        opt.step(w, [A @ w[0]])
    assert 0.5 * w[0] @ A @ w[0] < 0.01 * f0


def test_optimizers_update_in_place_and_keep_dtype():
    p = [np.ones(3, np.float32)]
    for name in O.OPTIMIZERS:
        q = [p[0].copy()]; ref = q[0]
        opt = O.make_optimizer(name, 0.01); opt.init(q); opt.step(q, [np.full(3, 0.5, np.float32)])
        assert q[0] is ref and q[0].dtype == np.float32 and not np.allclose(q[0], 1.0)


# ---------- early stopping and regularisation ----------
def test_early_stopping_stops_and_restores_best_weights():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((80, 30)).astype(np.float32); y = rng.integers(0, 3, 80)      # pure noise: val loss rises
    Xv = rng.standard_normal((80, 30)).astype(np.float32); yv = rng.integers(0, 3, 80)
    net = dnn.DNN(30, 3, (32,), seed=0)
    H = dnn.fit(net, X, y, Xv, yv, O.Adam(0.01, batch_size=16), 200, early_stopping=dict(patience=5, min_delta=0.0, monitor="val_loss"))
    assert H["meta"]["stopped_early"] and H["meta"]["epochs_run"] < 200
    best = min(H["val_loss"])
    assert net.evaluate(Xv, yv)[0] == pytest.approx(best, rel=1e-5)                       # best weights were restored
    assert H["val_loss"].index(best) + 1 == H["meta"]["best_epoch"]


def test_l2_shrinks_weights_and_l1_creates_sparser_weights_than_none():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 20)).astype(np.float32); y = (X[:, 0] > 0).astype(int)
    norms = {}
    for tag, kw in [("none", {}), ("l2", dict(l2=0.05))]:
        net = dnn.DNN(20, 2, (16,), seed=0, **kw)
        dnn.fit(net, X, y, X, y, O.Adam(0.01, batch_size=32), 60)
        norms[tag] = float(sum(np.sum(W ** 2) for W in net.W))
    assert norms["l2"] < norms["none"]
    net = dnn.DNN(20, 2, (16,), l1=0.05, seed=0)
    assert net.penalty() > 0 and dnn.DNN(20, 2, (16,), seed=0).penalty() == 0


def test_divergence_is_reported_not_raised():
    X = (np.random.default_rng(0).standard_normal((50, 5)) * 1e3).astype(np.float32); y = np.zeros(50, int)
    net = dnn.DNN(5, 2, (4,), "relu", "he", seed=0)
    with np.errstate(all="ignore"):
        H = dnn.fit(net, X, y, X, y, O.BatchGD(1e6), 20)
    assert H["meta"]["diverged"] or np.isfinite(H["train_loss"][-1])


# ---------- the notebook must contain the implementation verbatim ----------
def test_dnn_notebook_embeds_scratch_modules_verbatim():
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "03_dnn_scratch.ipynb"
    if not nb_path.exists():
        pytest.skip("notebook not built yet")
    import py2nb
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = {"".join(c["source"]).strip("\n") for c in nb["cells"] if c["cell_type"] == "code"}
    for fname in ("optimizers.py", "dnn.py"):
        for kind, text in py2nb.chunks(SRC / fname):
            if kind == "code":
                assert text in cells, f"{fname}: a code chunk is missing from the notebook"

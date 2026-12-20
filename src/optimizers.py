# %% [markdown]
# ## Part A. Optimisation algorithms (Task 6), NumPy + standard library only
# Every optimiser has the same interface, so the trainer in `dnn.py` is identical for all six:
# * `init(params)` allocates the optimiser state (velocity, squared-gradient average, Adam moments) for the list of parameter arrays;
# * `batch_size(n)` says how many rows form one update (Batch GD: all `n`; SGD: 1; the others: the configured mini-batch);
# * `step(params, grads)` updates the parameter arrays **in place** and increments `n_updates`.
# Batch GD, SGD and Mini-Batch GD share the plain rule `w <- w - lr * g`; they differ only in how many rows build the gradient.

# %%
"""Scratch optimisers. Imports: standard library + NumPy only (enforced by tests/test_dnn.py)."""
import numpy as np


class Optimizer:
    """Base class. Subclasses implement `_apply` (and `_init_state` if they keep state)."""
    name = "base"

    def __init__(self, lr):
        self.lr = float(lr)
        self.n_updates = 0

    def init(self, params):
        self.n_updates = 0
        self._init_state(params)

    def _init_state(self, params):
        pass

    def batch_size(self, n):
        raise NotImplementedError

    def step(self, params, grads):
        self.n_updates += 1
        self._apply(params, grads)

    def _apply(self, params, grads):
        raise NotImplementedError

    def config(self):
        return {"optimizer": self.name, "lr": self.lr}


class BatchGD(Optimizer):
    """Batch gradient descent: one update per epoch, gradient over ALL training rows."""
    name = "Batch GD"

    def batch_size(self, n):
        return n

    def _apply(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g


class SGD(Optimizer):
    """Stochastic gradient descent: one update per single training row (batch size 1)."""
    name = "SGD"

    def batch_size(self, n):
        return 1

    def _apply(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g


class MiniBatchGD(Optimizer):
    """Mini-batch gradient descent: plain gradient step on a shuffled mini-batch of `bs` rows."""
    name = "Mini-Batch GD"

    def __init__(self, lr, batch_size=32):
        super().__init__(lr)
        self.bs = int(batch_size)

    def batch_size(self, n):
        return min(self.bs, n)

    def _apply(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g

    def config(self):
        return {**super().config(), "momentum": None}


class Momentum(MiniBatchGD):
    """Heavy-ball momentum:  v <- beta*v - lr*g ;  w <- w + v   (velocity starts at 0)."""
    name = "Momentum"

    def __init__(self, lr, beta=0.9, batch_size=32):
        super().__init__(lr, batch_size)
        self.beta = float(beta)

    def _init_state(self, params):
        self.v = [np.zeros_like(p) for p in params]

    def _apply(self, params, grads):
        for p, g, v in zip(params, grads, self.v):
            v *= self.beta
            v -= self.lr * g
            p += v

    def config(self):
        return {"optimizer": self.name, "lr": self.lr, "momentum": self.beta}


class RMSProp(MiniBatchGD):
    """RMSProp:  s <- rho*s + (1-rho)*g^2 ;  w <- w - lr * g / (sqrt(s) + eps)."""
    name = "RMSProp"

    def __init__(self, lr, rho=0.9, eps=1e-8, batch_size=32):
        super().__init__(lr, batch_size)
        self.rho, self.eps = float(rho), float(eps)

    def _init_state(self, params):
        self.s = [np.zeros_like(p) for p in params]

    def _apply(self, params, grads):
        for p, g, s in zip(params, grads, self.s):
            s *= self.rho
            s += (1.0 - self.rho) * g * g
            p -= self.lr * g / (np.sqrt(s) + self.eps)

    def config(self):
        return {"optimizer": self.name, "lr": self.lr, "rho": self.rho, "eps": self.eps}


class Adam(MiniBatchGD):
    """Adam with bias correction: m <- b1*m+(1-b1)g ; v <- b2*v+(1-b2)g^2 ; w <- w - lr*m_hat/(sqrt(v_hat)+eps)."""
    name = "Adam"

    def __init__(self, lr, beta1=0.9, beta2=0.999, eps=1e-8, batch_size=32):
        super().__init__(lr, batch_size)
        self.beta1, self.beta2, self.eps = float(beta1), float(beta2), float(eps)

    def _init_state(self, params):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def _apply(self, params, grads):
        t = self.n_updates                      # already incremented in step(), so t >= 1
        c1, c2 = 1.0 - self.beta1 ** t, 1.0 - self.beta2 ** t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)

    def config(self):
        return {"optimizer": self.name, "lr": self.lr, "beta1": self.beta1, "beta2": self.beta2, "eps": self.eps}


OPTIMIZERS = {"Batch GD": BatchGD, "SGD": SGD, "Mini-Batch GD": MiniBatchGD,
              "Momentum": Momentum, "RMSProp": RMSProp, "Adam": Adam}


def make_optimizer(name, lr, batch_size=32, **kw):
    """Factory. `batch_size` is ignored by Batch GD (all rows) and SGD (one row)."""
    cls = OPTIMIZERS[name]
    if cls in (BatchGD, SGD):
        return cls(lr)
    return cls(lr, batch_size=batch_size, **kw)

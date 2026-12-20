"""Chooses the input representation using ONLY training data of each outer fold:
inner 3-fold CV (by video) of an L2 softmax-regression on mean+std over time.
Outer test folds are never touched here."""
import os
import sys

import numpy as np

import features
from run_numpy import strat_folds  # same outer folds as the main runs

DATA = sys.argv[1]
classes = sorted(d for d in os.listdir(DATA) if os.path.isdir(os.path.join(DATA, d)))
Xo, y, Xa = [], [], []
for ci, c in enumerate(classes):
    for f in sorted(os.listdir(os.path.join(DATA, c))):
        if f.startswith("aug_"):
            continue
        Xo.append(np.load(os.path.join(DATA, c, f)))
        Xa.append([np.load(os.path.join(DATA, c, p + f)) for p in ("aug_noise_", "aug_scale_")])
        y.append(ci)
Xo, y = np.stack(Xo).astype(np.float32), np.array(y)
Xa = np.array(Xa, dtype=np.float32)  # (203, 2, 30, 1662)


def pool(X):
    return np.concatenate([X.mean(1), X.std(1)], -1)


def softmax_reg(Xtr, ytr, Xte, n, lam=1e-2, iters=400, lr=0.5):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    W = np.zeros((A.shape[1], n)); b = np.zeros(n)
    Y = np.eye(n)[ytr]
    for _ in range(iters):
        z = A @ W + b; z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = (p - Y) / len(A)
        W -= lr * (A.T @ g + lam * W); b -= lr * g.sum(0)
    return (B @ W + b).argmax(1)


n = len(classes)
for name, fn in features.VARIANTS.items():
    F_o = pool(fn(Xo)); F_a = pool(fn(Xa.reshape(-1, 30, 1662))).reshape(203, 2, -1)
    accs = []
    for tr, te in strat_folds(y, 5, 42):          # outer folds: only `tr` is used
        for itr_rel, iva_rel in strat_folds(y[tr], 3, 7):
            itr, iva = tr[itr_rel], tr[iva_rel]
            Xt = np.concatenate([F_o[itr], F_a[itr].reshape(-1, F_o.shape[1])])
            yt = np.concatenate([y[itr], np.repeat(y[itr], 2)])
            accs.append((softmax_reg(Xt, yt, F_o[iva], n) == y[iva]).mean())
    print(f"{name:12s} inner-validation accuracy {np.mean(accs):.3f} +- {np.std(accs):.3f}")

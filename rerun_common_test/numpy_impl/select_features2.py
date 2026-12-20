"""Ablation of feature/augmentation variants using ONLY the training videos of each
outer fold (inner 3-fold CV by video). Outer test folds are never used."""
import os
import sys

import numpy as np

import features
import features2 as f2
from run_numpy import strat_folds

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
Xa = np.array(Xa, dtype=np.float32)
Xm = f2.mirror(Xo)
n = len(classes)


def pool(F):  # mean of 3 temporal segments + overall std -> keeps coarse order
    segs = np.array_split(np.arange(F.shape[-2]), 3)
    return np.concatenate([F[..., s, :].mean(-2) for s in segs] + [F.std(-2)], -1)


def softmax_reg(A, ytr, B, lam=1e-2, iters=400, lr=0.5):
    mu, sd = A.mean(0), A.std(0) + 1e-6
    A, B = (A - mu) / sd, (B - mu) / sd
    W = np.zeros((A.shape[1], n)); b = np.zeros(n); Y = np.eye(n)[ytr]
    for _ in range(iters):
        z = A @ W + b; z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = (p - Y) / len(A); W -= lr * (A.T @ g + lam * W); b -= lr * g.sum(0)
    return (B @ W + b).argmax(1)


variants = {
    "V0 bodynorm258 (current)": (lambda X: features.body_norm(X), False),
    "V1 upper-body pose + hands": (lambda X: f2.build(X, fill=False, shape=False, vel=False), False),
    "V2 + fill missing hands": (lambda X: f2.build(X, fill=True, shape=False, vel=False), False),
    "V3 + hand shape": (lambda X: f2.build(X, fill=True, shape=True, vel=False), False),
    "V4 + velocity": (lambda X: f2.build(X, fill=True, shape=True, vel=True), False),
    "V5 V4 + mirror augmentation": (lambda X: f2.build(X, fill=True, shape=True, vel=True), True),
}
for name, (fn, use_mirror) in variants.items():
    Fo = pool(fn(Xo)); Fa = pool(fn(Xa.reshape(-1, 30, 1662))).reshape(len(y), 2, -1)
    Fm = pool(fn(Xm)) if use_mirror else None
    accs = []
    for tr, te in strat_folds(y, 5, 42):
        for a, b in strat_folds(y[tr], 3, 7):
            itr, iva = tr[a], tr[b]
            A = [Fo[itr], Fa[itr].reshape(-1, Fo.shape[1])]; ya = [y[itr], np.repeat(y[itr], 2)]
            if use_mirror:
                A.append(Fm[itr]); ya.append(y[itr])
            accs.append((softmax_reg(np.concatenate(A), np.concatenate(ya), Fo[iva]) == y[iva]).mean())
    print(f"{name:32s} dims {Fo.shape[1]:5d}  inner-val acc {np.mean(accs):.3f} +- {np.std(accs):.3f}", flush=True)

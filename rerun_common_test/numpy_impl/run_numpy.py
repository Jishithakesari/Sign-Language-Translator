"""Re-run of the three-model comparison under one shared, leakage-free protocol,
using the NumPy implementation in nn.py (same layers as the project's Keras code).

Protocol (identical for all models):
- 203 original WLASL videos, 19 glosses, each a (30, 1662) MediaPipe array.
- Stratified 5-fold CV at video level (seed 42); every video tested once.
- 15% of each training portion (stratified) held out for early stopping.
- aug_noise_* / aug_scale_* copies used only for videos in the training portion.
- Per-feature standardisation fitted on training data only.
- Adam lr 1e-3, batch 16, <=150 epochs, early stop patience 20 on val loss
  (best weights restored), LR halved after 8 epochs without improvement (min 1e-5).

Usage: python run_numpy.py <data_dir> <out_dir> <model name>
"""
import json
import os
import sys
import time

import numpy as np

import features
import nn

DATA, OUT, NAME = (sys.argv[1:4] + ["", "", ""])[:3]
OUT and os.makedirs(OUT, exist_ok=True)
FEAT = os.environ.get("FEAT", "v0")
SEED, K, T = 42, 5, 30
F = 321 if FEAT == "v3" else 258  # v3: upper-body pose + hands + hand shape; v0: body_norm
EPOCHS, BATCH, LR, PATIENCE, LR_PAT, MIN_LR = 150, 16, 1e-3, 20, 8, 1e-5
MAX_EPOCHS = int(os.environ.get("MAX_EPOCHS", EPOCHS))


def load():
    classes = sorted(d for d in os.listdir(DATA) if os.path.isdir(os.path.join(DATA, d)))
    vids, y, Xo, Xa = [], [], [], []
    for ci, c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(DATA, c))):
            if f.startswith("aug_") or not f.endswith(".npy"):
                continue
            x = np.load(os.path.join(DATA, c, f)).astype(np.float32)
            assert x.shape == (T, 1662)
            augs = [np.load(os.path.join(DATA, c, p + f)).astype(np.float32)
                    for p in ("aug_noise_", "aug_scale_")
                    if os.path.exists(os.path.join(DATA, c, p + f))]
            vids.append(f[:-4]); y.append(ci); Xo.append(x); Xa.append(augs)
    if FEAT == "v3":
        import features2
        fe = lambda A: features2.build(A, fill=True, shape=True, vel=False)
    else:
        fe = features.body_norm
    Xo = fe(np.stack(Xo))
    assert Xo.shape[-1] == F, Xo.shape
    Xa = [list(fe(np.stack(a))) if a else [] for a in Xa]
    return classes, np.array(vids), np.array(y), Xo, Xa


def strat_folds(y, k, seed):
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(y), int)
    offset = 0
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        for j, i in enumerate(idx):
            fold[i] = (j + offset) % k
        offset += len(idx)  # rotate so fold sizes stay balanced (40/41)
    return [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(k)]


def strat_holdout(idx, y, frac, seed):
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in np.unique(y[idx]):
        ci = rng.permutation(idx[y[idx] == c])
        nv = max(1, int(round(frac * len(ci))))
        va += list(ci[:nv]); tr += list(ci[nv:])
    return np.array(sorted(tr)), np.array(sorted(va))


def report(yt, yp, classes):
    n = len(classes)
    cm = np.zeros((n, n), int)
    for a, b in zip(yt, yp):
        cm[a, b] += 1
    rep = {}
    for i, c in enumerate(classes):
        tp = cm[i, i]; p = cm[:, i].sum(); s = cm[i].sum()
        pr = tp / p if p else 0.0; rc = tp / s if s else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        rep[c] = {"precision": pr, "recall": rc, "f1-score": f1, "support": int(s)}
    sup = np.array([rep[c]["support"] for c in classes])
    for key, w in (("macro avg", np.ones(n) / n), ("weighted avg", sup / sup.sum())):
        rep[key] = {m: float(sum(w[i] * rep[c][m] for i, c in enumerate(classes)))
                    for m in ("precision", "recall", "f1-score")}
        rep[key]["support"] = int(sup.sum())
    rep["accuracy"] = float(np.trace(cm) / cm.sum())
    return rep, cm


def loss_acc(model, X, y):
    p = model.predict_proba(X)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()), float((p.argmax(1) == y).mean()), p.argmax(1)


def main():
    classes, vids, y, Xo, Xa = load()
    n = len(classes)
    folds = strat_folds(y, K, SEED)
    json.dump({"classes": classes, "folds": [{"test": vids[te].tolist()} for _, te in folds]},
              open(os.path.join(OUT, "folds.json"), "w"), indent=1)
    only = os.environ.get("FOLD")
    for k, (tr, te) in enumerate(folds):
        if only and int(only) != k + 1:
            continue
        rng = np.random.default_rng(SEED + k)
        tr_i, va_i = strat_holdout(tr, y, 0.15, SEED + k)
        Xtr = np.concatenate([Xo[tr_i]] + [np.stack(Xa[i]) for i in tr_i if Xa[i]])
        ytr = np.concatenate([y[tr_i]] + [np.full(len(Xa[i]), y[i]) for i in tr_i if Xa[i]])
        mu = Xtr.reshape(-1, F).mean(0); sd = Xtr.reshape(-1, F).std(0); sd[sd < 1e-6] = 1
        z = lambda a: ((a - mu) / sd).astype(np.float32)
        Xtr_s, Xva, Xte, Xtro = z(Xtr), z(Xo[va_i]), z(Xo[te]), z(Xo[tr_i])
        yva, yte = y[va_i], y[te]

        model = nn.BUILDERS[NAME](np.random.default_rng(SEED + 100 + k), T, F, n)
        opt = nn.Adam(model, LR)
        best, best_state, best_ep, wait, lr_wait = np.inf, None, 0, 0, 0
        hist = []
        t0 = time.time()
        for ep in range(MAX_EPOCHS):
            perm = rng.permutation(len(Xtr_s))
            tl = []
            for s in range(0, len(perm), BATCH):
                b = perm[s:s + BATCH]
                tl.append(model.loss_grad(Xtr_s[b], ytr[b], train=True))
                opt.step()
            vl, va, _ = loss_acc(model, Xva, yva)
            hist.append((float(np.mean(tl)), vl, va, opt.lr))
            if vl < best - 1e-6:
                best, best_state, best_ep, wait, lr_wait = vl, model.get_state(), ep, 0, 0
            else:
                wait += 1; lr_wait += 1
                if lr_wait >= LR_PAT:
                    opt.lr = max(MIN_LR, opt.lr * 0.5); lr_wait = 0
                if wait >= PATIENCE:
                    break
            print(f"{NAME} fold {k + 1} ep {ep + 1}: train {np.mean(tl):.3f} val {vl:.3f}/{va:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        model.set_state(best_state)
        _, te_acc, pred = loss_acc(model, Xte, yte)
        _, tr_acc, _ = loss_acc(model, Xtro, y[tr_i])
        _, va_acc, _ = loss_acc(model, Xva, yva)
        rep_f, _ = report(yte, pred, classes)
        row = dict(fold=k + 1, n_train_videos=len(tr_i), n_train_seqs=len(Xtr_s), n_val=len(va_i),
                   n_test=len(te), epochs_run=len(hist), best_epoch=best_ep + 1,
                   train_acc=tr_acc, val_acc=va_acc, test_acc=te_acc,
                   test_f1_w=rep_f["weighted avg"]["f1-score"],
                   test_f1_macro=rep_f["macro avg"]["f1-score"], train_seconds=time.time() - t0,
                   history=hist)
        print(NAME, {kk: v for kk, v in row.items() if kk != "history"}, flush=True)
        row["y_true"], row["y_pred"] = yte.tolist(), pred.tolist()
        json.dump(row, open(os.path.join(OUT, f"fold_{NAME}_{k + 1}.json"), "w"))
        np.savez(os.path.join(OUT, f"weights_{NAME}_fold{k + 1}.npz"), mu=mu, sd=sd,
                 **{kk.replace(":", "__"): v for kk, v in model.get_state().items()})



def merge():
    classes = json.load(open(os.path.join(OUT, "folds.json")))["classes"]
    rows = [json.load(open(os.path.join(OUT, f"fold_{NAME}_{k + 1}.json"))) for k in range(K)]
    yt_all = sum((r["y_true"] for r in rows), []); yp_all = sum((r["y_pred"] for r in rows), [])
    model = nn.BUILDERS[NAME](np.random.default_rng(0), T, F, len(classes))
    rep, cm = report(yt_all, yp_all, classes)
    np.save(os.path.join(OUT, f"cm_{NAME}.npy"), cm)
    accs = [r["test_acc"] for r in rows]; f1s = [r["test_f1_w"] for r in rows]
    res = dict(folds=rows, report=rep, params=model.count_params(),
               pooled_acc=rep["accuracy"], pooled_f1_w=rep["weighted avg"]["f1-score"],
               pooled_f1_macro=rep["macro avg"]["f1-score"],
               pooled_prec_macro=rep["macro avg"]["precision"],
               pooled_rec_macro=rep["macro avg"]["recall"],
               pooled_prec_w=rep["weighted avg"]["precision"],
               acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)),
               f1w_mean=float(np.mean(f1s)), f1w_std=float(np.std(f1s)),
               train_acc_mean=float(np.mean([r["train_acc"] for r in rows])),
               val_acc_mean=float(np.mean([r["val_acc"] for r in rows])),
               y_true=yt_all, y_pred=yp_all)
    json.dump(res, open(os.path.join(OUT, f"result_{NAME}.json"), "w"), indent=1)
    print(f"== {NAME}: acc {np.mean(accs):.3f} +- {np.std(accs):.3f}  F1w {np.mean(f1s):.3f}  "
          f"params {res['params']}", flush=True)




if __name__ == "__main__":
    merge() if os.environ.get("MERGE") else main()

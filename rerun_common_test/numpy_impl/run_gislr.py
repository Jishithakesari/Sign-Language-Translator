"""Signer-independent evaluation on the 19-sign Kaggle (GISLR) subset.

Protocol (identical for the three models):
- 5-fold cross-validation grouped by participant: the 21 signers are split into
  5 disjoint groups; each group is the test set once, so no test signer is ever
  seen in training.
- Inside the training signers, 3 signers are held out as a validation set for
  early stopping (signer-independent validation as well).
- Features: features2.build (upper-body pose + hands + hand shape, body-normalised),
  the variant chosen on WLASL validation data; standardisation fitted on training
  data only. No synthetic augmentation (the data set is large enough).
- Adam lr 1e-3, batch 16, <=150 epochs, early stopping patience 20 on validation
  loss (best weights restored), LR halved after 8 epochs without improvement.

Usage:
  python run_gislr.py prep <gislr19.npz> <out_dir>       # features + folds, once
  FOLD=k python run_gislr.py train <out_dir> <model>     # one fold
  python run_gislr.py merge <out_dir> <model>            # pooled results
"""
import json
import os
import sys
import time

import numpy as np

import nn


def report(yt, yp, classes):
    """Per-class precision/recall/F1, macro & weighted averages, confusion matrix."""
    n = len(classes)
    cm = np.zeros((n, n), int)
    for a, b in zip(yt, yp):
        cm[a, b] += 1
    rep = {}
    for i, c in enumerate(classes):
        tp = cm[i, i]; p = cm[:, i].sum(); s = cm[i].sum()
        pr = tp / p if p else 0.0; rc = tp / s if s else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        rep[c] = {"precision": float(pr), "recall": float(rc), "f1-score": float(f1), "support": int(s)}
    sup = np.array([rep[c]["support"] for c in classes])
    for key, w in (("macro avg", np.ones(n) / n), ("weighted avg", sup / sup.sum())):
        rep[key] = {m: float(sum(w[i] * rep[c][m] for i, c in enumerate(classes)))
                    for m in ("precision", "recall", "f1-score")}
        rep[key]["support"] = int(sup.sum())
    rep["accuracy"] = float(np.trace(cm) / cm.sum())
    return rep, cm

SEED, K, T, BATCH, LR, PATIENCE, LR_PAT, MIN_LR, EPOCHS = 42, 5, 30, 16, 1e-3, 20, 8, 1e-5, 150


def prep(npz, out):
    import features2
    os.makedirs(out, exist_ok=True)
    d = np.load(npz)
    X = d["X"].astype(np.float32)
    feats = np.concatenate([features2.build(X[i:i + 500], fill=True, shape=True, vel=False)
                            for i in range(0, len(X), 500)])
    parts = np.unique(d["participant"])
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(parts)
    groups = [perm[i::K] for i in range(K)]
    folds = []
    for k in range(K):
        test_p = groups[k]
        train_p = np.setdiff1d(parts, test_p)
        val_p = np.random.default_rng(SEED + k).choice(train_p, 3, replace=False)
        folds.append({"test_participants": test_p.tolist(), "val_participants": val_p.tolist()})
    np.savez(os.path.join(out, "features.npz"), F=feats, y=d["y"], participant=d["participant"])
    json.dump({"classes": d["signs"].tolist(), "folds": folds},
              open(os.path.join(out, "folds.json"), "w"), indent=1)
    print("features", feats.shape, "participants", len(parts))
    for k, f in enumerate(folds):
        print("fold", k + 1, f)


def evaluate(model, X, y):
    p = model.predict_proba(X)
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()), float((p.argmax(1) == y).mean()), p


def train(out, name):
    d = np.load(os.path.join(out, "features.npz"))
    meta = json.load(open(os.path.join(out, "folds.json")))
    F_all, y, part = d["F"], d["y"], d["participant"]
    n, Fd = len(meta["classes"]), F_all.shape[-1]
    k = int(os.environ["FOLD"]) - 1
    fd = meta["folds"][k]
    te = np.isin(part, fd["test_participants"])
    va = np.isin(part, fd["val_participants"])
    tr = ~te & ~va
    mu = F_all[tr].reshape(-1, Fd).mean(0); sd = F_all[tr].reshape(-1, Fd).std(0); sd[sd < 1e-6] = 1
    z = lambda a: ((a - mu) / sd).astype(np.float32)
    Xtr, Xva, Xte = z(F_all[tr]), z(F_all[va]), z(F_all[te])
    ytr, yva, yte = y[tr], y[va], y[te]
    rng = np.random.default_rng(SEED + k)
    model = nn.BUILDERS[name](np.random.default_rng(SEED + 100 + k), T, Fd, n)
    opt = nn.Adam(model, LR)
    best, state, best_ep, wait, lr_wait, hist = np.inf, None, 0, 0, 0, []
    t0 = time.time()
    for ep in range(EPOCHS):
        perm = rng.permutation(len(Xtr)); tl = []
        for s in range(0, len(perm), BATCH):
            b = perm[s:s + BATCH]
            tl.append(model.loss_grad(Xtr[b], ytr[b], train=True)); opt.step()
        vl, vacc, _ = evaluate(model, Xva, yva)
        hist.append((float(np.mean(tl)), vl, vacc, opt.lr))
        if vl < best - 1e-6:
            best, state, best_ep, wait, lr_wait = vl, model.get_state(), ep, 0, 0
        else:
            wait += 1; lr_wait += 1
            if lr_wait >= LR_PAT:
                opt.lr = max(MIN_LR, opt.lr * 0.5); lr_wait = 0
            if wait >= PATIENCE:
                break
        print(f"{name} fold {k + 1} ep {ep + 1}: train {np.mean(tl):.3f} val {vl:.3f}/{vacc:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    model.set_state(state)
    _, te_acc, pte = evaluate(model, Xte, yte)
    _, va_acc, _ = evaluate(model, Xva, yva)
    sub = rng.choice(len(Xtr), min(2000, len(Xtr)), replace=False)
    _, tr_acc, _ = evaluate(model, Xtr[sub], ytr[sub])
    pred = pte.argmax(1)
    rep, _ = report(yte, pred, meta["classes"])
    row = dict(fold=k + 1, n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()),
               epochs_run=len(hist), best_epoch=best_ep + 1, train_acc=tr_acc, val_acc=va_acc,
               test_acc=te_acc, test_f1_w=rep["weighted avg"]["f1-score"],
               test_f1_macro=rep["macro avg"]["f1-score"], train_seconds=time.time() - t0,
               history=hist, y_true=yte.tolist(), y_pred=pred.tolist())
    json.dump(row, open(os.path.join(out, f"fold_{name}_{k + 1}.json"), "w"))
    st = model.get_state()
    np.savez(os.path.join(out, f"weights_{name}_fold{k + 1}.npz"), mu=mu, sd=sd,
             **{kk.replace(":", "__"): v for kk, v in st.items()})
    print(name, {kk: v for kk, v in row.items() if kk not in ("history", "y_true", "y_pred")}, flush=True)


def merge(out, name):
    meta = json.load(open(os.path.join(out, "folds.json")))
    classes = meta["classes"]
    rows = [json.load(open(os.path.join(out, f"fold_{name}_{k + 1}.json"))) for k in range(K)]
    yt = sum((r["y_true"] for r in rows), []); yp = sum((r["y_pred"] for r in rows), [])
    rep, cm = report(yt, yp, classes)
    np.save(os.path.join(out, f"cm_{name}.npy"), cm)
    Fd = np.load(os.path.join(out, "features.npz"))["F"].shape[-1]
    model = nn.BUILDERS[name](np.random.default_rng(0), T, Fd, len(classes))
    accs = [r["test_acc"] for r in rows]; f1s = [r["test_f1_w"] for r in rows]
    res = dict(folds=rows, report=rep, params=model.count_params(),
               pooled_acc=rep["accuracy"], pooled_f1_w=rep["weighted avg"]["f1-score"],
               pooled_f1_macro=rep["macro avg"]["f1-score"],
               pooled_prec_macro=rep["macro avg"]["precision"],
               pooled_rec_macro=rep["macro avg"]["recall"],
               acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)),
               f1w_mean=float(np.mean(f1s)), f1w_std=float(np.std(f1s)),
               train_acc_mean=float(np.mean([r["train_acc"] for r in rows])),
               val_acc_mean=float(np.mean([r["val_acc"] for r in rows])), y_true=yt, y_pred=yp)
    # latency: single sequence, 1 thread (set OPENBLAS_NUM_THREADS=1), fold-5 weights
    w = np.load(os.path.join(out, f"weights_{name}_fold5.npz"))
    model.set_state({kk.replace("__", ":"): w[kk] for kk in w.files if "__" in kk})
    x = np.random.default_rng(1).normal(size=(1, T, Fd)).astype(np.float32)
    for _ in range(5):
        model.forward(x, False)
    ts = []
    for _ in range(100):
        t = time.perf_counter(); model.forward(x, False); ts.append(time.perf_counter() - t)
    res["cpu_latency_ms"] = float(np.median(ts) * 1000)
    res["model_mb"] = res["params"] * 4 / 1e6
    json.dump(res, open(os.path.join(out, f"result_{name}.json"), "w"), indent=1)
    print(f"== {name}: acc {np.mean(accs):.3f} +- {np.std(accs):.3f}  pooled F1w "
          f"{res['pooled_f1_w']:.3f}  params {res['params']}  latency {res['cpu_latency_ms']:.2f} ms")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "prep":
        prep(sys.argv[2], sys.argv[3])
    elif mode == "train":
        train(sys.argv[2], sys.argv[3])
    else:
        merge(sys.argv[2], sys.argv[3])

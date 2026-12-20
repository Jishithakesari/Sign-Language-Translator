"""Two-network ensemble per architecture (averaged softmax of two independently trained networks
of the same architecture, per fold). Same folds, same test recordings for all models.
  RNN-LSTM: four networks: results_gislr_sd and results_gislr_sd_rnnb (221 features), results_gislr_sd_v4
            and results_gislr_sd_v4b (362 features); the *b runs are second fine-tunings (other seed)
  CNN-LSTM, CNN: run 1 (results_gislr_sd) + run 2 (results_gislr_sd_kd, distilled), 221 features
Writes ../results_paper_ens/{results.json, cm_*.npy, folds.json} in the format of results_paper_gislr."""
import json
import os
import shutil
import time

import numpy as np

os.environ.setdefault("FOLD", "1")
import train2
import nn
from run_gislr import report

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
EIGHT = os.environ.get("ENS8") == "1"  # RNN-LSTM only, 6 networks; other models copied from results_paper_ens
OUT = os.path.join(R, "results_paper_ens8" if EIGHT else "results_paper_ens")
os.makedirs(OUT, exist_ok=True)
X, nvalid, part, y250, y19, signs = train2.load_meta()
meta = json.load(open(os.path.join(R, "results_gislr_sd", "folds.json")))
folds, classes = meta["folds"], meta["classes"]
MEMBERS = {"RNN-LSTM": [("results_gislr_sd", False), ("results_gislr_sd_v4", True),
                        ("results_gislr_sd_rnnb", False), ("results_gislr_sd_v4b", True)],
           "CNN-LSTM": [("results_gislr_sd", False), ("results_gislr_sd_kd", False)],
           "CNN": [("results_gislr_sd", False), ("results_gislr_sd_kd", False)]}


def member(name, d, vel, k):
    m = nn.BUILDERS[name](np.random.default_rng(0), 30, 362 if vel else 221, 19)
    mu, sd = train2.load_state(m, os.path.join(R, d, f"weights_{name}_fold{k + 1}.npz"))
    return m, mu, sd


def proba(m, mu, sd, vel, idx):
    train2.VEL = vel
    F = np.clip((train2.feats_batch(X, idx, nvalid) - mu) / sd, -5, 5).astype(np.float32)
    return m.predict_proba(F, 256)


old = json.load(open(os.path.join(R, "results_paper_gislr", "results.json")))
if EIGHT:
    MEMBERS = {"RNN-LSTM": MEMBERS["RNN-LSTM"] + [("results_gislr_sd_rnnc", False), ("results_gislr_sd_v4c", True)]}
    prev = json.load(open(os.path.join(R, "results_paper_ens", "results.json")))
res_all = {}
for name, mem in MEMBERS.items():
    rows = []
    for k, f in enumerate(folds):
        va = np.array(f["val_rows"]); va = va[y19[va] >= 0]
        te = np.array(f["test_rows"]); te = te[y19[te] >= 0]
        tr = np.setdiff1d(np.where(y19 >= 0)[0], np.concatenate([f["val_rows"], f["test_rows"]]))
        trs = np.sort(np.random.default_rng(7 + k).choice(tr, 2000, replace=False))
        P = {"va": 0, "te": 0, "tr": 0}
        for d, vel in mem:
            m, mu, sd = member(name, d, vel, k)
            for s, idx in (("va", va), ("te", te), ("tr", trs)):
                P[s] = P[s] + proba(m, mu, sd, vel, idx)
        pred = P["te"].argmax(1); yte = y19[te]
        rep, _ = report(yte, pred, classes)
        rows.append(dict(fold=k + 1, n_test=int(len(te)), val_acc=float((P["va"].argmax(1) == y19[va]).mean()),
                         train_acc=float((P["tr"].argmax(1) == y19[trs]).mean()),
                         test_acc=float((pred == yte).mean()), test_f1_w=rep["weighted avg"]["f1-score"],
                         y_true=yte.tolist(), y_pred=pred.tolist()))
        print(name, k + 1, round(rows[-1]["val_acc"], 4), round(rows[-1]["test_acc"], 4), flush=True)
    yt = sum((r["y_true"] for r in rows), []); yp = sum((r["y_pred"] for r in rows), [])
    rep, cm = report(yt, yp, classes)
    np.save(os.path.join(OUT, f"cm_{name}.npy"), cm)
    accs = [r["test_acc"] for r in rows]; f1s = [r["test_f1_w"] for r in rows]
    params, lat = 0, 0.0
    for d, vel in mem:  # latency: one sequence, both networks, fold-5 weights
        m, _, _ = member(name, d, vel, 4)
        params += m.count_params()
        x = np.random.default_rng(1).normal(size=(1, 30, 362 if vel else 221)).astype(np.float32)
        for _ in range(5):
            m.forward(x, False)
        ts = []
        for _ in range(100):
            t = time.perf_counter(); m.forward(x, False); ts.append(time.perf_counter() - t)
        lat += float(np.median(ts) * 1000)
    res = dict(folds=rows, report=rep, params=params, pooled_acc=rep["accuracy"],
               pooled_f1_w=rep["weighted avg"]["f1-score"], pooled_f1_macro=rep["macro avg"]["f1-score"],
               pooled_prec_macro=rep["macro avg"]["precision"], pooled_rec_macro=rep["macro avg"]["recall"],
               acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)),
               f1w_mean=float(np.mean(f1s)), f1w_std=float(np.std(f1s)),
               train_acc_mean=float(np.mean([r["train_acc"] for r in rows])),
               val_acc_mean=float(np.mean([r["val_acc"] for r in rows])),
               cpu_latency_ms=lat, model_mb=params * 4 / 1e6, y_true=yt, y_pred=yp,
               single_val_acc_mean=old[name]["val_acc_mean"], single_acc_mean=old[name]["acc_mean"])
    res["adopt"] = res["val_acc_mean"] > old[name]["val_acc_mean"]
    res_all[name] = res
    print(f"== {name}: val {100 * res['val_acc_mean']:.2f} (single {100 * old[name]['val_acc_mean']:.2f}) "
          f"test {100 * res['acc_mean']:.2f} +- {100 * res['acc_std']:.2f} (single {100 * old[name]['acc_mean']:.2f}) "
          f"F1w {res['pooled_f1_w']:.3f} params {params} lat {lat:.2f} ms adopt={res['adopt']}", flush=True)
if EIGHT:
    res_all["RNN-LSTM"]["adopt"] = res_all["RNN-LSTM"]["val_acc_mean"] > prev["RNN-LSTM"]["val_acc_mean"]
    print("8 vs 4 networks: val", round(100 * res_all["RNN-LSTM"]["val_acc_mean"], 2), "vs",
          round(100 * prev["RNN-LSTM"]["val_acc_mean"], 2), "adopt8 =", res_all["RNN-LSTM"]["adopt"])
    for m in ("CNN-LSTM", "CNN"):
        res_all[m] = prev[m]
res_all["SI_RNN-LSTM"] = old["SI_RNN-LSTM"]
json.dump(res_all, open(os.path.join(OUT, "results.json"), "w"), indent=1)
shutil.copy(os.path.join(R, "results_gislr_sd", "folds.json"), os.path.join(OUT, "folds.json"))

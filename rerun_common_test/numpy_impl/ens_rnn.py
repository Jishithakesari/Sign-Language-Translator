"""Per-fold ensemble of the two RNN-LSTMs (221-feature v3 and 362-feature v4): averaged softmax.
Adopted only if mean validation accuracy beats the single v3 model. Prints val and test per fold."""
import json
import os
import sys

import numpy as np

os.environ.setdefault("FOLD", "1")
import train2
import nn

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
X, nvalid, part, y250, y19, signs = train2.load_meta()
folds = json.load(open(os.path.join(R, "results_gislr_sd", "folds.json")))["folds"]


def probs(d, vel, idx):
    train2.VEL = vel
    fd = 362 if vel else 221
    m = nn.BUILDERS["RNN-LSTM"](np.random.default_rng(0), 30, fd, 19)
    mu, sd = train2.load_state(m, os.path.join(R, d, f"weights_RNN-LSTM_fold{k + 1}.npz"))
    F = np.clip((train2.feats_batch(X, idx, nvalid) - mu) / sd, -5, 5).astype(np.float32)
    return m.predict_proba(F, 256)


rows = []
for k, f in enumerate(folds):
    va = np.array(f["val_rows"]); va = va[y19[va] >= 0]
    te = np.array(f["test_rows"]); te = te[y19[te] >= 0]
    out = {}
    for split, idx in (("val", va), ("test", te)):
        p3 = probs("results_gislr_sd", False, idx); p4 = probs("results_gislr_sd_v4", True, idx)
        y = y19[idx]
        out[split] = dict(v3=float((p3.argmax(1) == y).mean()), v4=float((p4.argmax(1) == y).mean()),
                          ens=float(((p3 + p4).argmax(1) == y).mean()))
        if split == "test":
            out["y_true"] = y.tolist(); out["y_pred"] = (p3 + p4).argmax(1).tolist()
    rows.append(out)
    print(k + 1, out["val"], out["test"], flush=True)
for s in ("val", "test"):
    print(s, {m: round(100 * np.mean([r[s][m] for r in rows]), 2) for m in ("v3", "v4", "ens")},
          "std", {m: round(100 * np.std([r[s][m] for r in rows]), 2) for m in ("v3", "v4", "ens")})
json.dump(rows, open(os.path.join(R, "results_gislr_sd_v4", "ensemble_rnn.json"), "w"))

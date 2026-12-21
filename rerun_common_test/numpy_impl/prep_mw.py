"""Prepares the full 19-sign GISLR subset from the public pre-extracted landmark array
(Kaggle dataset markwijkhuizen/gislr-dataset-public, built from the competition's
train_landmark_files in train.csv order; row order verified against train.csv labels).

Array layout per recording: 64 frames x 66 landmarks x (x, y, z):
  0-39 lips, 40-60 dominant hand (left-handed signers mirrored), 61-65 arm points
  (elbow, wrist, pinky, index, thumb of the dominant side). Frames without the dominant
  hand are dropped; NON_EMPTY_FRAME_IDXS marks real frames (-1 = padding).

Features (per frame, T = 30 frames resampled linearly over the real frames):
  hand position relative to the mouth centre, scaled by mouth width   (21 x 3)
  hand shape: joints relative to wrist, scaled by palm size            (21 x 3)
  arm points relative to mouth centre, scaled                          ( 5 x 3)
  lip shape relative to mouth centre, scaled (x, y)                    (40 x 2)
  -> 221 values.
Signer-independent 5-fold split by participant (same seed/rule as run_gislr.py).

Usage: python prep_mw.py <mw_dir> <train_index.csv> <map.json> <selected_signs.json> <out_dir>
"""
import csv
import io
import json
import os
import sys
import zipfile

import numpy as np

SEED, K, T = 42, 5, 30


def load(path):
    with open(path, "rb") as f:
        if f.read(2) != b"PK":
            return np.load(path, mmap_mode="r")
    raw = path + ".raw.npy"
    if not os.path.exists(raw):
        with zipfile.ZipFile(path) as z, open(raw, "wb") as o:
            with z.open(z.namelist()[0]) as src:
                while True:
                    b = src.read(1 << 24)
                    if not b:
                        break
                    o.write(b)
    return np.load(raw, mmap_mode="r")


def load_mw(mw):
    """X and the non-empty frame index from the dataset folder; zipped or plain downloads both work."""
    X = load(os.path.join(mw, "X.npy"))
    nef_path = os.path.join(mw, "NEF.npy")
    nef = np.load(nef_path) if os.path.exists(nef_path) else np.asarray(load(os.path.join(mw, "NON_EMPTY_FRAME_IDXS.npy")))
    return X, nef

def feats(x, idx):
    """x: (64, 66, 3) one recording, idx: (64,) frame indices (-1 = padding)."""
    n = max(int((idx >= 0).sum()), 1)
    x = np.nan_to_num(np.asarray(x[:n], np.float32))
    s = np.linspace(0, n - 1, T)
    lo = np.floor(s).astype(int); hi = np.minimum(lo + 1, n - 1); w = (s - lo)[:, None, None]
    x = x[lo] * (1 - w) + x[hi] * w                       # (T, 66, 3)
    lips, hand, arm = x[:, :40], x[:, 40:61], x[:, 61:]
    lp = np.abs(lips).sum((1, 2)) > 0
    if lp.any():
        c = lips[lp, :, :2].mean((0, 1))
        width = np.linalg.norm(lips[lp, 0, :2] - lips[lp, 10, :2], axis=-1).mean()
    else:
        c, width = np.array([0.5, 0.4], np.float32), 0.05
    width = max(float(width), 1e-3)
    C = np.array([c[0], c[1], 0], np.float32)
    hp = np.abs(hand).sum((1, 2)) > 0
    hpos = np.where(hp[:, None, None], (hand - C) / width, 0)
    rel = hand - hand[:, :1]
    palm = np.linalg.norm(rel[:, 9, :2], axis=-1)[:, None, None]
    hshape = np.where(hp[:, None, None], rel / np.maximum(palm, 1e-6), 0)
    ap = np.abs(arm).sum(-1, keepdims=True) > 0
    apos = np.where(ap, (arm - C) / width, 0)
    lsh = np.where(lp[:, None, None], (lips[..., :2] - c) / width, 0)
    return np.concatenate([hpos.reshape(T, -1), hshape.reshape(T, -1),
                           apos.reshape(T, -1), lsh.reshape(T, -1)], 1).astype(np.float32)


def main(mw, index_csv, map_json, sel_json, out):
    os.makedirs(out, exist_ok=True)
    rows = list(csv.DictReader(open(index_csv)))
    smap = json.load(open(map_json))
    signs = json.load(open(sel_json))["signs"]
    yall = np.asarray(load(os.path.join(mw, "y.npy")))
    ref = np.array([smap[r["sign"]] for r in rows])
    assert (ref == yall).all(), "row order differs from train.csv"
    X, nef = load_mw(mw)
    assert X.shape[0] == len(rows), X.shape
    sel = [i for i, r in enumerate(rows) if r["sign"] in signs]
    F = np.stack([feats(X[i], nef[i]) for i in sel])
    y = np.array([signs.index(rows[i]["sign"]) for i in sel])
    part = np.array([int(rows[i]["participant_id"]) for i in sel])
    seq = np.array([int(rows[i]["sequence_id"]) for i in sel])
    parts = np.unique(part)
    perm = np.random.default_rng(SEED).permutation(parts)
    groups = [perm[i::K] for i in range(K)]
    folds = []
    for k in range(K):
        train_p = np.setdiff1d(parts, groups[k])
        val_p = np.random.default_rng(SEED + k).choice(train_p, 3, replace=False)
        folds.append({"test_participants": groups[k].tolist(), "val_participants": val_p.tolist()})
    np.savez(os.path.join(out, "features.npz"), F=F, y=y, participant=part, sequence=seq)
    json.dump({"classes": signs, "folds": folds}, open(os.path.join(out, "folds.json"), "w"), indent=1)
    print("features", F.shape, "participants", len(parts), "per sign",
          np.bincount(y).min(), "-", np.bincount(y).max())
    for k, f in enumerate(folds):
        print("fold", k + 1, f, "test n", int(np.isin(part, f["test_participants"]).sum()))


if __name__ == "__main__":
    main(*sys.argv[1:6])

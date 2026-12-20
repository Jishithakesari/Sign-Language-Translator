"""Selects 19 signs from the Kaggle 'Google - Isolated Sign Language Recognition'
(asl-signs) data, downloads only their landmark files and converts each recording
to the project's (30, 1662) MediaPipe Holistic layout.

Sign selection (fixed before any training): the 5 signs shared with the original
WLASL subset (book, chair, pizza, shirt, yes) plus 14 signs drawn uniformly at random
(seed 42) from the remaining 245 signs.

Usage: <python with pyarrow> prepare_gislr.py <raw_dir> <out_npz>"""
import csv
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kget import fetch  # noqa: E402

RAW, OUT = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "train_index.csv"))))
all_signs = sorted(set(r["sign"] for r in rows))
shared = ["book", "chair", "pizza", "shirt", "yes"]
rest = [s for s in all_signs if s not in shared]
rng = random.Random(42)
signs = sorted(shared + rng.sample(rest, 14))
json.dump({"signs": signs, "shared_with_wlasl": shared, "rule": "5 shared + 14 random (seed 42)"},
          open(os.path.join(HERE, "selected_signs.json"), "w"), indent=1)
print("signs:", signs, flush=True)
sel = [r for r in rows if r["sign"] in signs]
print(len(sel), "recordings to fetch", flush=True)


def dl(r):
    out = os.path.join(RAW, r["path"])
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return 0
    err = None
    for attempt in range(30):
        try:
            n, _ = fetch(r["path"], out)
            time.sleep(0.5)
            return n
        except Exception as e:  # 429 = Kaggle rate limit: wait and retry
            err = e
            ra = getattr(e, "headers", None) and e.headers.get("Retry-After")
            wait = float(ra) if ra and str(ra).isdigit() else min(30 * (attempt + 1), 300)
            time.sleep(wait)
    print("FAILED", r["path"], repr(err)[:120], flush=True)
    return -1


t0 = time.time()
done = 0
with ThreadPoolExecutor(2) as ex:
    if os.environ.get("NODL"): sel_dl = []
    else: sel_dl = sel
    for i, n in enumerate(ex.map(dl, sel_dl)):
        done += max(n, 0)
        if (i + 1) % 250 == 0:
            print(f"{i + 1}/{len(sel)} files, {done / 1e9:.2f} GB, {time.time() - t0:.0f}s", flush=True)

# ---- convert: GISLR 543 landmarks (face 468, left_hand 21, pose 33, right_hand 21; x,y,z)
# -> project layout pose 33x4 | face 468x3 | lh 21x3 | rh 21x3 = 1662 ; 30 frames
T = 30
X, y, pid, sid = [], [], [], []
for r in sel:
    p = os.path.join(RAW, r["path"])
    if not os.path.exists(p):
        continue
    src = p
    with open(p, "rb") as fh:
        if fh.read(2) == b"PK":  # some files are delivered zip-compressed
            import io, zipfile
            zf = zipfile.ZipFile(p); src = io.BytesIO(zf.read(zf.namelist()[0]))
    t = pq.read_table(src, columns=["frame", "type", "landmark_index", "x", "y", "z"]).to_pydict()
    fr = np.array(t["frame"]); frames, fi = np.unique(fr, return_inverse=True)
    OFF = {"face": 0, "left_hand": 468, "pose": 489, "right_hand": 522}
    off = np.array([OFF[ty] for ty in t["type"]]) + np.array(t["landmark_index"])
    xyz = np.stack([np.array(t["x"], float), np.array(t["y"], float), np.array(t["z"], float)], 1)
    xyz = np.nan_to_num(xyz, nan=0.0).astype(np.float32)
    arr = np.zeros((len(frames), 543, 3), np.float32)
    arr[fi, off] = xyz
    seq = {"face": arr[:, :468], "left_hand": arr[:, 468:489], "pose": arr[:, 489:522],
           "right_hand": arr[:, 522:]}
    sample = np.linspace(0, len(frames) - 1, T).round().astype(int)
    pose = np.concatenate([seq["pose"], np.ones((len(frames), 33, 1), np.float32)], -1)
    full = np.concatenate([pose.reshape(len(frames), -1), seq["face"].reshape(len(frames), -1),
                           seq["left_hand"].reshape(len(frames), -1),
                           seq["right_hand"].reshape(len(frames), -1)], -1)[sample]
    X.append(full.astype(np.float16)); y.append(signs.index(r["sign"]))
    pid.append(int(r["participant_id"])); sid.append(int(r["sequence_id"]))
np.savez(OUT, X=np.stack(X), y=np.array(y), participant=np.array(pid), sequence=np.array(sid),
         signs=np.array(signs))
print("saved", OUT, np.stack(X).shape, "participants", len(set(pid)), flush=True)

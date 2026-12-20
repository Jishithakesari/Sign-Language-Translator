"""Single-sequence CPU inference latency (1 thread) for each model, using the
fold-5 weights, and writes results.json combining all models.
Usage (set OPENBLAS_NUM_THREADS=1): python latency.py <results_dir>"""
import json
import os
import platform
import sys
import time

import numpy as np

import nn

OUT = sys.argv[1]
T, F = 30, (321 if os.environ.get("FEAT") == "v3" else 258)
classes = json.load(open(os.path.join(OUT, "folds.json")))["classes"]
allres = {}
for name in ["RNN-LSTM", "CNN-LSTM", "CNN"]:
    res = json.load(open(os.path.join(OUT, f"result_{name}.json")))
    m = nn.BUILDERS[name](np.random.default_rng(0), T, F, len(classes))
    w = np.load(os.path.join(OUT, f"weights_{name}_fold5.npz"))
    m.set_state({k.replace("__", ":"): w[k] for k in w.files if "__" in k})
    x = np.random.default_rng(1).normal(size=(1, T, F)).astype(np.float32)
    for _ in range(5):
        m.forward(x, False)
    ts = []
    for _ in range(100):
        t = time.perf_counter(); m.forward(x, False); ts.append(time.perf_counter() - t)
    res["cpu_latency_ms"] = float(np.median(ts) * 1000)
    res["model_mb"] = res["params"] * 4 / 1e6
    allres[name] = res
    print(f"{name}: {res['cpu_latency_ms']:.2f} ms, {res['model_mb']:.2f} MB")
json.dump(allres, open(os.path.join(OUT, "results.json"), "w"), indent=1)
json.dump({"impl": "NumPy " + np.__version__, "python": platform.python_version(),
           "cpu": "Intel Core i7-14700HX", "threads_latency": 1},
          open(os.path.join(OUT, "run_meta.json"), "w"), indent=1)

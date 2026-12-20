"""
Re-run of the three-model comparison under one shared, leakage-free protocol
(addresses Reviewer 3: uniform train/validation/test scheme, same test samples).

Protocol
- Data: 203 original WLASL videos, 19 glosses, each stored as a (30, 1662)
  MediaPipe Holistic array. Augmented copies (aug_noise_*, aug_scale_*) of a
  video are used ONLY when that video is in the training portion of a fold.
- Stratified 5-fold cross-validation at the video level. Every video is in the
  test fold exactly once, so each model is tested on the same 203 samples.
- Inside each training portion, 15% of videos (stratified) are held out as a
  validation set for early stopping. Test videos are never seen in training.
- Identical input (30 x 1662), per-feature standardisation fitted on training
  data only, identical optimiser and stopping rules for all three models.

Usage:  python run_experiments.py <data_dir> <out_dir>
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
from tensorflow.keras import layers, models  # noqa: E402

DATA_DIR = sys.argv[1]
OUT_DIR = sys.argv[2]
os.makedirs(OUT_DIR, exist_ok=True)

N_FOLDS = 5
SEED = 42
T, F = 30, 1662
EPOCHS = 150
BATCH = 16
LR = 1e-3
PATIENCE = 20


# ---------------------------------------------------------------- data
def load_data():
    classes = sorted(d for d in os.listdir(DATA_DIR)
                     if os.path.isdir(os.path.join(DATA_DIR, d)))
    vids, labels, X_orig, X_aug = [], [], [], []
    for ci, c in enumerate(classes):
        files = sorted(os.listdir(os.path.join(DATA_DIR, c)))
        for f in files:
            if f.startswith("aug_") or not f.endswith(".npy"):
                continue
            vid = f[:-4]
            x = np.load(os.path.join(DATA_DIR, c, f)).astype("float32")
            assert x.shape == (T, F), (c, f, x.shape)
            augs = []
            for pre in ("aug_noise_", "aug_scale_"):
                p = os.path.join(DATA_DIR, c, pre + f)
                if os.path.exists(p):
                    a = np.load(p).astype("float32")
                    assert a.shape == (T, F)
                    augs.append(a)
            vids.append(vid)
            labels.append(ci)
            X_orig.append(x)
            X_aug.append(augs)
    return classes, np.array(vids), np.array(labels), np.stack(X_orig), X_aug


# ---------------------------------------------------------------- models
def spatial_frontend(inp):
    x = layers.TimeDistributed(layers.Reshape((F, 1)))(inp)
    x = layers.TimeDistributed(layers.Conv1D(32, 3, activation="relu", padding="same"))(x)
    x = layers.TimeDistributed(layers.MaxPooling1D(4))(x)
    x = layers.TimeDistributed(layers.Conv1D(64, 3, activation="relu", padding="same"))(x)
    x = layers.TimeDistributed(layers.MaxPooling1D(4))(x)
    x = layers.TimeDistributed(layers.Flatten())(x)
    return x


def build_cnn(n):
    # Same per-frame spatial CNN as the CNN-LSTM, but frames are combined by
    # temporal average pooling instead of an LSTM (no sequence modelling).
    inp = layers.Input((T, F))
    x = spatial_frontend(inp)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(n, activation="softmax")(x)
    return models.Model(inp, out, name="CNN")


def build_cnn_lstm(n):
    # Architecture from 02b_train_cnn_lstm.py
    inp = layers.Input((T, F))
    x = spatial_frontend(inp)
    x = layers.LSTM(64, return_sequences=True)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LSTM(32)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(n, activation="softmax")(x)
    return models.Model(inp, out, name="CNN_LSTM")


def build_rnn_lstm(n):
    # Architecture from 02a_train_rnn_lstm.py, fed the same 1662-d input
    inp = layers.Input((T, F))
    x = layers.LSTM(128, return_sequences=True)(inp)
    x = layers.Dropout(0.5)(x)
    x = layers.LSTM(256, return_sequences=True)(x)
    x = layers.Dropout(0.5)(x)
    x = layers.LSTM(128)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n, activation="softmax")(x)
    return models.Model(inp, out, name="RNN_LSTM")


BUILDERS = {"CNN": build_cnn, "CNN-LSTM": build_cnn_lstm, "RNN-LSTM": build_rnn_lstm}


# ---------------------------------------------------------------- helpers
def _np(o):
    return o.item() if hasattr(o, "item") else str(o)


def expand(idx, X_orig, X_aug, y):
    xs, ys = [], []
    for i in idx:
        xs.append(X_orig[i]); ys.append(y[i])
        for a in X_aug[i]:
            xs.append(a); ys.append(y[i])
    return np.stack(xs), np.array(ys)


def standardise(train, *others):
    mu = train.reshape(-1, F).mean(0)
    sd = train.reshape(-1, F).std(0)
    sd[sd < 1e-6] = 1.0
    f = lambda a: ((a - mu) / sd).astype("float32")
    return (f(train),) + tuple(f(o) for o in others)


def latency_ms(model, sample, runs=100):
    x = sample[None]
    with tf.device("/CPU:0"):  # latency is reported for CPU inference
        xc = tf.constant(x)
        model(xc, training=False)  # warm-up
        t = time.perf_counter()
        for _ in range(runs):
            model(xc, training=False)
        keras_ms = (time.perf_counter() - t) / runs * 1000
    tfl_ms, tfl_kb = None, None
    try:
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS,
                                          tf.lite.OpsSet.SELECT_TF_OPS]
        conv._experimental_lower_tensor_list_ops = False
        buf = conv.convert()
        tfl_kb = len(buf) / 1024
        it = tf.lite.Interpreter(model_content=buf, num_threads=1)
        it.allocate_tensors()
        i_in = it.get_input_details()[0]["index"]
        i_out = it.get_output_details()[0]["index"]
        it.set_tensor(i_in, x); it.invoke(); it.get_tensor(i_out)
        t = time.perf_counter()
        for _ in range(runs):
            it.set_tensor(i_in, x); it.invoke(); it.get_tensor(i_out)
        tfl_ms = (time.perf_counter() - t) / runs * 1000
    except Exception as e:  # report, do not hide
        print("TFLite conversion failed:", repr(e)[:300])
    return keras_ms, tfl_ms, tfl_kb


# ---------------------------------------------------------------- main
def main():
    classes, vids, y, X_orig, X_aug = load_data()
    n = len(classes)
    print(f"{len(vids)} videos, {n} classes, "
          f"{sum(len(a) for a in X_aug)} augmented copies")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(len(y)), y))
    json.dump({"classes": classes,
               "folds": [{"test": vids[te].tolist()} for _, te in folds]},
              open(os.path.join(OUT_DIR, "folds.json"), "w"), indent=1)

    results = {}
    for name, build in BUILDERS.items():
        y_true_all, y_pred_all, fold_rows = [], [], []
        for k, (tr, te) in enumerate(folds):
            tf.keras.utils.set_random_seed(SEED + k)
            tr_i, va_i = train_test_split(tr, test_size=0.15, stratify=y[tr],
                                          random_state=SEED + k)
            Xtr, ytr = expand(tr_i, X_orig, X_aug, y)      # train + its augments
            Xva, yva = X_orig[va_i], y[va_i]               # originals only
            Xte, yte = X_orig[te], y[te]                   # originals only
            Xtr, Xva, Xte, Xtr_orig = standardise(Xtr, Xva, Xte, X_orig[tr_i])

            model = build(n)
            model.compile(optimizer=tf.keras.optimizers.Adam(LR),
                          loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                                    restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                        patience=8, min_lr=1e-5)]
            t0 = time.time()
            h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS,
                          batch_size=BATCH, callbacks=cbs, verbose=0)
            secs = time.time() - t0
            best = int(np.argmin(h.history["val_loss"]))
            pred = model.predict(Xte, verbose=0).argmax(1)
            tr_acc = accuracy_score(y[tr_i], model.predict(Xtr_orig, verbose=0).argmax(1))
            row = dict(fold=k + 1, n_train_videos=len(tr_i), n_train_seqs=len(Xtr),
                       n_val=len(va_i), n_test=len(te),
                       epochs_run=len(h.history["loss"]), best_epoch=best + 1,
                       train_acc=tr_acc, val_acc=float(h.history["val_accuracy"][best]),
                       test_acc=accuracy_score(yte, pred),
                       test_f1_w=f1_score(yte, pred, average="weighted", zero_division=0),
                       test_f1_macro=f1_score(yte, pred, average="macro", zero_division=0),
                       train_seconds=secs)
            print(name, row, flush=True)
            fold_rows.append(row)
            y_true_all += yte.tolist(); y_pred_all += pred.tolist()

        params = int(model.count_params())
        k_ms, t_ms, t_kb = latency_ms(model, Xte[0])
        yt, yp = np.array(y_true_all), np.array(y_pred_all)
        rep = classification_report(yt, yp, target_names=classes, digits=2, zero_division=0)
        rep_d = classification_report(yt, yp, target_names=classes, output_dict=True, zero_division=0)
        cm = confusion_matrix(yt, yp)
        np.save(os.path.join(OUT_DIR, f"cm_{name}.npy"), cm)
        open(os.path.join(OUT_DIR, f"report_{name}.txt"), "w").write(rep)
        accs = [r["test_acc"] for r in fold_rows]
        f1s = [r["test_f1_w"] for r in fold_rows]
        results[name] = dict(
            folds=fold_rows, report=rep_d, params=params,
            pooled_acc=accuracy_score(yt, yp),
            pooled_f1_w=f1_score(yt, yp, average="weighted", zero_division=0),
            pooled_f1_macro=f1_score(yt, yp, average="macro", zero_division=0),
            pooled_prec_macro=precision_score(yt, yp, average="macro", zero_division=0),
            pooled_rec_macro=recall_score(yt, yp, average="macro", zero_division=0),
            pooled_prec_w=precision_score(yt, yp, average="weighted", zero_division=0),
            acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)),
            f1w_mean=float(np.mean(f1s)), f1w_std=float(np.std(f1s)),
            train_acc_mean=float(np.mean([r["train_acc"] for r in fold_rows])),
            val_acc_mean=float(np.mean([r["val_acc"] for r in fold_rows])),
            keras_latency_ms=k_ms, tflite_latency_ms=t_ms, tflite_kb=t_kb,
            y_true=y_true_all, y_pred=y_pred_all)
        print(f"== {name}: acc {np.mean(accs):.3f}±{np.std(accs):.3f} "
              f"F1w {np.mean(f1s):.3f}  params {params}  "
              f"keras {k_ms:.1f} ms  tflite {t_ms} ms", flush=True)
        print(rep, flush=True)
        json.dump(results, open(os.path.join(OUT_DIR, "results.json"), "w"), indent=1, default=_np)

    cpu = os.environ.get("PROCESSOR_IDENTIFIER", "")
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
               if l.startswith("model name")][0]
    except Exception:
        pass
    meta = dict(tf=tf.__version__, cpu=cpu,
                gpus=[d.name for d in tf.config.list_physical_devices("GPU")],
                n_folds=N_FOLDS, epochs=EPOCHS, batch=BATCH, lr=LR, patience=PATIENCE,
                seed=SEED)
    json.dump(meta, open(os.path.join(OUT_DIR, "run_meta.json"), "w"), indent=1, default=_np)
    print("DONE")


if __name__ == "__main__":
    main()

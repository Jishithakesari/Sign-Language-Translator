"""Improved training for the 19-sign GISLR task (signer-independent).

Same three architectures, same participant folds (folds.json from prep_mw.py).
Changes, all using training signers only:
  1. Landmark augmentation during training: random temporal crop/speed, rotation and
     anisotropic scaling around the mouth centre, small hand offset, coordinate noise.
  2. Pre-training on all 250 signs of the TRAINING participants (validation and test
     participants are excluded), then the output layer is replaced by a 19-way layer
     and the whole network is fine-tuned on the 19 signs.
Standardised features are clipped to [-5, 5] (rare extreme hand-shape values).
Model selection / early stopping use the validation participants only; test
participants are touched once, after training, to compute the reported scores.

Usage:
  FOLD=k python train2.py train <out_dir> <model>
  (merge with: python run_gislr.py merge <out_dir> <model>)
Env: PRE_EPOCHS (default 20), AUG (default 1), PRE (default 1)
"""
import csv
import json
import os
import pickle
import sys
import time

import numpy as np

import nn

MW = os.environ.get("GISLR_MW", "C:/Users/jishi/gislr_mw")  # folder with X.npy and NON_EMPTY_FRAME_IDXS.npy
KG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kaggle_gislr")
T = 30
SEED = 42
VEL = os.environ.get("VEL", "0") == "1"
FD = 362 if VEL else 221


def load_meta():
    rows = list(csv.DictReader(open(os.path.join(KG, "train_index.csv"))))
    smap = json.load(open(os.path.join(KG, "sign_to_prediction_index_map.json")))
    signs19 = json.load(open(os.path.join(KG, "selected_signs.json")))["signs"]
    part = np.array([int(r["participant_id"]) for r in rows])
    y250 = np.array([smap[r["sign"]] for r in rows])
    y19 = np.array([signs19.index(r["sign"]) if r["sign"] in signs19 else -1 for r in rows])
    import prep_mw
    X, nef = prep_mw.load_mw(MW)
    nvalid = np.maximum((nef >= 0).sum(1), 1)
    return X, nvalid, part, y250, y19, signs19


def feats_batch(X, idx, nvalid, rng=None):
    """Vectorised version of prep_mw.feats for a batch, with optional augmentation."""
    x = np.nan_to_num(np.asarray(X[np.sort(idx)], np.float32))
    order = np.argsort(np.argsort(idx))
    x = x[order]
    n = nvalid[idx].astype(np.float32)
    B = len(idx)
    if rng is not None:
        a = rng.uniform(0, 0.15, B) * (n - 1)
        b = (n - 1) - rng.uniform(0, 0.15, B) * (n - 1)
    else:
        a, b = np.zeros(B), n - 1
    s = a[:, None] + (b - a)[:, None] * np.linspace(0, 1, T)[None]
    lo = np.floor(s).astype(int); hi = np.minimum(lo + 1, (n - 1).astype(int)[:, None])
    w = (s - lo)[..., None, None].astype(np.float32)
    ar = np.arange(B)[:, None]
    x = x[ar, lo] * (1 - w) + x[ar, hi] * w                       # (B, T, 66, 3)
    lips, hand, arm = x[:, :, :40], x[:, :, 40:61], x[:, :, 61:]
    lp = np.abs(lips).sum((2, 3)) > 0                              # (B, T)
    hp = np.abs(hand).sum((2, 3)) > 0
    ap = np.abs(arm).sum(-1) > 0                                   # (B, T, 5)
    cnt = np.maximum(lp.sum(1), 1)[:, None]
    c = (lips[..., :2] * lp[..., None, None]).sum((1, 2)) / (cnt * 40)          # (B, 2)
    wd = (np.linalg.norm(lips[:, :, 0, :2] - lips[:, :, 10, :2], axis=-1) * lp).sum(1) / cnt[:, 0]
    nol = lp.sum(1) == 0
    c[nol] = [0.5, 0.4]; wd[nol] = 0.05
    wd = np.maximum(wd, 1e-3)
    C = np.concatenate([c, np.zeros((B, 1), np.float32)], 1)[:, None, None]
    hpos = (hand - C) / wd[:, None, None, None]
    apos = (arm - C) / wd[:, None, None, None]
    lsh = (lips[..., :2] - c[:, None, None]) / wd[:, None, None, None]
    rel = hand - hand[:, :, :1]
    if rng is not None:
        th = np.deg2rad(rng.uniform(-15, 15, B)).astype(np.float32)
        sx = rng.uniform(0.85, 1.15, B).astype(np.float32); sy = rng.uniform(0.85, 1.15, B).astype(np.float32)
        R = np.stack([np.stack([np.cos(th) * sx, -np.sin(th) * sy], -1),
                      np.stack([np.sin(th) * sx, np.cos(th) * sy], -1)], -2)   # (B, 2, 2)
        rot = lambda p: np.einsum("bij,b...j->b...i", R, p)
        hpos = np.concatenate([rot(hpos[..., :2]), hpos[..., 2:]], -1)
        apos = np.concatenate([rot(apos[..., :2]), apos[..., 2:]], -1)
        lsh = rot(lsh)
        th2 = np.deg2rad(rng.uniform(-10, 10, B)).astype(np.float32)
        R2 = np.stack([np.stack([np.cos(th2), -np.sin(th2)], -1), np.stack([np.sin(th2), np.cos(th2)], -1)], -2)
        rel = np.concatenate([np.einsum("bij,b...j->b...i", R2, rel[..., :2]), rel[..., 2:]], -1)
        hpos = hpos + rng.normal(0, 0.15, (B, 1, 1, 3)).astype(np.float32)
    palm = np.linalg.norm(rel[:, :, 9, :2], axis=-1)[..., None, None]
    hshape = rel / np.maximum(palm, 1e-6)
    hpos = np.where(hp[..., None, None], hpos, 0)
    hshape = np.where(hp[..., None, None], hshape, 0)
    apos = np.where(ap[..., None], apos, 0)
    lsh = np.where(lp[..., None, None], lsh, 0)
    F = np.concatenate([hpos.reshape(B, T, -1), hshape.reshape(B, T, -1),
                        apos.reshape(B, T, -1), lsh.reshape(B, T, -1)], -1).astype(np.float32)
    if rng is not None:
        F = F + rng.normal(0, 0.02, F.shape).astype(np.float32) * (F != 0)
    if VEL:  # frame-to-frame change of hand position, hand shape and arm points (141 values)
        M = F[..., :141]
        ok = (M != 0) & (np.roll(M, 1, axis=1) != 0)
        V = np.where(ok, M - np.roll(M, 1, axis=1), 0)
        V[:, 0] = 0
        F = np.concatenate([F, V.astype(np.float32)], -1)
    return F


KD_ALPHA, KD_TEMP = 0.5, 2.0  # fixed in advance, not tuned


def kd_loss_grad(model, x, y, pt):
    """Knowledge distillation: (1-a) * cross-entropy + a * T^2 * KL(teacher_T || student_T)."""
    z = model.forward(x, True); n = len(y)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    zs = z / KD_TEMP; ps = np.exp(zs - zs.max(1, keepdims=True)); ps /= ps.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    d = p.copy(); d[np.arange(n), y] -= 1
    d = (((1 - KD_ALPHA) * d + KD_ALPHA * KD_TEMP * (ps - pt)) / n).astype(np.float32)
    for l in reversed(model.layers):
        d = l.backward(d)
    return loss


def teacher_probs(teacher, x):
    zt = teacher.forward(x, False) / KD_TEMP
    pt = np.exp(zt - zt.max(1, keepdims=True))
    return pt / pt.sum(1, keepdims=True)


def load_state(model, path):
    w = np.load(path)
    model.set_state({kk.replace("__", ":"): w[kk] for kk in w.files if kk not in ("mu", "sd")})
    return w["mu"], w["sd"]


def run_phase(model, opt, X, nvalid, tr_idx, ytr, va_F, yva, rng, mu, sd, aug, batch,
              max_epochs, patience, lr_pat, min_lr, tag, log, cosine=False, ckpt=None, teacher=None):
    best, state, wait, lr_wait, hist = np.inf, None, 0, 0, []
    t0 = time.time(); lr0 = opt.lr; start = 0
    if ckpt and os.path.exists(ckpt):  # resume after an interruption (e.g. a system restart)
        with open(ckpt, "rb") as f:
            c = pickle.load(f)
        if "model" in c:  # older, larger checkpoint format
            model.__dict__.update(c["model"].__dict__)
        else:
            model.set_state(c["cur"])
            for l, st in zip(model.layers, c["lrng"]):
                if st is not None:
                    l.rng.bit_generator.state = st
        opt.m, opt.v, opt.t, opt.lr = c["m"], c["v"], c["t"], c["lr"]
        rng.bit_generator.state = c["rng"]
        best, state, wait, lr_wait, hist, lr0, start = (c["best"], c["state"], c["wait"], c["lr_wait"],
                                                        c["hist"], c["lr0"], c["ep"] + 1)
        print(f"{tag} resumed after epoch {start}", flush=True, file=log)
        if c["done"]:
            model.set_state(state)
            return hist
    for ep in range(start, max_epochs):
        if cosine:  # cosine decay from lr0 to min_lr over max_epochs
            opt.lr = min_lr + 0.5 * (lr0 - min_lr) * (1 + np.cos(np.pi * ep / max_epochs))
        perm = rng.permutation(len(tr_idx)); tl = []
        for s in range(0, len(perm), batch):
            b = perm[s:s + batch]
            Fb = feats_batch(X, tr_idx[b], nvalid, rng if aug else None)
            xb = np.clip((Fb - mu) / sd, -5, 5).astype(np.float32)
            if teacher is None:
                tl.append(model.loss_grad(xb, ytr[b], train=True))
            else:
                tl.append(kd_loss_grad(model, xb, ytr[b], teacher_probs(teacher, xb)))
            opt.step()
        p = model.predict_proba(va_F, 256)
        vl = float(-np.log(p[np.arange(len(yva)), yva] + 1e-12).mean()); vacc = float((p.argmax(1) == yva).mean())
        hist.append((float(np.mean(tl)), vl, vacc, opt.lr))
        if vl < best - 1e-6:
            best, state, wait, lr_wait = vl, model.get_state(), 0, 0
        else:
            wait += 1; lr_wait += 1
            if lr_wait >= lr_pat and not cosine:
                opt.lr = max(min_lr, opt.lr * 0.5); lr_wait = 0
        print(f"{tag} ep {ep + 1}: train {np.mean(tl):.3f} val {vl:.3f}/{vacc:.3f} lr {opt.lr:.1e} "
              f"({time.time() - t0:.0f}s)", flush=True, file=log)
        done = wait >= patience or ep == max_epochs - 1
        if ckpt:
            tmp = ckpt + ".tmp"
            with open(tmp, "wb") as f:
                lrng = [l.rng.bit_generator.state if hasattr(l, "rng") and hasattr(l.rng, "bit_generator") else None
                        for l in model.layers]
                pickle.dump(dict(cur=model.get_state(), lrng=lrng, m=opt.m, v=opt.v, t=opt.t, lr=opt.lr, rng=rng.bit_generator.state,
                                 best=best, state=state, wait=wait, lr_wait=lr_wait, hist=hist, lr0=lr0,
                                 ep=ep, done=done), f, protocol=4)
            os.replace(tmp, ckpt)
        if wait >= patience:
            break
    model.set_state(state)
    return hist


def train(out, name):
    k = int(os.environ["FOLD"]) - 1
    if os.path.exists(os.path.join(out, f"fold_{name}_{k + 1}.json")):
        return  # this fold is already finished
    aug = os.environ.get("AUG", "1") == "1"
    pre = os.environ.get("PRE", "1") == "1"
    pre_epochs = int(os.environ.get("PRE_EPOCHS", "20"))
    meta = json.load(open(os.path.join(out, "folds.json")))
    fd = meta["folds"][k]
    X, nvalid, part, y250, y19, signs = load_meta()
    if "test_rows" in fd:  # signer-dependent protocol: split by recording, not by signer
        is_te = np.zeros(len(part), bool); is_te[fd["test_rows"]] = True
        is_va = np.zeros(len(part), bool); is_va[fd["val_rows"]] = True
    else:
        te_p, va_p = fd["test_participants"], fd["val_participants"]
        is_te, is_va = np.isin(part, te_p), np.isin(part, va_p)
    is_tr = ~is_te & ~is_va
    in19 = y19 >= 0
    tr19, va19, te19 = np.where(is_tr & in19)[0], np.where(is_va & in19)[0], np.where(is_te & in19)[0]
    rng = np.random.default_rng(SEED + k)
    log = sys.stdout
    # standardisation from un-augmented training-signer data (all signs if pre-training)
    base = np.where(is_tr)[0] if pre else tr19
    sub = np.sort(rng.choice(base, min(6000, len(base)), replace=False))
    Fs = feats_batch(X, sub, nvalid).reshape(-1, FD)
    mu = Fs.mean(0); sd = Fs.std(0); sd[sd < 1e-6] = 1
    z = lambda F: np.clip((F - mu) / sd, -5, 5).astype(np.float32)
    Fva19 = z(feats_batch(X, va19, nvalid)); Fte19 = z(feats_batch(X, te19, nvalid))
    t0 = time.time(); hist_pre = []
    if pre:
        model = nn.BUILDERS[name](np.random.default_rng(SEED + 100 + k), T, FD, 250)
        tr_all = np.where(is_tr)[0]
        if os.environ.get("SMOKE"):
            tr_all = tr_all[:1500]
        va_all = np.where(is_va)[0]
        va_sub = np.sort(np.random.default_rng(SEED).choice(va_all, min(4000, len(va_all)), replace=False))
        Fva_all = z(feats_batch(X, va_sub, nvalid))
        opt = nn.Adam(model, 1e-3)
        pre_from = os.environ.get("PRE_FROM")
        if pre_from:  # reuse a finished pre-training of this fold (same split, same standardisation)
            mu0, sd0 = load_state(model, os.path.join(pre_from, f"pre_{name}_fold{k + 1}.npz"))
            assert np.allclose(mu0, mu) and np.allclose(sd0, sd), "standardisation differs"
            hist_pre = json.load(open(os.path.join(pre_from, f"fold_{name}_{k + 1}.json")))["history_pre"]
            if os.environ.get("FT_SEED"):  # another independent fine-tuning run (ensemble member)
                rng = np.random.default_rng(int(os.environ["FT_SEED"]) + k)
                for l in model.layers:
                    if hasattr(l, "rng"):
                        l.rng = np.random.default_rng(int(os.environ["FT_SEED"]) + 1000 + k)
        else:
          hist_pre = run_phase(model, opt, X, nvalid, tr_all, y250[tr_all], Fva_all, y250[va_sub], rng, mu, sd,
                             aug, 64, pre_epochs, pre_epochs, 3, 1e-5, f"{name} f{k + 1} pre", log, cosine=True,
                             ckpt=os.path.join(out, f"ckpt_pre_{name}_fold{k + 1}.pkl"))
        st = model.get_state()
        np.savez(os.path.join(out, f"pre_{name}_fold{k + 1}.npz"), mu=mu, sd=sd,
                 **{kk.replace(":", "__"): v for kk, v in st.items()})
        # 19-way head initialised from the pre-trained rows of the 19 selected signs
        last = model.layers[-1]
        smap = json.load(open(os.path.join(KG, "sign_to_prediction_index_map.json")))
        cols = [smap[sg] for sg in signs]
        head = nn.Dense(np.random.default_rng(SEED + 200 + k), last.params["W"].shape[0], 19)
        head.params["W"][...] = last.params["W"][:, cols]
        head.params["b"][...] = last.params["b"][cols]
        model.layers[-1] = head
        lr2 = 2e-4
    else:
        model = nn.BUILDERS[name](np.random.default_rng(SEED + 100 + k), T, FD, 19)
        lr2 = 1e-3
    opt = nn.Adam(model, lr2)
    teacher = None
    kd_dir = os.environ.get("KD_TEACHER")
    if kd_dir:  # RNN-LSTM trained on this fold's training recordings only
        teacher = nn.BUILDERS["RNN-LSTM"](np.random.default_rng(0), T, FD, 19)
        mu_t, sd_t = load_state(teacher, os.path.join(kd_dir, f"weights_RNN-LSTM_fold{k + 1}.npz"))
        assert np.allclose(mu_t, mu) and np.allclose(sd_t, sd), "teacher standardisation differs"
    hist = run_phase(model, opt, X, nvalid, tr19, y19[tr19], Fva19, y19[va19], rng, mu, sd, aug, 16,
                     2 if os.environ.get("SMOKE") else 150, 15, 6, 1e-5, f"{name} f{k + 1} fine", log,
                     ckpt=os.path.join(out, f"ckpt_fine_{name}_fold{k + 1}.pkl"), teacher=teacher)
    def tta(idx, F_clean, n_views=8):
        r = np.random.default_rng(999)
        p = model.predict_proba(F_clean, 256)
        for _ in range(n_views):
            p = p + model.predict_proba(z(feats_batch(X, idx, nvalid, r)), 256)
        return p / (n_views + 1)
    pva_plain = model.predict_proba(Fva19, 256); pva_tta = tta(va19, Fva19)
    acc = lambda p, yy: float((p.argmax(1) == yy).mean())
    use_tta = acc(pva_tta, y19[va19]) > acc(pva_plain, y19[va19])  # decided on validation signers
    pva = pva_tta if use_tta else pva_plain
    pte = tta(te19, Fte19) if use_tta else model.predict_proba(Fte19, 256)
    sub_tr = np.sort(rng.choice(tr19, min(2000, len(tr19)), replace=False))
    ptr = model.predict_proba(z(feats_batch(X, sub_tr, nvalid)), 256)
    yte = y19[te19]; pred = pte.argmax(1)
    from run_gislr import report
    rep, _ = report(yte, pred, signs)
    row = dict(fold=k + 1, n_train=int(len(tr19)), n_val=int(len(va19)), n_test=int(len(te19)),
               n_pretrain=int(is_tr.sum()) if pre else 0, epochs_pre=len(hist_pre), epochs_run=len(hist),
               best_epoch=int(np.argmin([h[1] for h in hist]) + 1),
               train_acc=float((ptr.argmax(1) == y19[sub_tr]).mean()),
               val_acc=float((pva.argmax(1) == y19[va19]).mean()), test_acc=float((pred == yte).mean()),
               test_f1_w=rep["weighted avg"]["f1-score"], test_f1_macro=rep["macro avg"]["f1-score"],
               train_seconds=time.time() - t0, use_tta=bool(use_tta),
               val_acc_plain=acc(pva_plain, y19[va19]), val_acc_tta=acc(pva_tta, y19[va19]), history_pre=hist_pre, history=hist,
               y_true=yte.tolist(), y_pred=pred.tolist(), sequence_ids_test=te19.tolist())
    json.dump(row, open(os.path.join(out, f"fold_{name}_{k + 1}.json"), "w"))
    st = model.get_state()
    np.savez(os.path.join(out, f"weights_{name}_fold{k + 1}.npz"), mu=mu, sd=sd,
             **{kk.replace(":", "__"): v for kk, v in st.items()})
    print(name, {kk: v for kk, v in row.items() if not isinstance(v, list)}, flush=True)


if __name__ == "__main__":
    train(sys.argv[2], sys.argv[3])

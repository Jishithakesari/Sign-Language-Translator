"""Richer landmark features for the improvement round (chosen on validation data only).
Input: (..., T, 1662) raw MediaPipe Holistic. All variants are body-normalised
(shoulder midpoint origin, shoulder-width scale)."""
import numpy as np

UPPER = list(range(23))  # pose landmarks 0-22: face points, shoulders, arms, hands, hips
POSE_SWAP = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21]


def _split(X):
    sh = X.shape[:-1]
    pose = X[..., :132].reshape(*sh, 33, 4)[..., :3].astype(np.float32)
    lh = X[..., 1536:1599].reshape(*sh, 21, 3).astype(np.float32)
    rh = X[..., 1599:1662].reshape(*sh, 21, 3).astype(np.float32)
    return pose, lh, rh


def _norm_params(pose):
    ls, rs = pose[..., 11, :], pose[..., 12, :]
    centre = (ls + rs) / 2
    scale = np.linalg.norm((ls - rs)[..., :2], axis=-1)
    ok = scale > 1e-6
    for i in np.ndindex(*pose.shape[:-3]):
        o = ok[i]
        if o.any():
            centre[i][~o] = centre[i][o].mean(0)
            scale[i][~o] = scale[i][o].mean()
        else:
            centre[i][:] = 0.5; scale[i][:] = 1.0
    return centre[..., None, :], scale[..., None, None]


def _present(h):
    return np.abs(h).sum((-1, -2)) > 0  # (..., T)


def _fill_missing(h):
    """Linear interpolation of a hand across frames where it is not detected
    (nearest value at the ends). Frames of a video with no detection stay zero."""
    h = h.copy()
    pres = _present(h)
    T = h.shape[-3]
    t = np.arange(T)
    for i in np.ndindex(*h.shape[:-3]):
        p = pres[i]
        if p.sum() == 0 or p.all():
            continue
        src = h[i][p].reshape(p.sum(), -1)
        filled = np.stack([np.interp(t, t[p], src[:, k]) for k in range(src.shape[1])], 1)
        h[i] = filled.reshape(T, 21, 3)
    return h


def build(X, fill=True, shape=True, vel=True, upper=True):
    pose, lh, rh = _split(X)
    c, s = _norm_params(pose)
    if fill:
        lh, rh = _fill_missing(lh), _fill_missing(rh)
    lp, rp = _present(lh)[..., None, None], _present(rh)[..., None, None]
    pose_n = (pose - c) / s
    if upper:
        pose_n = pose_n[..., UPPER, :]
    lh_n = np.where(lp, (lh - c) / s, 0)
    rh_n = np.where(rp, (rh - c) / s, 0)
    parts = [pose_n, lh_n, rh_n]
    if shape:  # hand shape: joints relative to wrist, scaled by palm size (wrist->middle MCP)
        for h, p in ((lh, lp), (rh, rp)):
            rel = h - h[..., :1, :]
            size = np.linalg.norm(rel[..., 9, :2], axis=-1)[..., None, None]
            parts.append(np.where(p, rel / np.maximum(size, 1e-6), 0))
    sh = X.shape[:-1]
    F = np.concatenate([p.reshape(*sh, -1) for p in parts], -1)
    if vel:
        d = np.diff(F, axis=-2, prepend=F[..., :1, :])
        F = np.concatenate([F, d], -1)
    return F.astype(np.float32)


def mirror(X):
    """Left/right mirror of a raw (..., T, 1662) array: flip x around 0.5, swap hands
    and paired pose landmarks. Used as training augmentation for left-handed signers."""
    X = X.copy()
    sh = X.shape[:-1]
    pose = X[..., :132].reshape(*sh, 33, 4)
    face = X[..., 132:1536].reshape(*sh, 468, 3)
    lh = X[..., 1536:1599].reshape(*sh, 21, 3).copy()
    rh = X[..., 1599:1662].reshape(*sh, 21, 3).copy()
    for arr in (pose, face, lh, rh):
        nz = np.abs(arr[..., :3]).sum(-1) > 0
        arr[..., 0] = np.where(nz, 1.0 - arr[..., 0], 0)
    pose[..., :23, :] = pose[..., POSE_SWAP, :]
    pose[..., 23:, :] = pose[..., [24, 23, 26, 25, 28, 27, 30, 29, 32, 31], :]
    out = X.copy()
    out[..., :132] = pose.reshape(*sh, 132)
    out[..., 132:1536] = face.reshape(*sh, 1404)
    out[..., 1536:1599] = rh.reshape(*sh, 63)
    out[..., 1599:1662] = lh.reshape(*sh, 63)
    return out

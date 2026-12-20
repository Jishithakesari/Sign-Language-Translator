"""Landmark feature variants. Layout of the 1662 MediaPipe Holistic values:
pose 33x(x,y,z,vis)=132 | face 468x3=1404 | left hand 21x3=63 | right hand 21x3=63."""
import numpy as np


def raw(X):
    return X


def body_norm(X):
    """Pose + both hands (258 values) centred on the shoulder midpoint and scaled by
    shoulder width, frame by frame. Missing parts stay zero."""
    X = X.astype(np.float32)
    pose = X[..., :132].reshape(*X.shape[:-1], 33, 4)
    lh = X[..., 1536:1599].reshape(*X.shape[:-1], 21, 3)
    rh = X[..., 1599:1662].reshape(*X.shape[:-1], 21, 3)
    ls, rs = pose[..., 11, :3], pose[..., 12, :3]
    centre = (ls + rs) / 2
    scale = np.linalg.norm((ls - rs)[..., :2], axis=-1)
    has_pose = scale > 1e-6
    # frames without pose: use the video's mean centre/scale
    for i in range(X.shape[0]):
        ok = has_pose[i]
        if ok.any():
            centre[i, ~ok] = centre[i, ok].mean(0)
            scale[i, ~ok] = scale[i, ok].mean()
        else:
            centre[i] = 0.5; scale[i] = 1.0
    c = centre[..., None, :]
    s = scale[..., None, None]
    p = pose.copy()
    p[..., :3] = np.where(np.abs(pose[..., :3]).sum(-1, keepdims=True) > 0, (pose[..., :3] - c) / s, 0)

    def hand(h):
        present = np.abs(h).sum((-1, -2), keepdims=True) > 0
        return np.where(present, (h - c) / s, 0)

    out = np.concatenate([p.reshape(*X.shape[:-1], 132), hand(lh).reshape(*X.shape[:-1], 63),
                          hand(rh).reshape(*X.shape[:-1], 63)], axis=-1)
    return out.astype(np.float32)


VARIANTS = {"raw1662": raw, "bodynorm258": body_norm}

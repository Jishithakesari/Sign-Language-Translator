"""Numerical gradient check of all three models (float64, small sizes, dropout off)."""
import numpy as np
import nn

nn.DT = np.float64
rng = np.random.default_rng(0)
B, T, F, n = 5, 4, 32, 3
x = rng.normal(size=(B, T, F))
y = rng.integers(0, n, size=B)
worst_all = 0.0
for name, build in nn.BUILDERS.items():
    m = build(np.random.default_rng(1), T, F, n)
    for l in m.layers:
        if isinstance(l, nn.Dropout):
            l.rate = 0.0
    m.loss_grad(x, y, train=True)
    worst = 0.0
    for (li, k), l in m.param_items():
        P, G = l.params[k], l.grads[k]
        if isinstance(l, nn.FrameCNN):  # grads live in sub-layers; check through wrapper
            G = l.grads[k]
        idxs = [tuple(rng.integers(0, s) for s in P.shape) for _ in range(6)]
        for ix in idxs:
            old = P[ix]
            P[ix] = old + 1e-5
            lp = m.loss_grad(x, y, train=True)
            P[ix] = old - 1e-5
            lm = m.loss_grad(x, y, train=True)
            P[ix] = old
            num = (lp - lm) / 2e-5
            m.loss_grad(x, y, train=True)
            ana = l.grads[k][ix]
            err = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
            if abs(num) + abs(ana) > 1e-9:
                worst = max(worst, err)
    print(f"{name:9s} worst relative error over sampled params: {worst:.2e}")
    worst_all = max(worst_all, worst)
print("PASS" if worst_all < 1e-4 else "FAIL")

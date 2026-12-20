"""Minimal NumPy neural-network layers that mirror the Keras layers used in the
project (Conv1D, MaxPooling1D, Flatten, LSTM, BatchNormalization, Dense,
Dropout, softmax + cross-entropy, Adam). Used because Windows Smart App Control
on the authors' laptop blocks TensorFlow/PyTorch binaries.
Defaults follow Keras: glorot_uniform kernels, orthogonal recurrent kernels,
unit forget bias, BatchNorm momentum 0.99 / epsilon 1e-3, Adam eps 1e-7."""
import numpy as np

DT = np.float32


def glorot(rng, fan_in, fan_out, shape):
    lim = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-lim, lim, size=shape).astype(DT)


def orthogonal(rng, rows, cols):
    a = rng.normal(size=(max(rows, cols), min(rows, cols)))
    q, r = np.linalg.qr(a)
    q *= np.sign(np.diag(r))
    if rows < cols:
        q = q.T
    return q[:rows, :cols].astype(DT)


class Layer:
    def __init__(self):
        self.params, self.grads = {}, {}

    def forward(self, x, train):
        raise NotImplementedError

    def backward(self, d):
        raise NotImplementedError


class Conv1D(Layer):
    """'same' padding, stride 1. x: (N, L, Cin) -> (N, L, Cout). ReLU fused."""

    def __init__(self, rng, cin, cout, k=3, relu=True):
        super().__init__()
        self.k, self.relu = k, relu
        self.params["W"] = glorot(rng, k * cin, k * cout, (k * cin, cout))
        self.params["b"] = np.zeros(cout, DT)

    def forward(self, x, train):
        N, L, C = x.shape
        p = self.k // 2
        xp = np.pad(x, ((0, 0), (p, self.k - 1 - p), (0, 0)))
        cols = np.stack([xp[:, j:j + L] for j in range(self.k)], axis=2).reshape(N * L, self.k * C)
        out = (cols @ self.params["W"] + self.params["b"]).reshape(N, L, -1)
        if self.relu:
            self.mask = out > 0
            out = out * self.mask
        self.cache = (cols, x.shape)
        return out

    def backward(self, d):
        cols, (N, L, C) = self.cache
        if self.relu:
            d = d * self.mask
        d2 = d.reshape(N * L, -1)
        self.grads["W"] = cols.T @ d2
        self.grads["b"] = d2.sum(0)
        dcols = (d2 @ self.params["W"].T).reshape(N, L, self.k, C)
        p = self.k // 2
        dxp = np.zeros((N, L + self.k - 1, C), DT)
        for j in range(self.k):
            dxp[:, j:j + L] += dcols[:, :, j]
        return dxp[:, p:p + L]


class MaxPool1D(Layer):
    def __init__(self, size=4):
        super().__init__()
        self.s = size

    def forward(self, x, train):
        N, L, C = x.shape
        Lp = L // self.s
        xr = x[:, :Lp * self.s].reshape(N, Lp, self.s, C)
        self.idx = xr.argmax(axis=2)
        self.shape = x.shape
        return np.take_along_axis(xr, self.idx[:, :, None], axis=2)[:, :, 0]

    def backward(self, d):
        N, L, C = self.shape
        Lp = L // self.s
        dxr = np.zeros((N, Lp, self.s, C), DT)
        np.put_along_axis(dxr, self.idx[:, :, None], d[:, :, None], axis=2)
        dx = np.zeros(self.shape, DT)
        dx[:, :Lp * self.s] = dxr.reshape(N, Lp * self.s, C)
        return dx


class FrameCNN(Layer):
    """TimeDistributed(Reshape->Conv1D 32->MaxPool 4->Conv1D 64->MaxPool 4->Flatten).
    x: (B, T, F) -> (B, T, (F//16) * 64)."""

    def __init__(self, rng, F):
        super().__init__()
        self.layers = [Conv1D(rng, 1, 32), MaxPool1D(4), Conv1D(rng, 32, 64), MaxPool1D(4)]
        for i, l in enumerate(self.layers):
            for k, v in l.params.items():
                self.params[f"{i}{k}"] = v

    def forward(self, x, train):
        B, T, F = x.shape
        h = x.reshape(B * T, F, 1)
        for l in self.layers:
            h = l.forward(h, train)
        self.hshape = h.shape
        return h.reshape(B, T, -1)

    def backward(self, d):
        B, T = d.shape[:2]
        d = d.reshape(self.hshape)
        for l in reversed(self.layers):
            d = l.backward(d)
        for i, l in enumerate(self.layers):
            for k, v in l.grads.items():
                self.grads[f"{i}{k}"] = v
        return d.reshape(B, T, -1)


class TimeAverage(Layer):
    def forward(self, x, train):
        self.T = x.shape[1]
        return x.mean(axis=1)

    def backward(self, d):
        return np.repeat(d[:, None, :], self.T, axis=1) / self.T


class LSTM(Layer):
    """Keras LSTM: gates i, f, c, o; tanh / sigmoid; unit forget bias."""

    def __init__(self, rng, din, h, return_sequences=False):
        super().__init__()
        self.h, self.rs = h, return_sequences
        self.params["W"] = glorot(rng, din, 4 * h, (din, 4 * h))
        self.params["U"] = orthogonal(rng, h, 4 * h)
        b = np.zeros(4 * h, DT)
        b[h:2 * h] = 1.0
        self.params["b"] = b

    @staticmethod
    def _sig(z):
        return 1.0 / (1.0 + np.exp(-z))

    def forward(self, x, train):
        B, T, D = x.shape
        H = self.h
        W, U, b = self.params["W"], self.params["U"], self.params["b"]
        xw = (x.reshape(B * T, D) @ W).reshape(B, T, 4 * H) + b
        h = np.zeros((B, H), DT)
        c = np.zeros((B, H), DT)
        hs, cache = [], []
        for t in range(T):
            z = xw[:, t] + h @ U
            i = self._sig(z[:, :H]); f = self._sig(z[:, H:2 * H])
            g = np.tanh(z[:, 2 * H:3 * H]); o = self._sig(z[:, 3 * H:])
            c_prev, h_prev = c, h
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h = o * tc
            cache.append((i, f, g, o, c_prev, h_prev, tc))
            hs.append(h)
        self.cache, self.x = cache, x
        return np.stack(hs, 1) if self.rs else h

    def backward(self, d):
        x = self.x
        B, T, D = x.shape
        H = self.h
        U = self.params["U"]
        dxw = np.zeros((B, T, 4 * H), DT)
        dU = np.zeros_like(U)
        dh_next = np.zeros((B, H), DT)
        dc_next = np.zeros((B, H), DT)
        for t in reversed(range(T)):
            i, f, g, o, c_prev, h_prev, tc = self.cache[t]
            dh = dh_next + (d[:, t] if self.rs else (d if t == T - 1 else 0))
            do = dh * tc
            dc = dh * o * (1 - tc * tc) + dc_next
            di = dc * g; dg = dc * i; df = dc * c_prev
            dc_next = dc * f
            dz = np.concatenate([di * i * (1 - i), df * f * (1 - f),
                                 dg * (1 - g * g), do * o * (1 - o)], axis=1)
            dU += h_prev.T @ dz
            dh_next = dz @ U.T
            dxw[:, t] = dz
        d2 = dxw.reshape(B * T, 4 * H)
        self.grads["W"] = x.reshape(B * T, D).T @ d2
        self.grads["U"] = dU
        self.grads["b"] = d2.sum(0)
        return (d2 @ self.params["W"].T).reshape(B, T, D)


class BatchNorm(Layer):
    def __init__(self, c, momentum=0.99, eps=1e-3):
        super().__init__()
        self.params["g"] = np.ones(c, DT)
        self.params["b"] = np.zeros(c, DT)
        self.rm, self.rv = np.zeros(c, DT), np.ones(c, DT)
        self.m, self.eps = momentum, eps

    def forward(self, x, train):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        if train:
            mu, var = x2.mean(0), x2.var(0)
            self.rm = self.m * self.rm + (1 - self.m) * mu
            self.rv = self.m * self.rv + (1 - self.m) * var
        else:
            mu, var = self.rm, self.rv
        inv = 1.0 / np.sqrt(var + self.eps)
        xh = (x2 - mu) * inv
        self.cache = (xh, inv, shp)
        return (xh * self.params["g"] + self.params["b"]).reshape(shp)

    def backward(self, d):
        xh, inv, shp = self.cache
        d2 = d.reshape(-1, shp[-1])
        M = d2.shape[0]
        self.grads["g"] = (d2 * xh).sum(0)
        self.grads["b"] = d2.sum(0)
        dxh = d2 * self.params["g"]
        dx = inv / M * (M * dxh - dxh.sum(0) - xh * (dxh * xh).sum(0))
        return dx.reshape(shp)


class Dense(Layer):
    def __init__(self, rng, din, dout, relu=False):
        super().__init__()
        self.relu = relu
        self.params["W"] = glorot(rng, din, dout, (din, dout))
        self.params["b"] = np.zeros(dout, DT)

    def forward(self, x, train):
        self.x = x
        out = x @ self.params["W"] + self.params["b"]
        if self.relu:
            self.mask = out > 0
            out = out * self.mask
        return out

    def backward(self, d):
        if self.relu:
            d = d * self.mask
        self.grads["W"] = self.x.T @ d
        self.grads["b"] = d.sum(0)
        return d @ self.params["W"].T


class Dropout(Layer):
    def __init__(self, rng, rate):
        super().__init__()
        self.rng, self.rate = rng, rate

    def forward(self, x, train):
        if not train or self.rate == 0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.rate).astype(DT) / (1 - self.rate)
        return x * self.mask

    def backward(self, d):
        return d if self.mask is None else d * self.mask


class Model:
    def __init__(self, layers, name):
        self.layers, self.name = layers, name

    def forward(self, x, train=False):
        for l in self.layers:
            x = l.forward(x, train)
        return x  # logits

    def predict_proba(self, x, batch=64):
        outs = []
        for s in range(0, len(x), batch):
            z = self.forward(x[s:s + batch], False)
            z = z - z.max(1, keepdims=True)
            e = np.exp(z)
            outs.append(e / e.sum(1, keepdims=True))
        return np.concatenate(outs)

    def loss_grad(self, x, y, train=True):
        z = self.forward(x, train)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        n = len(y)
        loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
        d = p.copy()
        d[np.arange(n), y] -= 1
        d /= n
        for l in reversed(self.layers):
            d = l.backward(d)
        return loss

    def param_items(self):
        for li, l in enumerate(self.layers):
            for k in l.params:
                yield (li, k), l

    def count_params(self):
        n = 0
        for (li, k), l in self.param_items():
            n += l.params[k].size
        for l in self.layers:  # non-trainable BN statistics count in Keras totals
            if isinstance(l, BatchNorm):
                n += l.rm.size + l.rv.size
        return int(n)

    def get_state(self):
        st = {f"{li}:{k}": l.params[k].copy() for (li, k), l in self.param_items()}
        for li, l in enumerate(self.layers):
            if isinstance(l, BatchNorm):
                st[f"{li}:rm"], st[f"{li}:rv"] = l.rm.copy(), l.rv.copy()
        return st

    def set_state(self, st):
        for (li, k), l in self.param_items():
            l.params[k][...] = st[f"{li}:{k}"]
        for li, l in enumerate(self.layers):
            if isinstance(l, BatchNorm):
                l.rm, l.rv = st[f"{li}:rm"].copy(), st[f"{li}:rv"].copy()
            if isinstance(l, FrameCNN):  # keep sub-layer params in sync
                for i, sl in enumerate(l.layers):
                    for k in sl.params:
                        sl.params[k] = l.params[f"{i}{k}"]


class Adam:
    def __init__(self, model, lr=1e-3, b1=0.9, b2=0.999, eps=1e-7):
        self.model, self.lr, self.b1, self.b2, self.eps = model, lr, b1, b2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self):
        self.t += 1
        a = self.lr * np.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        for key, l in self.model.param_items():
            g = l.grads[key[1]]
            if key not in self.m:
                self.m[key] = np.zeros_like(g)
                self.v[key] = np.zeros_like(g)
            self.m[key] = self.b1 * self.m[key] + (1 - self.b1) * g
            self.v[key] = self.b2 * self.v[key] + (1 - self.b2) * g * g
            l.params[key[1]] -= (a * self.m[key] / (np.sqrt(self.v[key]) + self.eps)).astype(DT)


# ---------------------------------------------------------------- the three models
def build_cnn(rng, T, F, n):
    fd = (F // 16) * 64
    return Model([FrameCNN(rng, F), TimeAverage(), Dense(rng, fd, 64, relu=True),
                  Dropout(rng, 0.5), Dense(rng, 64, n)], "CNN")


def build_cnn_lstm(rng, T, F, n):
    fd = (F // 16) * 64
    return Model([FrameCNN(rng, F), LSTM(rng, fd, 64, True), BatchNorm(64),
                  LSTM(rng, 64, 32), Dense(rng, 32, 32, relu=True), Dropout(rng, 0.5),
                  Dense(rng, 32, n)], "CNN-LSTM")


def build_rnn_lstm(rng, T, F, n):
    return Model([LSTM(rng, F, 128, True), Dropout(rng, 0.5), LSTM(rng, 128, 256, True),
                  Dropout(rng, 0.5), LSTM(rng, 256, 128), BatchNorm(128),
                  Dense(rng, 128, 128, relu=True), Dropout(rng, 0.3), Dense(rng, 128, n)],
                 "RNN-LSTM")


BUILDERS = {"CNN": build_cnn, "CNN-LSTM": build_cnn_lstm, "RNN-LSTM": build_rnn_lstm}

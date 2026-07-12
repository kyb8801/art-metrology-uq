"""From-scratch numpy CNN for defect classification on synthetic C-scans.

Why numpy and not a framework: the repo's guarantee is *zero heavy
dependencies, fully reproducible on any CPU* — and a from-scratch
implementation (im2col convolution, backprop, SGD+momentum) documents
that the author understands the machinery, not just the API.

Synthetic C-scan images: each pixel is a resonance-amplitude feature of
the toy stack at one scan position. Three classes:
  0 = intact, 1 = void (compact bright blob), 2 = delamination
  (extended anisotropic streak with opposite contrast).
Speckle-like multiplicative noise + additive Gaussian noise.
This is a *synthetic* task (see LIMITS.md) used to demonstrate an
AI-native metrology pipeline end to end, including calibration (ECE).
"""

from __future__ import annotations

import numpy as np

IMG = 32
N_CLASSES = 3


# ----------------------------------------------------------------------
# Synthetic C-scan data
# ----------------------------------------------------------------------

def _blob(rng, x, y, sx, sy, angle):
    xx, yy = np.meshgrid(np.arange(IMG), np.arange(IMG))
    ca, sa = np.cos(angle), np.sin(angle)
    xr = (xx - x) * ca + (yy - y) * sa
    yr = -(xx - x) * sa + (yy - y) * ca
    return np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))


def make_cscan(rng: np.random.Generator, label: int) -> np.ndarray:
    base = 0.55 + 0.05 * rng.standard_normal()
    img = np.full((IMG, IMG), base)
    if label == 1:  # void: compact bright blob
        x, y = rng.uniform(6, IMG - 6, 2)
        s = rng.uniform(1.5, 3.5)
        img += rng.uniform(0.25, 0.45) * _blob(rng, x, y, s, s * rng.uniform(0.8, 1.2), 0)
    elif label == 2:  # delamination: extended streak, opposite contrast
        x, y = rng.uniform(8, IMG - 8, 2)
        img -= rng.uniform(0.18, 0.35) * _blob(
            rng, x, y, rng.uniform(6, 11), rng.uniform(1.2, 2.5), rng.uniform(0, np.pi)
        )
    img *= 1.0 + 0.06 * rng.standard_normal(img.shape)   # speckle
    img += 0.04 * rng.standard_normal(img.shape)          # additive noise
    return img.astype(np.float64)


def make_dataset(n_per_class: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label in range(N_CLASSES):
        for _ in range(n_per_class):
            X.append(make_cscan(rng, label))
            y.append(label)
    X = np.array(X)[:, None, :, :]  # NCHW
    y = np.array(y)
    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]
    mu, sd = X.mean(), X.std() + 1e-8
    return (X - mu) / sd, y


# ----------------------------------------------------------------------
# Layers (im2col convolution, maxpool, fc)
# ----------------------------------------------------------------------

def _im2col(x, kh, kw):
    n, c, h, w = x.shape
    oh, ow = h - kh + 1, w - kw + 1
    cols = np.empty((n, c, kh, kw, oh, ow), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i, j] = x[:, :, i:i + oh, j:j + ow]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * oh * ow, -1), oh, ow


class Conv:
    def __init__(self, cin, cout, k, rng):
        scale = np.sqrt(2.0 / (cin * k * k))
        self.W = rng.standard_normal((cout, cin * k * k)) * scale
        self.b = np.zeros(cout)
        self.k = k
        self.vW = np.zeros_like(self.W)
        self.vb = np.zeros_like(self.b)

    def forward(self, x):
        self.xshape = x.shape
        cols, oh, ow = _im2col(x, self.k, self.k)
        self.cols, self.oh, self.ow = cols, oh, ow
        out = cols @ self.W.T + self.b
        n = x.shape[0]
        return out.reshape(n, oh, ow, -1).transpose(0, 3, 1, 2)

    def backward(self, g):
        n, cout, oh, ow = g.shape
        gf = g.transpose(0, 2, 3, 1).reshape(-1, cout)
        self.gW = gf.T @ self.cols / n
        self.gb = gf.mean(axis=0) * oh * ow  # scale-consistent with W grad
        gcols = gf @ self.W
        # col2im
        _, c, h, w = self.xshape
        gx = np.zeros(self.xshape)
        gcols = gcols.reshape(n, oh, ow, c, self.k, self.k).transpose(0, 3, 4, 5, 1, 2)
        for i in range(self.k):
            for j in range(self.k):
                gx[:, :, i:i + oh, j:j + ow] += gcols[:, :, i, j]
        return gx

    def step(self, lr, mom):
        self.vW = mom * self.vW - lr * self.gW
        self.vb = mom * self.vb - lr * self.gb
        self.W += self.vW
        self.b += self.vb


class ReLU:
    def forward(self, x):
        self.m = x > 0
        return x * self.m

    def backward(self, g):
        return g * self.m


class MaxPool2:
    def forward(self, x):
        n, c, h, w = x.shape
        xr = x.reshape(n, c, h // 2, 2, w // 2, 2)
        self.xr = xr
        out = xr.max(axis=(3, 5))
        self.mask = xr == out[:, :, :, None, :, None]
        return out

    def backward(self, g):
        return (self.mask * g[:, :, :, None, :, None]).reshape(
            g.shape[0], g.shape[1], g.shape[2] * 2, g.shape[3] * 2
        )


class Flatten:
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, g):
        return g.reshape(self.shape)


class Dense:
    def __init__(self, din, dout, rng):
        self.W = rng.standard_normal((din, dout)) * np.sqrt(2.0 / din)
        self.b = np.zeros(dout)
        self.vW = np.zeros_like(self.W)
        self.vb = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, g):
        self.gW = self.x.T @ g / len(g)
        self.gb = g.mean(axis=0)
        return g @ self.W.T

    def step(self, lr, mom):
        self.vW = mom * self.vW - lr * self.gW
        self.vb = mom * self.vb - lr * self.gb
        self.W += self.vW
        self.b += self.vb


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class SmallCNN:
    """conv8-relu-pool / conv16-relu-pool / fc3."""

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        # Pad-free size arithmetic: 32 -conv3-> 30 -pool-> 15 -conv4-> 12 -pool-> 6
        self.layers = [
            Conv(1, 8, 3, rng), ReLU(), MaxPool2(),
            Conv(8, 16, 4, rng), ReLU(), MaxPool2(),
            Flatten(), Dense(16 * 6 * 6, N_CLASSES, rng),
        ]

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, g):
        for l in reversed(self.layers):
            g = l.backward(g)

    def step(self, lr, mom=0.9):
        for l in self.layers:
            if hasattr(l, "step"):
                l.step(lr, mom)

    def predict_proba(self, x, batch: int = 128):
        out = []
        for i in range(0, len(x), batch):
            out.append(softmax(self.forward(x[i:i + batch])))
        return np.vstack(out)


def train(
    model: SmallCNN,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 6,
    lr: float = 0.02,
    batch: int = 32,
    seed: int = 0,
    verbose: bool = False,
):
    rng = np.random.default_rng(seed)
    history = []
    for ep in range(epochs):
        idx = rng.permutation(len(y))
        losses = []
        for i in range(0, len(y), batch):
            b = idx[i:i + batch]
            logits = model.forward(X[b])
            p = softmax(logits)
            onehot = np.eye(N_CLASSES)[y[b]]
            loss = -np.mean(np.sum(onehot * np.log(p + 1e-12), axis=1))
            model.backward(p - onehot)
            model.step(lr)
            losses.append(loss)
        history.append(float(np.mean(losses)))
        if verbose:
            print(f"epoch {ep + 1}: loss {history[-1]:.4f}")
    return history

"""A small denoising autoencoder written in NumPy, usable on its own (no deep-learning library needed).
encoder: input -> hidden -> latent, decoder: latent -> hidden -> input. Score = log mean squared reconstruction error.
Overfitting controls: narrow latent layer, input noise, weight decay, early stopping on the latest 15% of the TRAINING rows."""
import joblib, numpy as np
from ..data.preprocessor import Preprocessor

NAME = "autoencoder"
DEFAULTS = {"hidden": 24, "latent": 8, "noise": 0.1, "weight_decay": 1e-4, "learning_rate": 3e-3, "epochs": 200, "patience": 15, "batch": 64}


def make_preprocessor(X): return Preprocessor(scale=True, clip=6.0).fit(X)


class Autoencoder:
    def __init__(self, d, p, seed):
        r = np.random.default_rng(seed); s = [d, p["hidden"], p["latent"], p["hidden"], d]
        self.W = [r.normal(0, np.sqrt(2 / (a + b)), (a, b)) for a, b in zip(s, s[1:])]; self.b = [np.zeros(k) for k in s[1:]]

    def forward(self, X):
        A = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)): h = A[-1] @ W + b; A.append(np.tanh(h) if i < 3 else h)
        return A

    def gradients(self, X, target):
        A = self.forward(X); g = 2 * (A[-1] - target) / target.size; G = []
        for i in range(3, -1, -1):
            if i < 3: g = g * (1 - A[i + 1] ** 2)
            G.append((A[i].T @ g, g.sum(0))); g = g @ self.W[i].T
        return G[::-1]

    def error(self, X): return ((self.forward(X)[-1] - X) ** 2).mean(1)


def train(Z, params=None, seed=42):
    p = {**DEFAULTS, **(params or {})}; r = np.random.default_rng(seed); k = int(len(Z) * .85); A, V = Z[:k], Z[k:]
    m = Autoencoder(Z.shape[1], p, seed); P = m.W + m.b; M, S = [np.zeros_like(x) for x in P], [np.zeros_like(x) for x in P]
    best, keep, wait, step, m.history = np.inf, None, 0, 0, []
    for ep in range(p["epochs"]):
        o = r.permutation(len(A))
        for i in range(0, len(A), p["batch"]):
            X = A[o[i:i + p["batch"]]]; G = m.gradients(X + r.normal(0, p["noise"], X.shape), X); g = [x[0] for x in G] + [x[1] for x in G]; step += 1
            for j, x in enumerate(P):                                   # Adam with decoupled weight decay
                M[j] = .9 * M[j] + .1 * g[j]; S[j] = .999 * S[j] + .001 * g[j] ** 2
                x -= p["learning_rate"] * ((M[j] / (1 - .9 ** step)) / (np.sqrt(S[j] / (1 - .999 ** step)) + 1e-8) + (p["weight_decay"] * x if j < 4 else 0))
        v = float(m.error(V).mean()); m.history.append((float(m.error(A).mean()), v))
        if v < best - 1e-5: best, keep, wait = v, [x.copy() for x in P], 0
        else:
            wait += 1
            if wait >= p["patience"]: break
    for x, y in zip(P, keep): x[...] = y
    return m


def score(model, Z): return np.log(np.maximum(model.error(np.asarray(Z)), 1e-9))
def save(model, path): joblib.dump(model, path, compress=3)
def load(path): return joblib.load(path)

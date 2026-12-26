"""NiWo instance weighting (ml-research-pipeline reference implementation)."""
from __future__ import annotations

import math

import numpy as np
from sklearn.neighbors import NearestNeighbors


def skew_jaccard(X, frac=0.1):
    p = max(1, round(frac * X.shape[1]))
    bow, pea = [], []
    for v in X.T:
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        sd = v.std()
        bow.append(0 if q3 == q1 else abs((q3 + q1 - 2 * q2) / (q3 - q1)))
        vals, cnt = np.unique(np.round(v, 6), return_counts=True)
        pea.append(0 if sd == 0 else abs((v.mean() - vals[cnt.argmax()]) / sd))
    a, b = (set(np.argsort(-np.array(s))[:p].tolist()) for s in (bow, pea))
    return len(a & b) / len(a | b)


def niwo_weights(X, y, strategy="ensem", tau=0.5, alpha=(5, 15), beta=(0.1, 0.2), q=5, seed=42):
    """intra: distance to same-class neighbours. inter: distance to the class centre."""
    n, n1 = len(y), int(y.sum())
    n0 = n - n1
    k = int(min(math.sqrt(n), 50))
    f = skew_jaccard(X)
    active = strategy if strategy != "ensem" else ("intra" if f >= tau else "inter")
    s, rng = np.zeros(n), np.random.RandomState(seed)
    for c in (0, 1):
        idx = np.where(y == c)[0]
        nn = NearestNeighbors(n_neighbors=min(k, len(idx) - 1) + 1).fit(X[idx])
        s[idx] = nn.kneighbors(X[idx])[0][:, 1:].mean(1)
    score = s.copy()
    if active == "inter":
        for c in (0, 1):
            idx = np.where(y == c)[0]
            cand = rng.choice(idx, min(q, len(idx)), replace=False)
            score[idx] = np.linalg.norm(X[idx] - X[cand[s[cand].argmin()]], axis=1)
    w = score / (np.where(y == 1, 1.0, max(n0 / n1, 1.0)) * score.sum())
    for c in (0, 1):
        idx = np.where(y == c)[0]
        order = idx[np.argsort(-score[idx])]
        m = int(len(order) * alpha[c] / 100)
        shift = beta[c] * w[idx].mean()
        if m:
            w[order[:m]] += shift
            w[order[-m:]] -= shift
    return np.clip(w, 0, None), {"active": active, "skewness": f, "k": k}


def balance_budget(w, y):
    """Copies per row so that both classes end up equal."""
    n, n1 = len(y), int(y.sum())
    n0 = n - n1
    B = round((n0 - n1) / (1 - 2 * n1 / n))
    B1 = round((1 - n1 / n) * B)
    b = np.zeros(n, int)
    for c, Bc in ((1, B1), (0, B - B1)):
        idx = np.where(y == c)[0]
        exact = w[idx] / w[idx].sum() * Bc
        base = np.floor(exact).astype(int)
        rem = Bc - base.sum()
        base[np.argsort(-(exact - base))[:rem]] += 1
        b[idx] = base
    return b


def generate(X, y, b, kind="ros", k=5, seed=42):
    """ros: exact copies. box: CIFRUS-style sampling inside the neighbourhood range."""
    rng = np.random.RandomState(seed)
    if kind == "ros":
        i = np.repeat(np.arange(len(y)), b)
        return X[i].copy(), y[i].copy()
    Xs, ys = [], []
    for c in (0, 1):
        idx = np.where(y == c)[0]
        need = idx[b[idx] > 0]
        if not len(need):
            continue
        nn = NearestNeighbors(n_neighbors=min(k, len(idx) - 1) + 1).fit(X[idx])
        for i, nb in zip(need, nn.kneighbors(X[need])[1]):
            hood = X[idx[nb]]
            lo, hi = hood.min(0), hood.max(0)
            Xs.append(lo + rng.rand(b[i], X.shape[1]) * (hi - lo))
            ys.append(np.full(b[i], c))
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys)

"""Stage 10: a two-layer graph convolutional network on the payment graph, in NumPy (no PyTorch, CPU).

Run:   python -m fraudshield gnn

Same time split as run.py. Edges never cross time steps, so a test step's graph holds no later information.
Two fixed settings, neither tuned on test:
  early_stopping  inputs standardised and clipped, lr 0.01, weight decay, epoch chosen on validation
  published       the setup of Weber et al. 2019: features as distributed, lr 0.001, 1000 epochs, last epoch
Only training labels enter the loss; the alert threshold is chosen on validation (the *_at_half columns use 0.5).
Results go to outputs/elliptic/research/gnn_seeds.csv and gnn_scores.npz.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from .. import config, data
from ..evaluation import evaluate

OUT = os.path.join(config.OUTPUT_DIR, "elliptic", "research")
SEEDS = config.RESEARCH_SEEDS
HIDDEN, DECAY, DROPOUT = 100, 5e-4, 0.5
SETTINGS = {
    "early_stopping": {"scaled": True, "lr": 0.01, "decay": DECAY, "epochs": 300, "patience": 50},
    "published": {"scaled": False, "lr": 0.001, "decay": 0.0, "epochs": 1000, "patience": None},
}
CLASS_WEIGHT = (0.3, 0.7)  # licit, illicit, as in Weber et al. 2019


def normalised_adjacency(src, dst, n) -> sparse.csr_matrix:
    A = sparse.csr_matrix((np.ones(len(src), np.float32), (src, dst)), shape=(n, n))
    A = ((A + A.T + sparse.identity(n, dtype=np.float32)) > 0).astype(np.float32)
    d = sparse.diags((1.0 / np.sqrt(np.asarray(A.sum(1)).ravel())).astype(np.float32))
    return (d @ A @ d).tocsr()


def loss_and_gradients(A, AX, W, keep, tr, labels, decay=DECAY):
    """Weighted cross-entropy on the labelled rows `tr` of a two-layer GCN, and its gradients for both weight matrices."""
    target = np.eye(2, dtype=AX.dtype)[labels]
    weight = np.asarray(CLASS_WEIGHT, AX.dtype)[labels][:, None]
    H = AX @ W[0]
    R = np.maximum(H, 0) * keep
    AR = A @ R
    logits = AR[tr] @ W[1]
    logits -= logits.max(1, keepdims=True)
    P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    loss = -(weight * target * np.log(P + 1e-12)).sum() / weight.sum() + decay / 2 * sum(float((w * w).sum()) for w in W)
    dZ = np.zeros((len(AX), 2), AX.dtype)
    dZ[tr] = weight * (P - target) / weight.sum()
    g2 = AR.T @ dZ + decay * W[1]
    dR = (A @ dZ) @ W[1].T  # A is symmetric
    g1 = AX.T @ (dR * keep * (H > 0)) + decay * W[0]
    return loss, (g1, g2)


def train(A, AX, y, tr, va, seed, setting):
    """Illicit probability of every node, and the epoch it was taken from."""
    rng = np.random.default_rng(seed)
    n, f = AX.shape
    W = [(rng.uniform(-1, 1, shape) * np.sqrt(6 / sum(shape))).astype(np.float32) for shape in ((f, HIDDEN), (HIDDEN, 2))]
    m, v = [np.zeros_like(w) for w in W], [np.zeros_like(w) for w in W]
    lr, patience = setting["lr"], setting["patience"]

    def predict():  # without dropout
        Z = (A @ np.maximum(AX @ W[0], 0)) @ W[1]
        with np.errstate(over="ignore"):  # a huge licit margin gives exp = inf, hence probability 0
            return 1 / (1 + np.exp(Z[:, 0] - Z[:, 1]))

    best, best_epoch, best_score = -1.0, 0, None
    for epoch in range(1, setting["epochs"] + 1):
        keep = (rng.random((n, HIDDEN), dtype=np.float32) >= DROPOUT).astype(np.float32) / (1 - DROPOUT)
        _, grads = loss_and_gradients(A, AX, W, keep, tr, y[tr], setting["decay"])
        for i, g in enumerate(grads):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            W[i] -= lr * (m[i] / (1 - 0.9 ** epoch)) / (np.sqrt(v[i] / (1 - 0.999 ** epoch)) + 1e-8)
        if patience is None:
            continue
        score = predict()
        ap = average_precision_score(y[va], score[va])
        if ap > best:
            best, best_epoch, best_score = ap, epoch, score
        if epoch - best_epoch >= patience:
            break
    return (predict(), setting["epochs"]) if patience is None else (best_score, best_epoch)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = data.load_elliptic(data.find("elliptic_txs_features.csv")[0])
    y, split = d["y"], d["split"]
    X = d["X"].to_numpy(np.float32)
    A = normalised_adjacency(*d["edges"], len(y))
    del d
    tr, va, te = (np.flatnonzero((split == s) & (y >= 0)) for s in ("train", "val", "test"))
    rows, scores = [], {}
    for name, setting in SETTINGS.items():
        inputs = X
        if setting["scaled"]:
            inputs = np.clip(StandardScaler().fit(X[split == "train"]).transform(X), -5, 5).astype(np.float32)
        AX = np.ascontiguousarray(A @ inputs, dtype=np.float32)
        del inputs
        per_seed = []
        for seed in SEEDS:
            t0 = time.time()
            s, epoch = train(A, AX, y, tr, va, seed, setting)
            r = evaluate(y[va], s[va], y[te], s[te])
            half = s[te] >= 0.5
            per_seed.append(s[te])
            rows.append({"setting": name, "seed": seed, "best_epoch": epoch,
                         "val_pr_auc": average_precision_score(y[va], s[va]), "test_pr_auc": r["pr_auc"],
                         "test_roc_auc": r["roc_auc"], "precision": r["precision"], "recall": r["recall"], "f1": r["f1"],
                         "precision_at_half": precision_score(y[te], half, zero_division=0),
                         "recall_at_half": recall_score(y[te], half), "f1_at_half": f1_score(y[te], half),
                         "minutes": (time.time() - t0) / 60})
            scores[name] = np.mean(per_seed, axis=0)
            pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "gnn_seeds.csv"), index=False)
            np.savez_compressed(os.path.join(OUT, "gnn_scores.npz"), **scores)
            print({k: v if isinstance(v, str) else round(v, 4) for k, v in rows[-1].items()}, flush=True)


if __name__ == "__main__":
    main()

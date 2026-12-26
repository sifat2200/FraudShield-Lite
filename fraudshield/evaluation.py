"""Metrics, validation-only thresholds and time-step bootstrap intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import N_BOOT


def budget_recall(y, s, frac):
    k = max(1, int(round(frac * len(y))))
    top = np.argsort(-s, kind="stable")[:k]
    return float(y[top].sum() / max(1, y.sum())), float(y[top].mean())


def best_threshold(y_val, s_val) -> float:
    """The alert cut: the score with the highest F1 on validation."""
    grid = np.unique(np.quantile(s_val, np.linspace(0.5, 0.9999, 400)))
    f1 = [2 * ((s_val >= t) & (y_val == 1)).sum() / max(1, (s_val >= t).sum() + y_val.sum()) for t in grid]
    return float(grid[int(np.argmax(f1))])


def evaluate(y_val, s_val, y_test, s_test) -> dict:
    """Threshold is chosen on VAL (max F1); TEST is only measured."""
    pred = s_test >= best_threshold(y_val, s_val)
    tp, fp = int((pred & (y_test == 1)).sum()), int((pred & (y_test == 0)).sum())
    fn, tn = int(y_test.sum()) - tp, int((y_test == 0).sum()) - fp
    r1, p1 = budget_recall(y_test, s_test, 0.01)
    return {"pr_auc": average_precision_score(y_test, s_test), "roc_auc": roc_auc_score(y_test, s_test),
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn), "fpr": fp / max(1, fp + tn),
            "recall@1%": r1, "precision@1%": p1}


def bootstrap(y, scores: dict, groups, base: str, seed: int = 0):
    """95% intervals for PR-AUC and for the paired difference against `base`."""
    rng = np.random.default_rng(seed)
    blocks = None if groups is None else [np.flatnonzero(groups == g) for g in np.unique(groups)]
    draws = {k: [] for k in scores}
    for _ in range(N_BOOT):
        if blocks is None:
            i = rng.integers(0, len(y), len(y))
        else:
            i = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        if y[i].min() == y[i].max():
            continue
        for k, s in scores.items():
            draws[k].append(average_precision_score(y[i], s[i]))
    draws = {k: np.array(v) for k, v in draws.items()}
    ci = {k: np.quantile(v, [0.025, 0.975]) for k, v in draws.items()}
    delta = {k: np.quantile(v - draws[base], [0.025, 0.975]) for k, v in draws.items() if k != base}
    return ci, delta

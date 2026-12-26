"""Checks the claims of the study (Elliptic only). Run after `train`:   python -m fraudshield check

Stage 3  signal audit on training steps only (CV AUC against shuffled-label AUCs, Cramér's V per feature)
Stage 5  majority-class baseline, accuracy, balanced accuracy and MCC from outputs/elliptic/results.csv
Stage 9  retraining strategies over 5 seeds, with paired time-step bootstrap and Bonferroni correction

Everything is written to outputs/elliptic/: run_log.txt, metrics_imbalance.csv, signal_audit_v.csv,
continual_seeds.csv and continual_significance.csv.
"""
from __future__ import annotations

import math
import os
import platform
import warnings
from itertools import combinations

import lightgbm
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_score

from .. import config, data, features
from ..models import lgbm

warnings.filterwarnings("ignore")
SEEDS = config.RESEARCH_SEEDS
N_BOOT = 2000
OUT = os.path.join(config.OUTPUT_DIR, "elliptic")
STRATEGIES = ("static", "cumulative", "sliding", "replay")
LOG: list[str] = []


def log(text: str = "") -> None:
    print(text, flush=True)
    LOG.append(text)
    with open(os.path.join(OUT, "run_log.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


def cramers_v(x, y) -> float:
    ct = pd.crosstab(x, y).values.astype(float)
    n = ct.sum()
    exp = ct.sum(1, keepdims=True) @ ct.sum(0, keepdims=True) / n
    chi2 = ((ct - exp) ** 2 / np.where(exp == 0, 1, exp)).sum()
    return math.sqrt(chi2 / n / max(min(ct.shape) - 1, 1))


def signal_audit(X: pd.DataFrame, y: np.ndarray, n=20000, n_perm=20, seed=42):
    """Is there more in the features than chance? Random CV inside the training steps only."""
    rng = np.random.RandomState(seed)
    pick = rng.choice(len(y), min(n, len(y)), replace=False)
    Xs, ys = X.iloc[pick].to_numpy(), y[pick]
    auc = lambda t: cross_val_score(HistGradientBoostingClassifier(max_iter=60, random_state=seed),
                                    Xs, t, cv=3, scoring="roc_auc").mean()
    v = pd.Series({c: cramers_v(pd.qcut(X[c], 5, duplicates="drop"), y) for c in X.columns})
    real = auc(ys)
    null = [auc(rng.permutation(ys)) for _ in range(n_perm)]
    p = (1 + sum(a >= real for a in null)) / (n_perm + 1)
    return real, max(null), p, v.sort_values(ascending=False)


def imbalance_metrics(test_pos: int, test_neg: int) -> pd.DataFrame:
    res = pd.read_csv(os.path.join(OUT, "results.csv"))
    rows = [{"model": "majority_class", "pr_auc": test_pos / (test_pos + test_neg), "recall": 0.0, "fpr": 0.0}]
    rows += res[["model", "pr_auc", "recall", "fpr"]].to_dict("records")
    for r in rows:
        tp, fp = round(r["recall"] * test_pos), round(r["fpr"] * test_neg)
        fn, tn = test_pos - tp, test_neg - fp
        den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        r["accuracy"] = (tp + tn) / (test_pos + test_neg)
        r["balanced_accuracy"] = (tp / test_pos + tn / test_neg) / 2
        r["mcc"] = (tp * tn - fp * fn) / den if den else 0.0
    return pd.DataFrame(rows)[["model", "accuracy", "balanced_accuracy", "mcc", "recall", "pr_auc"]].round(4)


def full_features(d: dict) -> pd.DataFrame:
    """The lgbm_full feature table, built as in run.run()."""
    _, rel, anom = features.build(d)
    return pd.concat([d["X"].reset_index(drop=True), rel, anom], axis=1)


def walk_forward(X: pd.DataFrame, y, step, seed: int) -> dict:
    """run.continual() for one seed; the seed drives both the model and the replay memory."""
    lab = y >= 0
    rng = np.random.default_rng(seed)
    preds = {k: np.full(len(y), np.nan) for k in STRATEGIES}
    static = lgbm(seed, n_estimators=200).fit(X.iloc[(step <= 34) & lab], y[(step <= 34) & lab])
    for t in range(35, int(step.max()) + 1):
        now = np.flatnonzero((step == t) & lab)
        if len(now) == 0:
            continue
        older = np.flatnonzero((step < t - 5) & lab)
        memory = older[(y[older] == 1) | (rng.random(len(older)) < 0.2)]
        sets = {"cumulative": np.flatnonzero((step < t) & lab),
                "sliding": np.flatnonzero((step >= t - 10) & (step < t) & lab),
                "replay": np.concatenate([memory, np.flatnonzero((step >= t - 5) & (step < t) & lab)])}
        preds["static"][now] = static.predict_proba(X.iloc[now])[:, 1]
        for name, tr in sets.items():
            preds[name][now] = lgbm(seed, n_estimators=200).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[now])[:, 1]
    return preds


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(os.path.join(OUT, "results.csv")):
        raise SystemExit("Run `python -m fraudshield train` first.")
    d = data.load_elliptic(data.find("elliptic_txs_features.csv")[0])
    X, y, step = d["X"].reset_index(drop=True), d["y"], d["step"]
    lab = y >= 0
    tr, va, te = (np.flatnonzero((d["split"] == s) & lab) for s in ("train", "val", "test"))

    log("RUN LOG  (produced by python -m fraudshield check)")
    log(f"python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | "
        f"scikit-learn {sklearn.__version__} | lightgbm {lightgbm.__version__}")
    log(f"seeds {SEEDS} | bootstrap draws {N_BOOT}")
    for name, i in (("train", tr), ("validation", va), ("test", te)):
        log(f"{name}: {len(i)} labelled rows, {int(y[i].sum())} illicit ({y[i].mean():.4f})")

    log("\nStage 5: imbalance-aware metrics on test (from results.csv)")
    metrics = imbalance_metrics(int(y[te].sum()), int((y[te] == 0).sum()))
    metrics.to_csv(os.path.join(OUT, "metrics_imbalance.csv"), index=False)
    log(metrics.to_string(index=False))

    log("\nStage 3: signal audit (training steps 1-29 only)")
    real, null_max, p, v = signal_audit(X.iloc[tr], y[tr])
    v.round(4).to_csv(os.path.join(OUT, "signal_audit_v.csv"), header=["cramers_v"])
    log(f"CV AUC {real:.4f} | highest shuffled-label AUC {null_max:.4f} | p = {p:.4f} | "
        f"max Cramér's V {v.iloc[0]:.4f} ({v.index[0]}) | verdict: {'PASSED' if p < 0.05 else 'FAILED'}")

    log("\nStage 9: retraining strategies over test steps 35-49")
    full = full_features(d)
    runs = []
    for seed in SEEDS:
        runs.append(walk_forward(full, y, step, seed))
        log(f"  seed {seed} done")
    per_seed = pd.DataFrame([{"seed": s, "strategy": k, "pooled_pr_auc": average_precision_score(y[te], r[k][te])}
                             for s, r in zip(SEEDS, runs) for k in STRATEGIES])
    per_seed.to_csv(os.path.join(OUT, "continual_seeds.csv"), index=False)
    log(per_seed.groupby("strategy", sort=False).pooled_pr_auc.agg(["mean", "std", "min", "max"]).round(4).to_string())

    # paired bootstrap over whole test time steps, on the seed-averaged scores
    score = {k: np.mean([r[k][te] for r in runs], axis=0) for k in STRATEGIES}
    groups = step[te]
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(0)
    draws = {k: np.empty(N_BOOT) for k in STRATEGIES}
    for b in range(N_BOOT):
        i = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        for k in STRATEGIES:
            draws[k][b] = average_precision_score(y[te][i], score[k][i])
    pairs = list(combinations(STRATEGIES, 2))
    edge = 0.05 / len(pairs) / 2  # Bonferroni: family-wise 95% over all pairs
    rows = []
    for a, b in pairs:
        lo, hi = np.quantile(draws[b] - draws[a], [edge, 1 - edge])
        rows.append({"comparison": f"{b} - {a}",
                     "difference": average_precision_score(y[te], score[b]) - average_precision_score(y[te], score[a]),
                     "lo": lo, "hi": hi, "significant": bool(lo > 0 or hi < 0)})
    sig = pd.DataFrame(rows).round(4)
    sig.to_csv(os.path.join(OUT, "continual_significance.csv"), index=False)
    log(f"\nDifference in pooled PR-AUC, interval corrected for {len(pairs)} comparisons")
    log(sig.to_string(index=False))


if __name__ == "__main__":
    main()

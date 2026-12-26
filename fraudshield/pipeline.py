"""The main study: baselines, ablations, leakage check, unseen-pattern proxy, retraining and SHAP."""
from __future__ import annotations

import os
import time
import warnings

import lightgbm as lgb  # noqa: F401
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from . import config, features
from .config import SEEDS
from .data import find, load_elliptic, load_ulb
from .evaluation import bootstrap, budget_recall, evaluate
from .models import fit_lgbm, lgbm

warnings.filterwarnings("ignore")


def unseen_patterns(d, X, Zbase, iforest, out_dir):
    """Proxy for 'unseen fraud': hide one cluster of frauds from training, then try to catch it at test time."""
    y, split = d["y"], d["split"]
    fraud_tr = np.flatnonzero((split == "train") & (y == 1))
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Zbase[fraud_tr])
    cluster = np.full(len(y), -1)
    fraud = np.flatnonzero(y == 1)
    cluster[fraud] = km.predict(Zbase[fraud])
    rows = []
    for c in range(3):
        keep = cluster != c
        te = np.flatnonzero((split == "test") & (y >= 0) & ((y == 0) | (cluster == c)))
        n_target = int(y[te].sum())
        if n_target < 10:
            continue
        tr = np.flatnonzero((split == "train") & (y >= 0) & keep)
        va = np.flatnonzero((split == "val") & (y >= 0) & keep)
        sup = np.mean([fit_lgbm(X, y, tr, va, s).predict_proba(X.iloc[te])[:, 1] for s in SEEDS], axis=0)
        free = iforest[te]
        fusion = (pd.Series(sup).rank(pct=True) + pd.Series(free).rank(pct=True)).to_numpy() / 2
        for name, s in (("supervised", sup), ("label_free", free), ("fusion", fusion)):
            rows.append({"held_out_cluster": c, "n_unseen_test_fraud": n_target, "score": name,
                         "recall@1%": budget_recall(y[te], s, 0.01)[0],
                         "recall@5%": budget_recall(y[te], s, 0.05)[0]})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "unseen.csv"), index=False)
    return res


def continual(d, X, out_dir):
    """Walk forward over test time steps. Assumes labels of step t-1 are known when step t is scored."""
    y, step = d["y"], d["step"]
    lab = y >= 0
    rng = np.random.default_rng(0)
    preds = {k: np.full(len(y), np.nan) for k in ("static", "cumulative", "sliding", "replay")}
    for t in range(35, int(step.max()) + 1):
        now = np.flatnonzero((step == t) & lab)
        if len(now) == 0:
            continue
        older = np.flatnonzero((step < t - 5) & lab)
        memory = older[(y[older] == 1) | (rng.random(len(older)) < 0.2)]
        train_sets = {
            "static": np.flatnonzero((step <= 34) & lab),
            "cumulative": np.flatnonzero((step < t) & lab),
            "sliding": np.flatnonzero((step >= t - 10) & (step < t) & lab),
            "replay": np.concatenate([memory, np.flatnonzero((step >= t - 5) & (step < t) & lab)]),
        }
        for name, tr in train_sets.items():
            m = lgbm(42, n_estimators=200).fit(X.iloc[tr], y[tr])
            preds[name][now] = m.predict_proba(X.iloc[now])[:, 1]
        print(f"  step {t} done", flush=True)
    te = np.flatnonzero((step >= 35) & lab)
    rows = []
    for name, p in preds.items():
        for t in np.unique(step[te]):
            i = te[step[te] == t]
            if y[i].sum():
                rows.append({"strategy": name, "step": int(t), "pr_auc": average_precision_score(y[i], p[i]),
                             "n_fraud": int(y[i].sum())})
    per_step = pd.DataFrame(rows)
    per_step.to_csv(os.path.join(out_dir, "continual_per_step.csv"), index=False)
    pooled = pd.DataFrame([{"strategy": k, "pooled_pr_auc": average_precision_score(y[te], p[te]),
                            "mean_step_pr_auc": per_step[per_step.strategy == k].pr_auc.mean()}
                           for k, p in preds.items()])
    pooled.to_csv(os.path.join(out_dir, "continual.csv"), index=False)
    plt.figure(figsize=(9, 4))
    for k, g in per_step.groupby("strategy"):
        plt.plot(g.step, g.pr_auc, marker="o", label=k)
    plt.xlabel("time step"); plt.ylabel("PR-AUC"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "continual.png"), dpi=150); plt.close()
    return pooled


def run(d: dict):
    t0 = time.time()
    out_dir = config.output_dir(d["name"])
    X, y, split = d["X"].reset_index(drop=True), d["y"], d["split"]
    lab = y >= 0
    tr, va, te = (np.flatnonzero((split == s) & lab) for s in ("train", "val", "test"))
    for name, i in (("train", tr), ("val", va), ("test", te)):
        print(f"{name:5s}: {len(i):>7,} labelled rows, {int(y[i].sum()):>5,} fraud ({y[i].mean():.3%})")

    local = d["local"] or list(X.columns)
    Zall, rel, anom = features.build(d)

    configs = {"lgbm_base": X, "lgbm_base+relational": pd.concat([X, rel], axis=1),
               "lgbm_base+anomaly": pd.concat([X, anom], axis=1), "lgbm_full": pd.concat([X, rel, anom], axis=1)}
    if d["local"]:
        configs["lgbm_local_only"] = X[local]
        configs["lgbm_local+relational"] = pd.concat([X[local], rel], axis=1)

    val_s, test_s, models, seed_std = {}, {}, {}, {}
    print("training logistic regression and random forest ...", flush=True)
    lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(Zall[tr], y[tr])
    val_s["logreg"], test_s["logreg"] = lr.predict_proba(Zall[va])[:, 1], lr.predict_proba(Zall[te])[:, 1]
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_samples=0.5, n_jobs=-1,
                                class_weight="balanced_subsample", random_state=42).fit(X.iloc[tr], y[tr])
    val_s["random_forest"], test_s["random_forest"] = (rf.predict_proba(X.iloc[i])[:, 1] for i in (va, te))
    for name, Xc in configs.items():
        print(f"training {name} ...", flush=True)
        ms = [fit_lgbm(Xc, y, tr, va, s) for s in SEEDS]
        per_seed = [m.predict_proba(Xc.iloc[te])[:, 1] for m in ms]
        val_s[name] = np.mean([m.predict_proba(Xc.iloc[va])[:, 1] for m in ms], axis=0)
        test_s[name] = np.mean(per_seed, axis=0)
        seed_std[name] = np.std([average_precision_score(y[te], p) for p in per_seed])
        models[name] = ms[0]
    for k, col in (("label_free_iforest", "anom_iforest"), ("label_free_recon", "anom_recon")):
        val_s[k], test_s[k] = anom[col].to_numpy()[va], anom[col].to_numpy()[te]

    groups = None if d["step"] is None else d["step"][te]
    print("bootstrap confidence intervals ...", flush=True)
    ci, delta = bootstrap(y[te], test_s, groups, base="lgbm_base")
    rows = []
    for k in test_s:
        row = {"model": k, **evaluate(y[va], val_s[k], y[te], test_s[k]),
               "pr_auc_lo": ci[k][0], "pr_auc_hi": ci[k][1], "seed_std": seed_std.get(k, np.nan)}
        if k in delta:
            row["delta_vs_base_lo"], row["delta_vs_base_hi"] = delta[k]
        rows.append(row)
    results = pd.DataFrame(rows).round(4)
    results.to_csv(os.path.join(out_dir, "results.csv"), index=False)

    print("leakage check (shuffled training labels) ...", flush=True)
    shuffled = y.copy()
    shuffled[tr] = np.random.default_rng(1).permutation(y[tr])
    leak = average_precision_score(y[te], lgbm(0, 200).fit(X.iloc[tr], shuffled[tr]).predict_proba(X.iloc[te])[:, 1])

    print("unseen-pattern experiment ...", flush=True)
    full = configs["lgbm_full"]
    unseen = unseen_patterns(d, full, Zall, anom["anom_iforest"].to_numpy(), out_dir)

    pooled = None
    if d["step"] is not None:
        print("drift / continual learning ...", flush=True)
        pooled = continual(d, full, out_dir)

    contrib = models["lgbm_full"].booster_.predict(full.iloc[te[:: max(1, len(te) // 5000)]], pred_contrib=True)
    imp = pd.DataFrame({"feature": full.columns, "mean_abs_shap": np.abs(contrib[:, :-1]).mean(0)})
    imp["block"] = np.where(imp.feature.str.startswith("rel_"), "relational",
                            np.where(imp.feature.str.startswith("anom_"), "anomaly", "original"))
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(os.path.join(out_dir, "shap_importance.csv"), index=False)
    top = imp.head(15)[::-1]
    plt.figure(figsize=(7, 5)); plt.barh(top.feature, top.mean_abs_shap); plt.xlabel("mean |SHAP|")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "shap_top15.png"), dpi=150); plt.close()
    share = (imp.groupby("block").mean_abs_shap.sum() / imp.mean_abs_shap.sum()).round(3).to_dict()

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(val_s["lgbm_full"], y[va])
    brier = (brier_score_loss(y[te], test_s["lgbm_full"]), brier_score_loss(y[te], iso.predict(test_s["lgbm_full"])))

    cols = ["model", "pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "f1", "recall@1%",
            "delta_vs_base_lo", "delta_vs_base_hi"]
    lines = [f"DATASET: {d['name']}   test prevalence: {y[te].mean():.4f}   test fraud: {int(y[te].sum())}",
             results[cols].to_string(index=False),
             f"\nLeakage check, shuffled-label PR-AUC: {leak:.4f} (should be near the test prevalence)",
             f"SHAP share by block: {share}",
             f"Brier score raw / calibrated: {brier[0]:.5f} / {brier[1]:.5f}",
             "\nUnseen-pattern proxy (held-out fraud cluster):",
             unseen.round(3).to_string(index=False) if len(unseen) else "not enough test fraud per cluster"]
    if pooled is not None:
        lines += ["\nContinual learning on test steps:", pooled.round(4).to_string(index=False)]
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print("\n" + text)
    print(f"\nFinished {d['name']} in {(time.time() - t0) / 60:.1f} min. Files are in {out_dir}")


def main():
    jobs = []
    ulb = find("creditcard*.csv") + find("creditcard*.zip")
    if ulb:
        jobs.append((load_ulb, ulb[0]))
    ell = find("elliptic_txs_features.csv")
    if ell:
        jobs.append((load_elliptic, ell[0]))
    if not jobs:
        raise SystemExit(f"No dataset found. Put creditcard.csv or the Elliptic files inside {config.DATA_DIR}")
    for loader, path in jobs:
        print(f"\n===== {os.path.basename(path)} =====")
        run(loader(path))

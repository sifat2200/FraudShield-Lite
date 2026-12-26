"""The remaining research stages (Elliptic only). Run after `train`:   python -m fraudshield experiments [stage ...]

Stages (all by default):
  eda      stage 2: plots and outlier / redundancy checks, training steps only (except the per-step counts)
  grid     stages 6-7: imbalance methods (incl. NiWo) x classifiers, resampling the training rows only
  tune     random search with walk-forward cross-validation inside the training steps; train/test gap
  select   stages 8-9: pick on VALIDATION, then 5 seeds and paired time-step bootstrap on test
  ablation stage 9: what a random split, or balancing before the split, would have reported
  delay    stage 9: retraining when labels arrive late

The NiWo code follows the ml-research-pipeline reference implementation.
Results go to outputs/elliptic/research/.
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .. import config, data as dataset
from ..evaluation import best_threshold, evaluate
from ..models import fit_early_stopping, lgbm
from .niwo import balance_budget, generate, niwo_weights

warnings.filterwarnings("ignore")
OUT = os.path.join(config.OUTPUT_DIR, "elliptic", "research")
SEEDS = config.RESEARCH_SEEDS
AUGMENTATIONS = ("none", "class_weight", "ros", "smote", "adasyn", "niwo_ros", "niwo_box")
CLASSIFIERS = ("decision_tree", "random_forest", "logreg", "naive_bayes", "knn", "adaboost", "mlp", "lightgbm")
WEIGHTABLE = {"decision_tree", "random_forest", "logreg", "lightgbm"}
CV_FOLDS = ((18, 21), (22, 25), (26, 29))  # validation steps of each fold; a fold trains only on earlier steps
N_SEARCH = 15
SEARCH_SPACE = {
    "logreg": {"C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0], "class_weight": [None, "balanced"]},
    "random_forest": {"n_estimators": [100, 200, 400], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 2, 5, 10],
                      "max_features": ["sqrt", 0.2, 0.4], "class_weight": [None, "balanced_subsample"]},
    "lightgbm": {"n_estimators": [100, 200, 400, 800], "num_leaves": [15, 31, 63, 127], "learning_rate": [0.01, 0.02, 0.05, 0.1],
                 "min_child_samples": [20, 50, 100, 200], "reg_lambda": [0.0, 1.0, 5.0, 10.0], "colsample_bytree": [0.5, 0.8, 1.0]},
}


_niwo_cache: dict = {}


def augment(kind: str, X, y, seed: int):
    """Returns the training set; only training rows are ever passed in."""
    if kind in ("none", "class_weight"):
        return X, y
    if kind in ("ros", "smote", "adasyn"):
        sampler = {"ros": RandomOverSampler, "smote": SMOTE, "adasyn": ADASYN}[kind]
        return sampler(random_state=seed).fit_resample(X, y)
    key = (seed, len(y))
    if key not in _niwo_cache:
        _niwo_cache[key] = niwo_weights(X, y, seed=seed)
    w, _ = _niwo_cache[key]
    Xn, yn = generate(X, y, balance_budget(w, y), kind=kind.split("_")[1], seed=seed)
    return np.vstack([X, Xn]), np.concatenate([y, yn])


# ------------------------------------------------------------------------------ models
def estimator(family: str, params: dict, seed: int):
    if family == "logreg":
        return LogisticRegression(max_iter=1000, **params)
    if family == "random_forest":
        return RandomForestClassifier(n_jobs=-1, random_state=seed, max_samples=0.5, **params)
    return lgbm(seed, n_estimators=params["n_estimators"]).set_params(**params)


def time_folds(step: np.ndarray, rows: np.ndarray):
    """Walk-forward folds over `rows`: (train rows, later validation rows)."""
    for first, last in CV_FOLDS:
        yield rows[step[rows] < first], rows[(step[rows] >= first) & (step[rows] <= last)]


def choose(trials: list[dict]) -> dict:
    """Among settings within one standard error of the best CV score, take the one that overfits least."""
    best = max(trials, key=lambda r: r["cv_pr_auc"])
    floor = best["cv_pr_auc"] - best["cv_std"] / math.sqrt(len(CV_FOLDS))
    return min((r for r in trials if r["cv_pr_auc"] >= floor), key=lambda r: r["train_pr_auc"] - r["cv_pr_auc"])


def tuned_params() -> dict:
    path = os.path.join(OUT, "tuned_params.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def fit_scores(name: str, weighted: bool, X, y, Xva, yva, Xte, seed: int, original=None):
    """Scores for validation and test, plus the untouched training rows when `original` is given."""
    cw = "balanced" if weighted else None
    if name.endswith("_tuned"):
        family = name[: -len("_tuned")]
        m = estimator(family, tuned_params()[family], seed).fit(X, y)
    elif name == "lightgbm":
        m = lgbm(seed)
        if weighted:
            m.set_params(class_weight="balanced")
        fit_early_stopping(m, X, y, Xva, yva)
    else:
        m = {"decision_tree": lambda: DecisionTreeClassifier(min_samples_leaf=5, class_weight=cw, random_state=seed),
             "random_forest": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_samples=0.5,
                                                             class_weight=cw, n_jobs=-1, random_state=seed),
             "logreg": lambda: LogisticRegression(C=0.1, class_weight=cw, max_iter=1000),
             "naive_bayes": lambda: GaussianNB(),
             "knn": lambda: KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
             "adaboost": lambda: AdaBoostClassifier(n_estimators=100, random_state=seed),
             "mlp": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=100,
                                          batch_size=256, random_state=seed)}[name]()
        m.fit(X, y)
    return tuple(m.predict_proba(part)[:, 1] for part in (Xva, Xte, original) if part is not None)


def metrics(yva, sva, yte, ste) -> dict:
    r = evaluate(yva, sva, yte, ste)  # threshold chosen on validation only
    tp = r["recall"] * yte.sum()
    fp = r["fpr"] * (yte == 0).sum()
    fn, tn = yte.sum() - tp, (yte == 0).sum() - fp
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"val_pr_auc": average_precision_score(yva, sva), "test_pr_auc": r["pr_auc"], "test_roc_auc": r["roc_auc"],
            "precision": r["precision"], "recall": r["recall"], "f1": r["f1"],
            "accuracy": (tp + tn) / len(yte), "balanced_accuracy": (r["recall"] + 1 - r["fpr"]) / 2,
            "mcc": (tp * tn - fp * fn) / den if den else 0.0}


def block_bootstrap(y, a, b, groups, n=2000, alpha=0.05, seed=0):
    """Interval for PR-AUC(b) - PR-AUC(a), resampling whole time steps."""
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    diff = np.empty(n)
    for k in range(n):
        i = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        diff[k] = average_precision_score(y[i], b[i]) - average_precision_score(y[i], a[i])
    return np.quantile(diff, [alpha / 2, 1 - alpha / 2])


def load():
    d = dataset.load_elliptic(dataset.find("elliptic_txs_features.csv")[0])
    X, y, step = d["X"].to_numpy(np.float32), d["y"], d["step"]
    split = d["split"]
    Z = np.clip(StandardScaler().fit(X[split == "train"]).transform(X), -5, 5).astype(np.float32)
    lab = y >= 0
    idx = {s: np.flatnonzero((split == s) & lab) for s in ("train", "val", "test")}
    del d
    gc.collect()
    return X, Z, y, step, idx


def parts(Z, y, idx):
    return Z[idx["train"]], y[idx["train"]], Z[idx["val"]], y[idx["val"]], Z[idx["test"]], y[idx["test"]]


def save(df: pd.DataFrame, name: str):
    df.to_csv(os.path.join(OUT, name), index=False)


# ------------------------------------------------------------------------------ stages
def eda(X, Z, y, step, idx):
    lab = y >= 0
    steps = np.unique(step)
    counts = pd.DataFrame({"step": steps,
                           "licit": [int(((step == t) & (y == 0)).sum()) for t in steps],
                           "illicit": [int(((step == t) & (y == 1)).sum()) for t in steps],
                           "unknown": [int(((step == t) & (y == -1)).sum()) for t in steps]})
    save(counts, "eda_counts_per_step.csv")
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].bar(counts.step, counts.licit, label="licit")
    ax[0].bar(counts.step, counts.illicit, bottom=counts.licit, label="illicit")
    ax[0].set_ylabel("labelled transactions"); ax[0].legend()
    ax[1].plot(counts.step, counts.illicit / (counts.licit + counts.illicit).clip(lower=1), marker="o")
    ax[1].set_ylabel("illicit share"); ax[1].set_xlabel("time step")
    for a in ax:
        a.axvline(34.5, color="grey", ls="--")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "eda_per_step.png"), dpi=150); plt.close()

    tr = idx["train"]
    top = pd.read_csv(os.path.join(OUT, "..", "shap_importance.csv"))
    names = [f for f in top.feature if f.startswith("f")][:6]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, f in zip(axes.ravel(), names):
        col = Z[tr, int(f[1:]) - 1]
        for c, label in ((0, "licit"), (1, "illicit")):
            ax.hist(col[y[tr] == c], bins=40, range=(-3, 5), density=True, alpha=0.6, label=label)
        ax.set_title(f)
    axes[0, 0].legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "eda_top_features.png"), dpi=150); plt.close()

    xy = PCA(n_components=2, random_state=0).fit_transform(Z[tr])
    plt.figure(figsize=(7, 5))
    for c, label in ((0, "licit"), (1, "illicit")):
        plt.scatter(*xy[y[tr] == c].T, s=3, alpha=0.3, label=label)
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "eda_pca.png"), dpi=150); plt.close()

    scaler = StandardScaler().fit(X[tr])
    extreme = np.abs(scaler.transform(X[tr])) > 5
    corr = np.corrcoef(X[tr], rowvar=False)
    high = np.triu(np.abs(np.nan_to_num(corr)) > 0.95, 1)
    summary = pd.DataFrame([
        ("labelled transactions", int(lab.sum())), ("unknown transactions", int((~lab).sum())),
        ("share of training values beyond 5 standard deviations", round(float(extreme.mean()), 5)),
        ("share of training rows with at least one such value", round(float(extreme.any(1).mean()), 4)),
        ("feature pairs with |correlation| > 0.95", int(high.sum())),
        ("features in at least one such pair", int((high.any(0) | high.any(1)).sum()))], columns=["check", "value"])
    save(summary, "eda_summary.csv")
    print(summary.to_string(index=False), flush=True)


def grid(X, Z, y, step, idx):
    Xtr, ytr, Xva, yva, Xte, yte = parts(Z, y, idx)
    _, info = _niwo_cache[(42, len(ytr))] = niwo_weights(Xtr, ytr, seed=42)
    print("NiWo:", info, flush=True)
    rows, scores, counts = [], {}, []
    for aug in AUGMENTATIONS:
        Xa, ya = augment(aug, Xtr, ytr, 42)
        counts.append({"augmentation": aug, "licit": int((ya == 0).sum()), "illicit": int((ya == 1).sum()),
                       "niwo_strategy": info["active"] if aug.startswith("niwo") else "",
                       "skewness_score": round(info["skewness"], 4) if aug.startswith("niwo") else ""})
        save(pd.DataFrame(counts), "class_counts.csv")
        for name in CLASSIFIERS:
            if aug == "class_weight" and name not in WEIGHTABLE:
                continue
            t0 = time.time()
            sva, ste, strain = fit_scores(name, aug == "class_weight", Xa, ya, Xva, yva, Xte, 42, original=Xtr)
            scores[f"{aug}|{name}|val"], scores[f"{aug}|{name}|test"] = sva, ste
            rows.append({"augmentation": aug, "classifier": name, "train_pr_auc": average_precision_score(ytr, strain),
                         **metrics(yva, sva, yte, ste), "seconds": round(time.time() - t0, 1)})
            save(pd.DataFrame(rows).round(4), "grid.csv")
            np.savez_compressed(os.path.join(OUT, "grid_scores.npz"), **scores)
            r = rows[-1]
            print(f"{aug:13s} {name:14s} val {r['val_pr_auc']:.4f}  test {r['test_pr_auc']:.4f}  ({r['seconds']}s)", flush=True)


def tune(X, Z, y, step, idx):
    """Settings are chosen by walk-forward CV on training steps; validation and test are only reported."""
    rng = np.random.default_rng(0)
    clip = FunctionTransformer(np.clip, kw_args={"a_min": -5, "a_max": 5})
    best, trials, gap = {}, [], []
    for family, space in SEARCH_SPACE.items():
        tried = set()
        while len(tried) < min(N_SEARCH, math.prod(len(v) for v in space.values())):
            params = {k: v[rng.integers(len(v))] for k, v in space.items()}
            key = json.dumps(params)
            if key in tried:
                continue
            tried.add(key)
            folds, seen = [], []
            for fit_rows, check_rows in time_folds(step, idx["train"]):
                model = make_pipeline(StandardScaler(), clip, estimator(family, params, 42))  # scaler fitted per fold
                model.fit(X[fit_rows], y[fit_rows])
                folds.append(average_precision_score(y[check_rows], model.predict_proba(X[check_rows])[:, 1]))
                seen.append(average_precision_score(y[fit_rows], model.predict_proba(X[fit_rows])[:, 1]))
            trials.append({"family": family, "params": key, "train_pr_auc": float(np.mean(seen)),
                           "cv_pr_auc": float(np.mean(folds)), "cv_std": float(np.std(folds))})
            save(pd.DataFrame(trials).round(4), "tune_trials.csv")
            print(f"  {family} {len(tried)}: train {trials[-1]['train_pr_auc']:.4f} cv {trials[-1]['cv_pr_auc']:.4f}  {key}", flush=True)
        picked = choose([r for r in trials if r["family"] == family])
        best[family] = (picked["cv_pr_auc"], json.loads(picked["params"]))
    with open(os.path.join(OUT, "tuned_params.json"), "w", encoding="utf-8") as fh:
        json.dump({f: p for f, (_, p) in best.items()}, fh, indent=2)

    tr, va, te = idx["train"], idx["val"], idx["test"]
    for family, (cv, params) in best.items():
        model = estimator(family, params, 42).fit(Z[tr], y[tr])
        strain, sva, ste = (model.predict_proba(Z[i])[:, 1] for i in (tr, va, te))
        gap.append({"classifier": f"{family}_tuned", "cv_pr_auc": cv, "train_pr_auc": average_precision_score(y[tr], strain),
                    **metrics(y[va], sva, y[te], ste)})
    save(pd.DataFrame(gap).round(4), "tune_gap.csv")
    print(pd.DataFrame(gap)[["classifier", "cv_pr_auc", "train_pr_auc", "val_pr_auc", "test_pr_auc"]].round(4).to_string(index=False), flush=True)


def select(X, Z, y, step, idx):
    Xtr, ytr, Xva, yva, Xte, yte = parts(Z, y, idx)
    res = pd.read_csv(os.path.join(OUT, "grid.csv"))
    if os.path.exists(os.path.join(OUT, "tune_gap.csv")):
        res = pd.concat([res, pd.read_csv(os.path.join(OUT, "tune_gap.csv")).assign(augmentation="none")], ignore_index=True)
    res = res.sort_values("val_pr_auc", ascending=False)
    final = (res.iloc[0].augmentation, res.iloc[0].classifier)
    chosen = [final]
    for extra in (("class_weight", "random_forest"), ("none", "lightgbm"), ("none", final[1])):
        if extra not in chosen:
            chosen.append(extra)
    print("chosen on validation:", final, "| rank correlation val vs test over the grid:",
          round(res.val_pr_auc.corr(res.test_pr_auc, method="spearman"), 3), flush=True)
    rows, mean_score, mean_val = [], {}, {}
    for aug, name in chosen:
        per_seed, per_seed_val = [], []
        for seed in SEEDS:
            Xa, ya = augment(aug, Xtr, ytr, seed)
            sva, ste, strain = fit_scores(name, aug == "class_weight", Xa, ya, Xva, yva, Xte, seed, original=Xtr)
            per_seed.append(ste)
            per_seed_val.append(sva)
            rows.append({"augmentation": aug, "classifier": name, "seed": seed,
                         "train_pr_auc": average_precision_score(ytr, strain), **metrics(yva, sva, yte, ste)})
            save(pd.DataFrame(rows).round(4), "final_seeds.csv")
            print(f"  {aug} {name} seed {seed}: test {rows[-1]['test_pr_auc']:.4f}", flush=True)
        mean_score[(aug, name)] = np.mean(per_seed, axis=0)
        mean_val[(aug, name)] = np.mean(per_seed_val, axis=0)
    np.savez_compressed(os.path.join(OUT, "final_scores.npz"), **{f"{a}|{n}": s for (a, n), s in mean_score.items()})
    others = [c for c in chosen if c != final]
    out = []
    for other in others:
        lo, hi = block_bootstrap(yte, mean_score[other], mean_score[final], step[idx["test"]], alpha=0.05 / len(others))
        out.append({"comparison": f"{'+'.join(final)} - {'+'.join(other)}",
                    "difference": average_precision_score(yte, mean_score[final]) - average_precision_score(yte, mean_score[other]),
                    "lo": lo, "hi": hi, "significant": bool(lo > 0 or hi < 0)})
    save(pd.DataFrame(out).round(4), "final_significance.csv")
    print(pd.DataFrame(out).round(4).to_string(index=False), flush=True)

    with open(os.path.join(OUT, "selected.json"), "w", encoding="utf-8") as fh:
        json.dump({"augmentation": final[0], "classifier": final[1]}, fh)
    s = mean_score[final]
    flag = s >= best_threshold(yva, mean_val[final])  # the same averaged score and cut that the app uses
    t_step = step[idx["test"]]
    sub = [{"part": name, "illicit": int((yte[m] == 1).sum()), "caught": int(flag[m & (yte == 1)].sum()),
            "false_alarms": int(flag[m & (yte == 0)].sum()), "pr_auc": average_precision_score(yte[m], s[m])}
           for name, m in (("steps 35-42", t_step < 43), ("steps 43-49", t_step >= 43))]
    save(pd.DataFrame(sub).round(4), "final_subgroups.csv")
    print(pd.DataFrame(sub).round(4).to_string(index=False), flush=True)


def ablation(X, Z, y, step, idx):
    lab = np.flatnonzero(y >= 0)
    Zl, yl = Z[lab], y[lab]
    rf = lambda s: RandomForestClassifier(n_estimators=100, min_samples_leaf=2, max_samples=0.5, n_jobs=-1, random_state=s)
    rows = []
    for seed in SEEDS:
        def add(protocol, Xa, ya, Xt, yt):
            s = rf(seed).fit(Xa, ya).predict_proba(Xt)[:, 1]
            rows.append({"protocol": protocol, "seed": seed, "test_positive_share": yt.mean(),
                         "pr_auc": average_precision_score(yt, s), "roc_auc": roc_auc_score(yt, s),
                         "mcc": matthews_corrcoef(yt, s >= 0.5)})
        Xtr, ytr = Z[idx["train"]], y[idx["train"]]
        add("time split, SMOTE on training only", *SMOTE(random_state=seed).fit_resample(Xtr, ytr), Z[idx["test"]], y[idx["test"]])
        a, b, c, e = train_test_split(Zl, yl, test_size=0.36, stratify=yl, random_state=seed)
        add("random split, SMOTE on training only", *SMOTE(random_state=seed).fit_resample(a, c), b, e)
        Xs, ys = SMOTE(random_state=seed).fit_resample(Zl, yl)
        a, b, c, e = train_test_split(Xs, ys, test_size=0.36, stratify=ys, random_state=seed)
        add("WRONG: SMOTE before a random split", a, c, b, e)
        save(pd.DataFrame(rows).round(4), "ablation_split.csv")
        print(f"  seed {seed} done", flush=True)
    print(pd.DataFrame(rows).groupby("protocol", sort=False)[["test_positive_share", "pr_auc", "roc_auc", "mcc"]]
          .mean().round(4).to_string(), flush=True)


def delay(X, Z, y, step, idx):
    """Cumulative retraining when the labels of a step only arrive `lag` steps later."""
    lab = y >= 0
    te = idx["test"]
    tr, va = idx["train"], idx["val"]
    rows = []
    for seed in SEEDS:
        # one alert threshold per seed, chosen on validation by a model that saw training steps only
        s_val = lgbm(seed, n_estimators=200).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        threshold = best_threshold(y[va], s_val)
        for lag in (0, 1, 3, 5):  # 0 = never retrain
            pred = np.full(len(y), np.nan)
            model = None
            for t in range(35, int(step.max()) + 1):
                now = np.flatnonzero((step == t) & lab)
                if lag or model is None:
                    known = (step <= (t - lag if lag else 34)) & lab
                    model = lgbm(seed, n_estimators=200).fit(X[known], y[known])
                pred[now] = model.predict_proba(X[now])[:, 1]
            rows.append({"seed": seed, "label_delay_steps": "never retrained" if lag == 0 else str(lag),
                         "pooled_pr_auc": average_precision_score(y[te], pred[te]),
                         "accuracy": float(((pred[te] >= threshold) == (y[te] == 1)).mean()),
                         "recall": float((pred[te][y[te] == 1] >= threshold).mean()),
                         "precision": float(y[te][pred[te] >= threshold].mean())})
            save(pd.DataFrame(rows).round(4), "label_delay.csv")
        print(f"  seed {seed} done", flush=True)
    print(pd.DataFrame(rows).groupby("label_delay_steps", sort=False)[["pooled_pr_auc", "accuracy", "recall", "precision"]].mean().round(4), flush=True)


STAGES = {"eda": eda, "grid": grid, "tune": tune, "select": select, "ablation": ablation, "delay": delay}


def main(argv: list[str] | None = None):
    os.makedirs(OUT, exist_ok=True)
    wanted = (sys.argv[1:] if argv is None else argv) or list(STAGES)
    data = load()
    for name in wanted:
        print(f"\n===== {name} =====", flush=True)
        t0 = time.time()
        STAGES[name](*data)
        print(f"{name} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
        gc.collect()


if __name__ == "__main__":
    main()

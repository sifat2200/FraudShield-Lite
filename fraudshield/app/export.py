"""Export the model behind the dashboard (Elliptic only).

Run:   python -m fraudshield export      then   python -m fraudshield dashboard

Trains the model that `experiments select` chose on validation (SMOTE + LightGBM; inputs standardised on the training
steps and clipped to +/-5), one model per research seed with scores averaged, and writes outputs/elliptic/scorer.json:
the scaler, the trees, the cuts chosen on validation and a few real test transactions.
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
from sklearn.metrics import average_precision_score

from sklearn.preprocessing import StandardScaler

from .. import config, data
from ..evaluation import best_threshold
from ..models import fit_early_stopping, lgbm
from ..research.experiments import augment

warnings.filterwarnings("ignore")
N_INPUTS = 12  # features shown as separate boxes in the form


def pack(tree: dict) -> list:
    """LightGBM's nested dump -> [feature, threshold, left, right, leaf_value] arrays; child < 0 means leaf ~child."""
    feature, threshold, left, right, leaf = [], [], [], [], []

    def walk(node: dict) -> int:
        if "split_index" not in node:
            leaf.append(node["leaf_value"])
            return ~(len(leaf) - 1)
        if node["decision_type"] != "<=":
            raise SystemExit("unexpected split type; the page only handles numeric splits")
        i = len(feature)
        feature.append(node["split_feature"])
        threshold.append(node["threshold"])
        left.append(0)
        right.append(0)
        left[i] = walk(node["left_child"])
        right[i] = walk(node["right_child"])
        return i

    walk(tree)
    return [feature, threshold, left, right, leaf]


def selected() -> str:
    """Augmentation of the model chosen on validation; SMOTE if the experiments have not been run here."""
    path = os.path.join(config.OUTPUT_DIR, "elliptic", "research", "selected.json")
    if not os.path.exists(path):
        return "smote"
    with open(path, encoding="utf-8") as fh:
        choice = json.load(fh)
    if choice["classifier"] != "lightgbm" or choice["augmentation"] == "class_weight":
        raise SystemExit(f"The app can only serve an unweighted LightGBM model, but validation chose {choice}.")
    return choice["augmentation"]


def bands(y, flagged, medium) -> dict:
    """[illicit cases, all transactions] that fall in each risk band."""
    groups = {"high": flagged, "medium": medium & ~flagged, "low": ~medium & ~flagged}
    return {name: [int(y[mask].sum()), int(mask.sum())] for name, mask in groups.items()}


def main():
    found = data.find("elliptic_txs_features.csv")
    if not found:
        raise SystemExit(f"No Elliptic data found inside {config.DATA_DIR}")
    d = data.load_elliptic(found[0])
    names, y, step = list(d["X"].columns), d["y"], d["step"]
    X = d["X"].to_numpy(np.float32)
    scaler = StandardScaler().fit(X[d["split"] == "train"])
    Z = np.clip(scaler.transform(X), -5, 5).astype(np.float32)
    tr, va, te = (np.flatnonzero((d["split"] == s) & (y >= 0)) for s in ("train", "val", "test"))

    augmentation, models = selected(), []
    for seed in config.RESEARCH_SEEDS:
        print(f"training {augmentation} + LightGBM, seed {seed} ...", flush=True)
        Xa, ya = augment(augmentation, Z[tr], y[tr], seed)
        models.append(fit_early_stopping(lgbm(seed), Xa, ya, Z[va], y[va]))
    predict = lambda i: np.mean([m.predict_proba(Z[i])[:, 1] for m in models], axis=0)
    s_val, s_test = predict(va), predict(te)
    threshold = best_threshold(y[va], s_val)
    # second cut for "check if time allows": 99% of the illicit cases in validation score above it
    review = min(threshold, float(np.quantile(s_val[y[va] == 1], 0.01)))
    pred = s_test >= threshold
    metrics = {"pr_auc": float(average_precision_score(y[te], s_test)),
               "precision": float(y[te][pred].mean()), "recall": float(pred[y[te] == 1].mean()),
               "accuracy": float((pred == (y[te] == 1)).mean()), "bands": bands(y[te], pred, s_test >= review)}
    # [caught, total] illicit test cases before and from step 43, where performance breaks down
    for key, part in (("early", step[te] < 43), ("late", step[te] >= 43)):
        illicit = (y[te] == 1) & part
        metrics[key] = [int((pred & illicit).sum()), int(illicit.sum())]
    print("test:", metrics)

    # real test rows of each kind, so the form can show both hits and misses
    rng = np.random.default_rng(0)
    truth = y[te]
    kinds = [("Licit, not flagged", (truth == 0) & ~pred), ("Illicit, flagged", (truth == 1) & pred),
             ("Illicit, missed (before step 43)", (truth == 1) & ~pred & (step[te] < 43)),
             ("Illicit, missed (step 43 or later)", (truth == 1) & ~pred & (step[te] >= 43)),
             ("Licit, wrongly flagged", (truth == 0) & pred)]
    samples = []
    for kind, mask in kinds:
        pool = np.flatnonzero(mask)
        for j in rng.choice(pool, size=min(4, len(pool)), replace=False):
            samples.append({"kind": kind, "step": int(step[te[j]]), "label": int(truth[j]),
                            "score": float(s_test[j]), "x": [float(v) for v in X[te[j]]]})

    gain = sum(m.booster_.feature_importance("gain") for m in models)
    top = [int(i) for i in np.argsort(-gain, kind="stable")[:N_INPUTS]]
    scorer = {
        "model": {"smote": "SMOTE + LightGBM", "none": "LightGBM"}.get(augmentation, f"{augmentation} + LightGBM"),
        "features": names, "top": top, "threshold": threshold, "review": review, "metrics": metrics,
        "mean": [float(v) for v in scaler.mean_.astype(np.float32)], "scale": [float(v) for v in scaler.scale_.astype(np.float32)],
        "ranges": {int(i): [float(v) for v in np.quantile(X[tr, i], [0.01, 0.99])] for i in top},
        "models": [[pack(t["tree_structure"]) for t in
                    m.booster_.dump_model(num_iteration=m.best_iteration_)["tree_info"]] for m in models],
        "samples": samples,
    }
    out_dir = config.output_dir("elliptic")
    out = os.path.join(out_dir, "scorer.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(scorer, fh, separators=(",", ":"))
    print(f"Wrote {out}  ({os.path.getsize(out) / 1e6:.1f} MB). Now run: python -m fraudshield dashboard")


if __name__ == "__main__":
    main()

"""Does LightGBM early stopping depend on first_metric_only? (Elliptic only)

Uses train and validation rows only; test rows are never scored. Run:   python -m fraudshield early-stopping

Each LightGBM configuration of run.py is trained with first_metric_only False and True, then scored three ways:
  same_val               : stop on all validation steps (30-34), score on the same rows
  stop30-32_score33-34   : stop on steps 30-32, score on steps 33-34
  stop33-34_score30-32   : stop on steps 33-34, score on steps 30-32
PR-AUC is of the average prediction over config.SEEDS; `trees` lists the best iteration of each seed.
Results are written to ./outputs/elliptic/early_stopping_check.csv.

"""
from __future__ import annotations

import os
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .. import config, data, features
from ..models import lgbm

warnings.filterwarnings("ignore")


def build_configs(d: dict) -> dict:
    X, local = d["X"].reset_index(drop=True), d["local"]
    _, rel, anom = features.build(d)
    return {"lgbm_base": X, "lgbm_base+relational": pd.concat([X, rel], axis=1),
            "lgbm_base+anomaly": pd.concat([X, anom], axis=1), "lgbm_full": pd.concat([X, rel, anom], axis=1),
            "lgbm_local_only": X[local], "lgbm_local+relational": pd.concat([X[local], rel], axis=1)}


def main():
    found = data.find("elliptic_txs_features.csv")
    if not found:
        raise SystemExit(f"No Elliptic data found inside {config.DATA_DIR}")
    d = data.load_elliptic(found[0])
    y, step = d["y"], d["step"]
    tr, va = (np.flatnonzero((d["split"] == s) & (y >= 0)) for s in ("train", "val"))
    early, late = va[step[va] <= 32], va[step[va] >= 33]
    for name, i in (("steps 30-32", early), ("steps 33-34", late)):
        print(f"{name}: {len(i):,} labelled rows, {int(y[i].sum()):,} illicit")
    # name -> (rows used for early stopping, rows used for scoring)
    setups = {"same_val": (va, va), "stop30-32_score33-34": (early, late), "stop33-34_score30-32": (late, early)}

    rows = []
    for name, X in build_configs(d).items():
        for setup, (stop, score) in setups.items():
            for flag in (False, True):
                preds, trees = [], []
                for seed in config.SEEDS:
                    m = lgbm(seed)
                    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[stop], y[stop])], eval_metric="average_precision",
                          callbacks=[lgb.early_stopping(100, first_metric_only=flag, verbose=False)])
                    preds.append(m.predict_proba(X.iloc[score])[:, 1])
                    trees.append(m.best_iteration_)
                rows.append({"model": name, "setup": setup, "first_metric_only": flag,
                             "pr_auc": average_precision_score(y[score], np.mean(preds, axis=0)),
                             "trees": "/".join(map(str, trees))})
            print(f"  {name} / {setup} done", flush=True)

    res = pd.DataFrame(rows)
    out_dir = config.output_dir("elliptic")
    res.to_csv(os.path.join(out_dir, "early_stopping_check.csv"), index=False)
    print(res.pivot(index=["setup", "model"], columns="first_metric_only", values="pr_auc").round(4).to_string())


if __name__ == "__main__":
    main()

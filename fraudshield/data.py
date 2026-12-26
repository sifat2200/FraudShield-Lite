"""Dataset discovery and loading, including the time-ordered split."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from . import config


def find(pattern: str) -> list[str]:
    return sorted(glob.glob(os.path.join(config.DATA_DIR, "**", pattern), recursive=True))


def load_ulb(path: str) -> dict:
    df = pd.read_csv(path)
    n_raw = len(df)
    df = df.drop_duplicates().sort_values("Time", kind="mergesort").reset_index(drop=True)
    print(f"ULB: {n_raw:,} rows, {n_raw - len(df):,} exact duplicates removed")
    X = df[[f"V{i}" for i in range(1, 29)]].astype(np.float32)
    X["amount_log"] = np.log1p(df["Amount"]).astype(np.float32)
    n = len(df)
    split = np.full(n, "test", dtype=object)
    split[: int(0.8 * n)] = "val"
    split[: int(0.6 * n)] = "train"
    return {"name": "ulb", "X": X, "y": df["Class"].astype(int).to_numpy(), "split": split,
            "step": None, "edges": None, "local": None}


def load_elliptic(features_path: str) -> dict:
    folder = os.path.dirname(features_path)
    dtypes = {0: np.int64, 1: np.int16}
    dtypes.update({i: np.float32 for i in range(2, 167)})
    f = pd.read_csv(features_path, header=None, dtype=dtypes)
    cls = pd.read_csv(os.path.join(folder, "elliptic_txs_classes.csv"), dtype={"class": str})
    edges = pd.read_csv(os.path.join(folder, "elliptic_txs_edgelist.csv"))
    ids, step = f[0].to_numpy(), f[1].to_numpy().astype(int)
    lab = cls.set_index("txId").loc[ids, "class"].to_numpy()
    y = np.where(lab == "1", 1, np.where(lab == "2", 0, -1))  # -1 = unknown label
    X = f.iloc[:, 2:].copy()
    X.columns = [f"f{i}" for i in range(1, X.shape[1] + 1)]
    pos = pd.Series(np.arange(len(ids)), index=ids)
    src, dst = pos.loc[edges.iloc[:, 0]].to_numpy(), pos.loc[edges.iloc[:, 1]].to_numpy()
    split = np.where(step <= config.TRAIN_LAST_STEP, "train", np.where(step <= config.VAL_LAST_STEP, "val", "test")).astype(object)
    print(f"Elliptic: {len(ids):,} nodes, {len(src):,} edges, {int((y == 1).sum()):,} illicit, "
          f"{int((y == 0).sum()):,} licit, {int((y == -1).sum()):,} unknown")
    return {"name": "elliptic", "X": X, "y": y, "split": split, "step": step,
            "edges": (src, dst), "local": list(X.columns[:93])}

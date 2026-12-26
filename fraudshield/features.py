"""Label-free features: relational differences and anomaly scores."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def scale(X: pd.DataFrame, split: np.ndarray) -> np.ndarray:
    """Standardise with statistics of the training rows only, clipped to +-5."""
    scaler = StandardScaler().fit(X[split == "train"])
    return np.clip(scaler.transform(X), -5, 5).astype(np.float32)


def build(d: dict) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Returns (scaled features, relational features, anomaly features)."""
    X = d["X"].reset_index(drop=True)
    Zall = scale(X, d["split"])
    local = d["local"] or list(X.columns)
    Z = Zall[:, [X.columns.get_loc(c) for c in local]]
    P = PCA(n_components=min(20, Z.shape[1]), random_state=0).fit(Z[d["split"] == "train"]).transform(Z).astype(np.float32)
    print("building relational features ...", flush=True)
    rel = relational_features(d, Z, P, np.random.default_rng(0))
    print("building label-free anomaly scores ...", flush=True)
    return Zall, rel, anomaly_features(d, Zall)


def relational_features(d: dict, Z: np.ndarray, P: np.ndarray, rng) -> pd.DataFrame:
    """How different is a transaction from its neighbours?

    constructed: k nearest TRAINING rows in feature space (a modelling assumption)
    observed   : real payment-flow edges (Elliptic only). Edges never cross time steps.
    """
    train = np.flatnonzero(d["split"] == "train")
    bank = rng.choice(train, size=min(20000, len(train)), replace=False)
    nn = NearestNeighbors(n_neighbors=11, n_jobs=-1).fit(P[bank])
    dist, idx = nn.kneighbors(P)
    nbr = bank[idx]
    is_self = nbr == np.arange(len(P))[:, None]
    order = np.argsort(is_self, axis=1, kind="stable")[:, :10]  # drop self, keep 10
    dist, nbr = np.take_along_axis(dist, order, 1), np.take_along_axis(nbr, order, 1)
    knn_mean = np.zeros_like(P)
    for j in range(10):
        knn_mean += P[nbr[:, j]]
    knn_mean /= 10
    out = {"rel_knn_dist": dist.mean(1), "rel_knn_maxdist": dist.max(1),
           "rel_knn_discrepancy": np.linalg.norm(P - knn_mean, axis=1)}
    if d["edges"] is not None:
        src, dst = d["edges"]
        n = len(Z)
        A = sparse.csr_matrix((np.ones(len(src), np.float32), (src, dst)), shape=(n, n))
        U = A + A.T
        deg = np.asarray(U.sum(1)).ravel()
        div = np.maximum(deg, 1)[:, None]
        mean = (U @ Z) / div
        var = np.maximum((U @ (Z ** 2)) / div - mean ** 2, 0)
        no_nbr = deg == 0
        for name, value in (("rel_obs_discrepancy", np.abs(Z - mean).mean(1)),
                            ("rel_obs_spread", np.sqrt(var).mean(1)),
                            ("rel_obs_vs_knn", np.linalg.norm((U @ P) / div - knn_mean, axis=1))):
            value = value.astype(np.float32)
            value[no_nbr] = np.nan
            out[name] = value
        out["rel_in_degree"] = np.asarray(A.sum(0)).ravel()
        out["rel_out_degree"] = np.asarray(A.sum(1)).ravel()
    return pd.DataFrame(out).astype(np.float32)


def anomaly_features(d: dict, Z: np.ndarray) -> pd.DataFrame:
    """Isolation forest and PCA reconstruction error, fitted on training rows WITHOUT labels."""
    tr = d["split"] == "train"
    forest = IsolationForest(n_estimators=200, max_samples=min(4096, int(tr.sum())), random_state=0, n_jobs=-1)
    forest.fit(Z[tr])
    pca = PCA(n_components=min(15, Z.shape[1] - 1), random_state=0).fit(Z[tr])
    recon = ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).mean(1)
    return pd.DataFrame({"anom_iforest": -forest.score_samples(Z), "anom_recon": recon}).astype(np.float32)

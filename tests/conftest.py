"""A tiny synthetic dataset in the Elliptic file layout, so tests need no download."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraudshield import data  # noqa: E402

STEPS, PER_STEP = 49, 60


def write_elliptic(folder: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    n = STEPS * PER_STEP
    step = np.repeat(np.arange(1, STEPS + 1), PER_STEP)
    cls = rng.choice(["1", "2", "unknown"], size=n, p=[0.15, 0.65, 0.20])
    X = rng.normal(size=(n, 165)).astype(np.float32)
    X[:, :5] += (cls == "1")[:, None] * 1.5  # some real signal
    ids = np.arange(1000, 1000 + n)
    features = folder / "elliptic_txs_features.csv"
    pd.concat([pd.DataFrame({"id": ids, "step": step}), pd.DataFrame(X)], axis=1).to_csv(features, header=False, index=False)
    pd.DataFrame({"txId": ids, "class": cls}).to_csv(folder / "elliptic_txs_classes.csv", index=False)
    # edges only inside a time step, as in the real data
    src = rng.integers(0, n, 2000)
    dst = (src // PER_STEP) * PER_STEP + rng.integers(0, PER_STEP, 2000)
    pd.DataFrame({"txId1": ids[src], "txId2": ids[dst]}).to_csv(folder / "elliptic_txs_edgelist.csv", index=False)
    return features


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    return data.load_elliptic(str(write_elliptic(tmp_path_factory.mktemp("elliptic"))))

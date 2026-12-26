"""The guarantees the results depend on: time-ordered split, label-free features, validation-only thresholds."""
import numpy as np

from fraudshield import features
from fraudshield.evaluation import budget_recall, evaluate
from fraudshield.research.experiments import time_folds


def test_split_follows_time(dataset):
    step, split = dataset["step"], dataset["split"]
    assert step[split == "train"].max() < step[split == "val"].min()
    assert step[split == "val"].max() < step[split == "test"].min()
    assert set(np.unique(dataset["y"])) == {-1, 0, 1}


def test_edges_stay_inside_a_time_step(dataset):
    src, dst = dataset["edges"]
    assert (dataset["step"][src] == dataset["step"][dst]).all()


def test_features_do_not_use_labels(dataset):
    _, rel, anom = features.build(dataset)
    shuffled = dict(dataset, y=np.random.default_rng(1).permutation(dataset["y"]))
    _, rel2, anom2 = features.build(shuffled)
    np.testing.assert_allclose(rel.to_numpy(), rel2.to_numpy(), equal_nan=True)
    np.testing.assert_allclose(anom.to_numpy(), anom2.to_numpy())


def test_scaling_ignores_validation_and_test_rows(dataset):
    X, split = dataset["X"], dataset["split"]
    changed = X.copy()
    changed.loc[split != "train"] *= 100
    np.testing.assert_allclose(features.scale(X, split)[split == "train"], features.scale(changed, split)[split == "train"])


def test_threshold_comes_from_validation_only():
    """Test labels must not move the threshold: the number of flagged test rows stays the same."""
    rng = np.random.default_rng(0)
    y_val, s_val, s_test = rng.integers(0, 2, 200), rng.random(200), rng.random(200)

    def flagged(y_test):
        r = evaluate(y_val, s_val, y_test, s_test)
        return round(r["recall"] * y_test.sum() + r["fpr"] * (y_test == 0).sum())

    assert flagged(rng.integers(0, 2, 200)) == flagged(rng.integers(0, 2, 200)) == flagged(y_val)


def test_budget_recall():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    s = np.arange(10)[::-1].astype(float)
    assert budget_recall(y, s, 0.1) == (0.5, 1.0)


def test_tuning_folds_never_train_on_the_future(dataset):
    step = dataset["step"]
    rows = np.flatnonzero((dataset["split"] == "train") & (dataset["y"] >= 0))
    folds = list(time_folds(step, rows))
    assert len(folds) == 3
    for fit_rows, check_rows in folds:
        assert step[fit_rows].max() < step[check_rows].min()
        assert step[check_rows].max() < step[dataset["split"] == "val"].min()

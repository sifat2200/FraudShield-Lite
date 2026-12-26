"""NiWo bookkeeping, and the browser's scoring code against LightGBM itself."""
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from fraudshield.app.export import pack
from fraudshield.models import lgbm
from fraudshield.research import gnn
from fraudshield.research.experiments import choose
from fraudshield.research.niwo import balance_budget, generate, niwo_weights

TEMPLATE = Path(__file__).resolve().parents[1] / "fraudshield" / "app" / "template.html"


def imbalanced(seed=0, n=300, share=0.15):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < share).astype(int)
    return rng.normal(size=(n, 8)).astype(np.float32) + y[:, None], y


def browser_scores(tmp_path, scorer, rows):
    """Run the page's own score() function in Node."""
    html = TEMPLATE.read_text(encoding="utf-8")
    score = html[html.index("function score("):html.index("// accepts the feature values")]
    script = tmp_path / "score.js"
    script.write_text(score + "const d=JSON.parse(require('fs').readFileSync(0,'utf8'));"
                      "console.log(JSON.stringify(d.rows.map(r=>score(d.scorer,r))));", encoding="utf-8")
    payload = json.dumps({"scorer": scorer, "rows": rows.astype(float).tolist()})
    out = subprocess.run(["node", str(script)], input=payload, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def test_niwo_balances_the_classes():
    X, y = imbalanced()
    w, info = niwo_weights(X, y)
    assert info["active"] in ("intra", "inter") and (w >= 0).all()
    b = balance_budget(w, y)
    totals = np.bincount(y) + np.array([b[y == 0].sum(), b[y == 1].sum()])
    assert abs(int(totals[0] - totals[1])) <= 1


def test_box_samples_stay_inside_the_class_range():
    X, y = imbalanced()
    b = balance_budget(niwo_weights(X, y)[0], y)
    Xn, yn = generate(X, y, b, kind="box")
    for c in (0, 1):
        assert (Xn[yn == c] >= X[y == c].min(0) - 1e-5).all()
        assert (Xn[yn == c] <= X[y == c].max(0) + 1e-5).all()


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the page's JavaScript")
def test_page_scores_like_lightgbm(tmp_path):
    X, y = imbalanced(n=600)
    model = lgbm(0, n_estimators=40).fit(X, y)
    trees = [pack(t["tree_structure"]) for t in model.booster_.dump_model()["tree_info"]]
    for got, want in zip(browser_scores(tmp_path, {"models": [trees]}, X[:50]), model.predict_proba(X[:50])[:, 1]):
        assert math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-12)


def test_tuning_prefers_the_setting_that_overfits_less():
    trials = [{"cv_pr_auc": 0.90, "cv_std": 0.05, "train_pr_auc": 1.00},
              {"cv_pr_auc": 0.89, "cv_std": 0.05, "train_pr_auc": 0.91},   # within one standard error, small gap
              {"cv_pr_auc": 0.60, "cv_std": 0.05, "train_pr_auc": 0.60}]   # no gap, but clearly worse
    assert choose(trials) is trials[1]


def test_gcn_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    n, f, hidden = 30, 5, 4
    src, dst = rng.integers(0, n, 40), rng.integers(0, n, 40)
    A = gnn.normalised_adjacency(src, dst, n).astype(np.float64)
    assert abs(A - A.T).max() < 1e-6
    AX = A @ rng.normal(size=(n, f))
    W = [rng.normal(size=(f, hidden)), rng.normal(size=(hidden, 2))]
    keep = np.ones((n, hidden))
    tr = np.arange(0, n, 2)
    labels = rng.integers(0, 2, len(tr))
    _, grads = gnn.loss_and_gradients(A, AX, W, keep, tr, labels)
    for w, g in zip(W, grads):
        for index in [(0, 0), (1, 1), (w.shape[0] - 1, w.shape[1] - 1)]:
            old = w[index]
            w[index] = old + 1e-6
            up = gnn.loss_and_gradients(A, AX, W, keep, tr, labels)[0]
            w[index] = old - 1e-6
            down = gnn.loss_and_gradients(A, AX, W, keep, tr, labels)[0]
            w[index] = old
            assert math.isclose((up - down) / 2e-6, g[index], rel_tol=1e-4, abs_tol=1e-7)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the page's JavaScript")
def test_page_standardises_like_the_export(tmp_path):
    X, y = imbalanced(n=600)
    X = X * 3 + 10
    scaler = StandardScaler().fit(X)
    Z = np.clip(scaler.transform(X), -5, 5).astype(np.float32)
    model = lgbm(0, n_estimators=40).fit(Z, y)
    rows = X[:50].copy()
    rows[0] = 1e4  # beyond the clip
    want = model.predict_proba(np.clip(scaler.transform(rows), -5, 5).astype(np.float32))[:, 1]
    scorer = {"models": [[pack(t["tree_structure"]) for t in model.booster_.dump_model()["tree_info"]]],
              "mean": [float(v) for v in scaler.mean_.astype(np.float32)],
              "scale": [float(v) for v in scaler.scale_.astype(np.float32)]}
    for got, expected in zip(browser_scores(tmp_path, scorer, rows), want):
        assert math.isclose(got, expected, rel_tol=1e-9, abs_tol=1e-12)

"""End to end on the synthetic data: the study runs and writes what the dashboard reads."""
import pandas as pd

from fraudshield import config, evaluation, pipeline
from fraudshield.app import dashboard


def test_study_and_dashboard(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(evaluation, "N_BOOT", 20)
    pipeline.run(dict(dataset, name="elliptic"))
    out = tmp_path / "elliptic"
    for name in ("results.csv", "summary.txt", "continual.csv", "shap_importance.csv", "unseen.csv"):
        assert (out / name).exists(), name
    results = pd.read_csv(out / "results.csv")
    assert results.pr_auc.between(0, 1).all()
    loaded = dashboard.load(out)
    assert loaded["results"] and loaded["per_step"] and loaded["scorer"] is None

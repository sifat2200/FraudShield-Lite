"""Build the results dashboard from ./outputs.   Run after `train`:   python -m fraudshield dashboard

Writes outputs/dashboard.html: one self-contained file that opens in any browser (no server, no internet).
The page layout and charts are in template.html next to this file.
"""
from __future__ import annotations

import json
import os
import re
import webbrowser
from pathlib import Path

import pandas as pd

from .. import config

TEMPLATE = Path(__file__).with_name("template.html")
TITLES = {"elliptic": ("Elliptic Bitcoin anti-money-laundering data (not credit card fraud)", "illicit"),
          "ulb": ("ULB credit card fraud data", "fraud")}


def records(path: Path) -> list | None:
    """CSV rows as JSON-safe dicts (empty cells become null); None if the file is absent."""
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:  # the pipeline writes an empty file when no cluster could be tested
        return []
    return json.loads(df.to_json(orient="records"))


def research(folder: Path) -> dict | None:
    """Means over seeds of the research stages; None until `experiments` has been run."""
    def means(file: str, keys: list, columns: list) -> list | None:
        path = folder / "research" / file
        if not path.exists():
            return None
        groups = pd.read_csv(path).groupby(keys, sort=False)[columns]
        table = groups.mean()
        table["pr_auc_std"] = groups.std()[columns[0]]
        return json.loads(table.reset_index().to_json(orient="records"))

    out = {"final": means("final_seeds.csv", ["augmentation", "classifier"],
                          ["test_pr_auc", "val_pr_auc", "train_pr_auc", "recall", "precision", "accuracy"]),
           "ablation": means("ablation_split.csv", ["protocol"], ["pr_auc", "test_positive_share"]),
           "delay": means("label_delay.csv", ["label_delay_steps"], ["pooled_pr_auc", "recall", "precision"])}
    out["gnn"] = means("gnn_seeds.csv", ["setting"], ["test_pr_auc", "val_pr_auc", "f1"])
    return out if any(out.values()) else None


def load(folder: Path) -> dict:
    text = (folder / "summary.txt").read_text(encoding="utf-8")
    head = re.search(r"test prevalence: ([\d.]+)\s+test fraud: (\d+)", text)
    leak = re.search(r"shuffled-label PR-AUC: ([\d.]+)", text)
    title, term = TITLES.get(folder.name, (folder.name, "fraud"))
    return {"title": title, "term": term,
            "prevalence": float(head.group(1)), "n_positive": int(head.group(2)), "leak": float(leak.group(1)),
            "results": records(folder / "results.csv"),
            "shap": records(folder / "shap_importance.csv"),
            "unseen": records(folder / "unseen.csv") or [],
            "continual": records(folder / "continual.csv"),
            "per_step": records(folder / "continual_per_step.csv"),
            "scorer": scorer(folder / "scorer.json"),
            "research": research(folder)}


def scorer(path: Path) -> dict | None:
    """Model for the prediction form, written by `export`; the form is left out if there is none."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    # summary.txt is written last by the pipeline, so a folder that has it holds a finished run
    folders = sorted(p.parent for p in Path(config.OUTPUT_DIR).glob("*/summary.txt"))
    if not folders:
        raise SystemExit("No results found. Run `python -m fraudshield train` first.")
    data = {f.name: load(f) for f in folders}
    payload = json.dumps(data).replace("<", "\\u003c")  # keep data from closing the <script> tag
    template = TEMPLATE.read_text(encoding="utf-8")
    out = Path(config.OUTPUT_DIR) / "dashboard.html"
    out.write_text(template.replace("__DATA__", payload), encoding="utf-8")
    print(f"Wrote {out}  ({', '.join(data)})")
    if not os.environ.get("NO_BROWSER"):
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()

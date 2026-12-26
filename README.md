<div align="center">

# FraudShield-X Lite

**Detecting illicit Bitcoin transactions when behaviour changes over time**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/model-LightGBM-2563d9)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-F7931E?logo=scikitlearn&logoColor=white)
![CPU only](https://img.shields.io/badge/hardware-CPU%20only-0f8a6d)

[![Demo of the FraudShield-X Lite dashboard](docs/images/demo.gif)](docs/images/demo.mp4)

[Watch the demo as video (MP4)](docs/images/demo.mp4)

</div>

## Overview

A complete machine learning project for anti-money-laundering detection on the Elliptic Bitcoin dataset: data
audit, leakage-safe evaluation, model and imbalance comparison, drift analysis, tests, documentation and an
interactive dashboard. It runs on a laptop CPU, with no GPU, PyTorch or notebooks.

**Research question.** Can label-free relational and anomaly features, or regular retraining, keep a detector useful
on transactions from later time steps than it was trained on?

**Answer.** The added features did not help measurably. Retraining did: pooled test PR-AUC rose from 0.783 to 0.891
with cumulative retraining when labels arrive one time step later, and to 0.837 when they arrive five later.

## Main results

Final model on test steps 35-49, chosen on validation:

| Result | Value |
|---|---|
| Model | SMOTE + LightGBM, 5 seeds averaged |
| PR-AUC (random ranking: 0.065) | **0.805** |
| Precision / recall at the validation-chosen threshold | **0.91 / 0.71** |
| Accuracy (always answering "licit": 0.935) | 0.977 |
| Illicit caught, steps 35-42 / 43-49 | 769 of 914 / **5 of 169** |
| Gain over unbalanced LightGBM (PR-AUC, 5-seed means) | +0.024, corrected interval 0.012 to 0.044 |

The illicit-caught row matters most: behaviour changes at time step 43, and a model that is not retrained misses
nearly everything afterwards.

<details>
<summary><b>More findings</b>: imbalance methods, tuning, graph network, evaluation leakage</summary>

<br>

- **Imbalance.** Across the imbalance methods, LightGBM's test PR-AUC only moved between 0.788 and 0.803. NiWo did
  not beat the others.
- **Tuning.** It did not raise test PR-AUC, and LightGBM still fits the training rows perfectly.
- **Graph network.** A two-layer GCN stayed far below LightGBM. Test PR-AUC (means of 5 seeds) was 0.29 with the
  epoch chosen on validation and 0.39 with the setup of Weber et al. (2019). Validation prefers the first setting
  (0.85 against 0.82), so 0.29 is the result under this project's selection rule.
- **Why the split matters.** The same random forest scores PR-AUC 0.788 with a time split, 0.981 with a random split
  and 1.000 when SMOTE is applied before a random split. The last two are leakage, not skill.

</details>

## Screenshots

| Check a transaction | Check a whole CSV file |
|---|---|
| ![A flagged transaction](docs/images/overview.png) | ![Results for an uploaded file](docs/images/upload-results.png) |
| **Model comparison** | **Drift and retraining** |
| ![Model comparison and risk bands](docs/images/model-results.png) | ![PR-AUC per time step, static against retrained](docs/images/drift.png) |

## How it works

```mermaid
flowchart LR
    A["Elliptic data<br>203,769 transactions"] --> B["Time split<br>train 1-29, validation 30-34, test 35-49"]
    B --> C["Features<br>165 original + label-free relational and anomaly"]
    C --> D["Models<br>classifiers x imbalance methods, GCN"]
    D --> E["Selection<br>on validation only"]
    E --> F["Test<br>5 seeds, bootstrap intervals"]
    B --> G["Walk-forward retraining<br>with label delay"]
    F --> H["Dashboard"]
    G --> H
```

## Quick start

```bash
python -m pip install -r requirements.txt     # exact versions: requirements-lock.txt
# put the three Elliptic CSV files in data/   (see data/PUT_DATA_HERE.txt)
python -m fraudshield train                   # main study
python -m fraudshield export                  # model for the dashboard
python -m fraudshield dashboard               # outputs/dashboard.html
```

The data and the generated outputs are not part of this repository. Download the data from
[Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set).

## Commands

| Command | What it does | Writes to `outputs/` |
|---|---|---|
| `train` | baselines, feature ablations, leakage check, unseen-pattern proxy, retraining, SHAP | `<dataset>/` |
| `check` | signal audit, imbalance-aware metrics, retraining over 5 seeds with significance tests | `elliptic/run_log.txt` |
| `experiments [stage ...]` | `eda`, `grid` (imbalance methods incl. NiWo x classifiers), `tune`, `select`, `ablation`, `delay` | `elliptic/research/` |
| `gnn` | two-layer graph convolutional network in NumPy (two fixed settings, 5 seeds) | `elliptic/research/` |
| `early-stopping` | check of one LightGBM setting | `elliptic/` |
| `export`, `dashboard` | scoring model and the static web page | `elliptic/`, `dashboard.html` |
| `all` | everything above except `early-stopping` | |

Each is run as `python -m fraudshield <command>`. `python run.py` is a shortcut for `train`. `check`, `experiments`
and `gnn` take hours in total on a laptop.

## Project structure

```
fraudshield/
  config.py       paths, seeds, split boundaries
  data.py         loading and the time-ordered split
  features.py     scaling, relational and anomaly features (no labels used)
  models.py       LightGBM settings
  evaluation.py   metrics, validation-only thresholds, time-step bootstrap
  pipeline.py     the main study
  research/       audits, model grid, NiWo, ablations, GCN
  app/            model export and the dashboard
tests/            leakage guarantees, NiWo, browser scoring, end-to-end run on synthetic data
docs/             project plan, data card, model card and images
```

## Evaluation rules

- Train on steps 1-29, validate on 30-34, test on 35-49. No random split.
- Scalers and label-free features are fitted on training rows only.
- Thresholds and early stopping use validation only.
- Resampling is applied to training rows only.
- Intervals resample whole time steps; differences are paired.

## Tests

```bash
python -m pip install pytest ruff
python -m pytest
```

The tests use a small synthetic dataset, so they need no download.

## The dashboard

`outputs/dashboard.html` is one self-contained page in Bangla and English: try example transactions, or upload a CSV
and download the scores. No server or internet is needed, and files stay in the browser. Each transaction is marked
*check* (score at or above the alert threshold), *check if time allows* (above the score that 99% of illicit
validation cases exceed) or *nothing found*. On test, the middle band holds 1,166 transactions of which 71 are
illicit, and 238 illicit ones still fall in the lowest band.

<details>
<summary>Accepted file format</summary>

<br>

One line per transaction, comma, semicolon, tab or space separated:

| Columns | Meaning |
|---|---|
| 165 | `f1` to `f165`, the Elliptic features in their original order |
| 166 | ID, then the 165 features |
| 167 | ID, time step, then the 165 features |

At most 5,000 transactions (or the first 30 MB) are scored per file.

</details>

## Limitations

- Elliptic is anti-money-laundering data, not credit card fraud.
- The test period was inspected many times while the project was built, so treat test figures as optimistic.
- The dashboard model is never retrained and catches almost nothing after time step 43. A low score does not mean
  safe. See the [model card](docs/model_card.md).
- The held-out cluster test is a proxy. It does not show detection of new laundering methods.
- A 2026 paper reportedly describes train/test leakage in this dataset. It has not been checked here.

## Documentation and reference

- [Project plan](docs/project_plan.md), [data card](docs/data_card.md), [model card](docs/model_card.md)
- M. Weber et al., *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial
  Forensics*, 2019. [arXiv:1908.02591](https://arxiv.org/abs/1908.02591)

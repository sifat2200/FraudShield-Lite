# FraudShield-X Lite

Detecting illicit Bitcoin transactions when behaviour changes over time. A complete machine learning project that
runs on a laptop CPU: no GPU, no PyTorch, no notebooks.

**Question:** can label-free relational and anomaly features, or regular retraining, keep a detector useful on
transactions from later time steps than it was trained on?

**Short answer:** the added features did not help measurably. Retraining did: pooled test PR-AUC rose from 0.783
to 0.891 with cumulative retraining when labels arrive one time step later, and to 0.837 when they arrive five later.

## Main results (test steps 35-49)

| Result | Value |
|---|---|
| Final model, chosen on validation | SMOTE + LightGBM |
| PR-AUC, 5 seeds averaged (random ranking: 0.065) | 0.805 |
| Precision / recall at the validation-chosen threshold | 0.91 / 0.71 |
| Accuracy (always answering "licit": 0.935) | 0.977 |
| Illicit caught, steps 35-42 / 43-49 | 769 of 914 / **5 of 169** |
| Gain over unbalanced LightGBM (PR-AUC, 5-seed means) | +0.024, corrected interval 0.012 to 0.044 |

Across the imbalance methods, LightGBM's test PR-AUC only moved between 0.788 and 0.803; NiWo did not beat the
others. Tuning did not raise test PR-AUC, and LightGBM still fits the training rows perfectly.

**Graph network.** A two-layer GCN stayed far below LightGBM. Test PR-AUC (means of 5 seeds) was 0.29 with the
epoch chosen on validation and 0.39 with the setup of Weber et al. 2019. Validation prefers the first setting
(0.85 against 0.82), so 0.29 is the result under this project's selection rule.

**Why the split matters.** The same random forest scores PR-AUC 0.788 with a time split, 0.981 with a random split
and 1.000 when SMOTE is applied before a random split. The last two are leakage, not skill.

## Quick start

```bash
python -m pip install -r requirements.txt     # exact versions: requirements-lock.txt
# put the three Elliptic CSV files in data/   (see data/PUT_DATA_HERE.txt)
python -m fraudshield train                   # main study
python -m fraudshield export                  # model for the dashboard
python -m fraudshield dashboard               # outputs/dashboard.html
```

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

`python run.py` is a shortcut for `train`. `check`, `experiments` and `gnn` take hours in total on a laptop.

## Layout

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
docs/             project plan, data card and model card
```

## Tests

```bash
python -m pip install pytest ruff
python -m pytest
```

The tests use a small synthetic dataset, so they need no download.

## Evaluation rules

- Train on steps 1-29, validate on 30-34, test on 35-49. No random split.
- Scalers and label-free features are fitted on training rows only.
- Thresholds and early stopping use validation only.
- Resampling is applied to training rows only.
- Intervals resample whole time steps; differences are paired.

## The dashboard

`outputs/dashboard.html` is one self-contained page (Bangla and English): try example transactions, or upload a CSV
and download the scores. No server or internet is needed and files stay in the browser. Each transaction is marked
*check* (score at or above the alert threshold), *check if time allows* (above the score that 99% of illicit
validation cases exceed) or *nothing found*. On test, the middle band holds 1,166 transactions of which 71 are
illicit, and 238 illicit ones still fall in the lowest band.

One line per transaction, comma, semicolon, tab or space separated:

| Columns | Meaning |
|---|---|
| 165 | `f1` to `f165`, the Elliptic features in their original order |
| 166 | ID, then the 165 features |
| 167 | ID, time step, then the 165 features |

At most 5,000 transactions (or the first 30 MB) are scored per file.

## Limits

- Elliptic is anti-money-laundering data, not credit card fraud.
- The test period was inspected many times while the project was built, so treat test figures as optimistic.
- The dashboard model is never retrained and catches almost nothing after time step 43. See the
  [model card](docs/model_card.md).
- The held-out cluster test is a proxy. It does not show detection of new laundering methods.
- A 2026 paper reportedly describes train/test leakage in this dataset. It has not been checked here.

See also the [project plan](docs/project_plan.md) and the [data card](docs/data_card.md).

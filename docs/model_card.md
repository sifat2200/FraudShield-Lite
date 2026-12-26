# Model card: the dashboard's scoring model

**Model:** LightGBM trained with SMOTE on the 165 original features (standardised on the training steps, clipped
to +-5); five seeds, scores averaged. Built by `python -m fraudshield export`.

**Why this model:** it had the highest validation PR-AUC of all imbalance-method and classifier combinations
(`python -m fraudshield experiments`). The margin on validation was very small. On test it is 0.024 PR-AUC above
the same LightGBM without SMOTE (corrected interval 0.012 to 0.044). It needs no other transactions to score a row.

**Intended use:** demonstration and teaching. **Not** for screening real transactions or deciding about people.

**Training data:** Elliptic time steps 1-29. Epochs (trees) and the alert threshold were chosen on steps 30-34.
See [data_card.md](data_card.md).

## Performance on test steps 35-49

| Measure | Value |
|---|---|
| PR-AUC (random ranking: 0.065) | 0.805 |
| Precision at the alert threshold | 0.91 |
| Recall at the alert threshold | 0.71 |
| Accuracy (always answering "licit": 0.935) | 0.977 |
| Illicit caught, steps 35-42 | 769 of 914 |
| Illicit caught, steps 43-49 | **5 of 169** |

## Risk bands

Both cuts were chosen on validation: the alert threshold has the highest F1, and the lower cut is the score that
99% of illicit validation cases exceed.

| Band | Test transactions | Illicit among them |
|---|---|---|
| Check | 854 | 774 |
| Check if time allows | 1,166 | 71 |
| Nothing found | 14,650 | 238 |

The lower cut did much worse on test than on validation: far more than 1% of illicit cases fall below it.

## Limits and risks

- The model is never retrained. After a change in behaviour it misses nearly everything, while still looking confident.
  "Not flagged" does not mean safe.
- A score is not proof of wrongdoing. A person has to check every alert.
- Features are anonymous, so a single decision cannot be explained in plain terms.
- Validation PR-AUC (about 0.99) is far above test PR-AUC (about 0.80). Do not quote validation results as expected performance.

# Project plan

## 1. Problem statement

- **Task (T):** classify a Bitcoin transaction as illicit or licit, for time steps later than the training data.
- **Experience (E):** labelled transactions from time steps 1-29.
- **Performance (P):** area under the precision-recall curve (PR-AUC), because only 6.5% of test transactions are illicit.
  Precision, recall, F1, balanced accuracy and MCC are reported beside it. Raw accuracy is never reported without
  the majority-class rate (93.5% on test).
- **Type:** supervised binary classification under temporal drift.
- **Questions:** (a) do label-free relational and anomaly features help? (b) how much does retraining help?
- **Success criterion:** a difference counts only if its interval, resampling whole time steps, excludes zero.

## 2. Data and EDA

Source and facts are in the [data card](data_card.md). EDA covers class balance per time step, feature distributions
by class, a two-component projection, extreme values and correlated feature pairs
(`python -m fraudshield experiments eda`).

## 3. Preprocessing

| Item | Decision | Reason |
|---|---|---|
| Missing values | nothing to do | none found |
| Duplicates | 34 rows identical apart from the ID are kept | too few to matter; they are distinct transactions |
| Categorical columns | none | all 165 features are numeric |
| Scaling | standardise on training rows, clip to +-5, for linear, distance and neural models | trees receive raw values |
| Outliers | handled by the clipping above | rows are not removed; unusual rows may be the illicit ones |
| Feature engineering | 8 relational and 2 anomaly features, no labels used | the question under study |
| Imbalance | class weights, ROS, SMOTE, ADASYN, NiWo; training rows only | compared, not assumed |

## 4. Split and validation

Time ordered: train 1-29, validation 30-34, test 35-49. Hyperparameters use walk-forward cross-validation inside
the training steps (validation folds 18-21, 22-25, 26-29). Validation chooses thresholds, early stopping and the
final model. Random splits appear only in the ablation that shows what they would have reported.

## 5. Models

- **Baselines:** majority class, logistic regression, random forest.
- **Candidates:** decision tree, naive Bayes, kNN, AdaBoost, MLP, LightGBM, graph convolutional network.
- **Tuned (random search):** logistic regression, random forest, LightGBM.

## 6. Evaluation

Test metrics with 95% intervals, paired differences with Bonferroni correction, five seeds, results before and
after time step 43, train / validation / test gap, shuffled-label leakage check and SHAP importance.

## 7. Risks

| Risk | Mitigation |
|---|---|
| Leakage from the split, scaler or resampling | time split, fit on training rows, tests in `tests/` |
| Drift at time step 43 | reported separately; retraining study |
| Test set reused while building the project | stated as a limitation; test figures are likely optimistic |
| Validation far easier than test (0.99 vs 0.80) | do not quote validation as expected performance |
| Possible leakage inside the publisher's features | not checked; open |

## Outcome

| Question | Result |
|---|---|
| Do relational and anomaly features help? | No measurable gain |
| How much does retraining help? | PR-AUC 0.786 never retrained; 0.892 / 0.844 / 0.837 with labels 1 / 3 / 5 steps late |
| Which model was selected? | SMOTE + LightGBM: test PR-AUC 0.805, 5 of 169 caught from step 43 |
| Does the imbalance method matter? | Little for LightGBM; NiWo did not beat the others |
| Did tuning help? | No gain on test |
| Did a graph network help? | No: GCN test PR-AUC 0.29 (validation's choice) or 0.39 (published setup), against about 0.80 for LightGBM |

## 8. Deployment and monitoring

The dashboard is a demonstration with a frozen model ([model card](model_card.md)). A real deployment would need
labels arriving quickly, scheduled retraining, and an alert when the share of flagged transactions or the feature
distributions shift. None of this is built.

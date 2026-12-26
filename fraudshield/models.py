"""LightGBM settings used everywhere."""
from __future__ import annotations

import lightgbm as lgb


def lgbm(seed: int, n_estimators: int = 1500):
    return lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=0.02, num_leaves=31, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                              random_state=seed, n_jobs=-1, verbose=-1)


def fit_early_stopping(model, X, y, X_val, y_val):
    model.fit(X, y, eval_set=[(X_val, y_val)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, first_metric_only=False, verbose=False)])
    return model


def fit_lgbm(X, y, tr, va, seed):
    return fit_early_stopping(lgbm(seed), X.iloc[tr], y[tr], X.iloc[va], y[va])

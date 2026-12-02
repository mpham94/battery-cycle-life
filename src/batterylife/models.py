"""Models and metrics.

All models predict log10(cycle life), as in Severson et al. (2019); predictions
are converted back to cycles before computing errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_SETS


def make_model(name: str, seed: int = 0):
    if name == "elastic_net":
        cv = KFold(n_splits=4, shuffle=True, random_state=seed)
        return make_pipeline(
            StandardScaler(),
            ElasticNetCV(l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0], cv=cv,
                         max_iter=50_000, random_state=seed),
        )
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=seed)
    if name == "gradient_boosting":
        return GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05,
                                         subsample=0.8, random_state=seed)
    raise ValueError(f"unknown model {name}")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    return {
        "RMSE_cycles": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_pct": float(np.mean(np.abs(err) / y_true) * 100),
        "n_cells": int(len(y_true)),
    }


def run_experiments(df: pd.DataFrame, models=("elastic_net", "random_forest", "gradient_boosting"),
                    feature_sets=("variance", "discharge", "full"), seed: int = 0):
    """Fit every (feature set, model) on the train split and score every split.

    Returns (results table, predictions table).
    """
    train = df[df["split"] == "train"]
    y_train = np.log10(train["cycle_life"].values)
    rows, preds = [], []
    for fs in feature_sets:
        cols = FEATURE_SETS[fs]
        for m in models:
            if fs == "variance" and m != "elastic_net":
                continue  # one feature: tree models add nothing here
            model = make_model(m, seed)
            model.fit(train[cols].values, y_train)
            for split in ("train", "primary_test", "secondary_test"):
                part = df[df["split"] == split]
                if part.empty:
                    continue
                y_hat = 10 ** model.predict(part[cols].values)
                row = {"feature_set": fs, "model": m, "split": split}
                row.update(metrics(part["cycle_life"].values, y_hat))
                rows.append(row)
                preds.append(pd.DataFrame({
                    "cell": part.index, "feature_set": fs, "model": m, "split": split,
                    "observed": part["cycle_life"].values, "predicted": y_hat,
                }))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)

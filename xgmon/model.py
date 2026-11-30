"""xG model: logistic regression with class weights, then probability
calibration (Lab 2 grader ask). The calibration method is picked by Brier
score on held-out matches."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, TARGET


def base_model() -> object:
    return make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=1000))


def fit_candidates(train: pd.DataFrame, seed: int = 42) -> dict[str, object]:
    X, y = train[FEATURES].values, train[TARGET].values
    out = {"uncalibrated": base_model().fit(X, y)}
    for method in ("sigmoid", "isotonic"):
        out[method] = CalibratedClassifierCV(base_model(), method=method, cv=5).fit(X, y)
    return out


def score(model, df: pd.DataFrame) -> dict[str, float]:
    p = model.predict_proba(df[FEATURES].values)[:, 1]
    return metrics_for(df[TARGET].values, p)


def metrics_for(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    m = {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_pred": float(p.mean()),
        "goal_rate": float(y.mean()),
    }
    m["calibration_gap"] = m["mean_pred"] - m["goal_rate"]
    m["roc_auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    return m


def pick_best(candidates: dict[str, object], holdout: pd.DataFrame):
    scored = {name: score(m, holdout) for name, m in candidates.items()}
    best = min(scored, key=lambda n: scored[n]["brier"])
    return best, candidates[best], scored

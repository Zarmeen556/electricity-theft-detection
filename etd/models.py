"""Model definitions, thresholds, evaluation metrics and consumer groups."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

SEED = 42
SUPERVISED = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM", "XGBoost"]
ANOMALY = "Isolation Forest"
MODEL_NAMES = SUPERVISED + [ANOMALY]
USE_GROUPS = ["Low use", "Medium use", "High use"]
BANDS = ["Low", "Medium", "High"]

# Fallback settings. `python train.py --tune` saves better ones to results/best_params.json.
DEFAULT_PARAMS = {
    "Logistic Regression": {"C": 1.0},
    "Decision Tree": {"max_depth": 7, "min_samples_leaf": 100},
    "Random Forest": {"max_features": 0.3, "min_samples_leaf": 5},
    "SVM": {"C": 1.0, "gamma": 0.03},
    "XGBoost": {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 5},
    "Isolation Forest": {"max_samples": 512},
}
SEARCH = {
    "Logistic Regression": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "Decision Tree": [{"max_depth": d, "min_samples_leaf": m} for d in (5, 7, 10) for m in (30, 100)],
    "Random Forest": [{"max_features": f, "min_samples_leaf": m} for f in (0.2, 0.4) for m in (3, 8, 15)],
    "SVM": [{"C": c, "gamma": g} for c in (0.3, 2.0) for g in (0.03, 0.1)],
    "XGBoost": [{"max_depth": d, "learning_rate": 0.04, "n_estimators": n, "min_child_weight": 5}
                for d in (4, 6, 8) for n in (300, 600)],
}


def make_model(name: str, params: dict | None = None, jobs: int = 1):
    """A full pipeline: fill gaps -> normalise (only where the algorithm needs it) -> model."""
    p = {**DEFAULT_PARAMS[name], **(params or {})}
    fill = SimpleImputer(strategy="median")
    # Consumption is extremely skewed; rank-based normalisation keeps giant users from dominating.
    norm = QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=SEED)
    if name == "Logistic Regression":
        return make_pipeline(fill, norm, LogisticRegression(class_weight="balanced", max_iter=2000, **p))
    if name == "Decision Tree":
        return make_pipeline(fill, DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **p))
    if name == "Random Forest":
        return make_pipeline(fill, RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                          random_state=SEED, n_jobs=jobs, **p))
    if name == "SVM":
        return make_pipeline(fill, norm, SVC(class_weight="balanced", cache_size=600, **p))
    if name == "XGBoost":
        return make_pipeline(fill, XGBClassifier(subsample=0.8, colsample_bytree=0.6, eval_metric="aucpr",
                                                 random_state=SEED, n_jobs=jobs, **p))
    if name == ANOMALY:
        return make_pipeline(fill, norm, IsolationForest(n_estimators=300, random_state=SEED, n_jobs=jobs, **p))
    raise KeyError(name)


def fit_model(name: str, params: dict | None, X, y):
    """Fit on one thread. Parallel threads add numbers in a varying order, which changes results slightly."""
    with threadpool_limits(1):
        return make_model(name, params).fit(X, y)


def raw_score(model, X: pd.DataFrame) -> np.ndarray:
    """Higher = more suspicious, for every model type."""
    last = model[-1]
    if isinstance(last, IsolationForest):
        return -model.score_samples(X)
    if hasattr(last, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def best_f1_threshold(y, s) -> float:
    prec, rec, thr = precision_recall_curve(y, s)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(thr[np.argmax(f1[:-1])])


def recall_threshold(y, s, target: float) -> float:
    """Highest threshold that still catches `target` of the labelled theft cases."""
    prec, rec, thr = precision_recall_curve(y, s)
    return float(thr[np.where(rec[:-1] >= target)[0].max()])


def metrics(y, s, threshold: float) -> dict:
    y, s = np.asarray(y), np.asarray(s)
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    top = np.argsort(-s, kind="stable")[:max(1, int(round(0.05 * len(s))))]
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, s),
            "pr_auc": average_precision_score(y, s), "precision_top5pct": float(y[top].mean()),
            "false_alarm_rate": fp / max(fp + tn, 1), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def use_group(avg_kwh, cuts) -> pd.Categorical:
    """Low / medium / high-use consumers; cuts are the training-set terciles of average monthly kWh."""
    return pd.Categorical.from_codes(np.digitize(np.asarray(avg_kwh, float), cuts), USE_GROUPS, ordered=True)

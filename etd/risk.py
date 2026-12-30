"""Risk scoring: model output -> 0-100 score, Low/Medium/High band, and plain-language reasons."""
from __future__ import annotations

import numpy as np
import pandas as pd

from xgboost import DMatrix, XGBClassifier

from .data import MIN_MONTHS
from .features import FEATURE_NAMES, FEATURES, build_features
from .models import BANDS, raw_score, use_group

MEDIUM_FROM, HIGH_FROM = 40, 70
NO_USE, TOO_SHORT = "No recorded use", "Not enough data"


def risk_score(raw, t_medium: float, t_high: float, top: float) -> np.ndarray:
    """Stretch the model output so 40 and 70 always sit on the two validated cut-offs."""
    score = np.interp(raw, [0, t_medium, t_high, top], [0, MEDIUM_FROM, HIGH_FROM, 100])
    return np.floor(score * 10 + 1e-6) / 10          # round down so a Medium score never displays as 70


def risk_band(raw, t_medium: float, t_high: float) -> np.ndarray:
    return np.asarray(BANDS)[np.digitize(raw, [t_medium, t_high])]


def reasons(row: pd.Series) -> str:
    """Observed facts worth an inspector's attention. Facts about the data, not proof of theft."""
    out = []
    if row.zero_months >= 1:
        out.append(f"{int(row.zero_months)} month(s) with zero use")
    if row.biggest_drop_pct >= 0.5 and row.biggest_drop_month:
        out.append(f"use fell {row.biggest_drop_pct:.0%} in {row.biggest_drop_month}")
    if row.lasting_drop >= 0.5:
        out.append(f"a 3-month period {row.lasting_drop:.0%} below the one before")
    if row.recent_change <= -0.3:
        out.append("last 6 months well below earlier use")
    if row.recent_change >= 0.5:
        out.append("last 6 months well above earlier use")
    if row.highest_to_avg >= 4:
        out.append(f"highest month is {row.highest_to_avg:.1f}x the average")
    if abs(row.season_swing) >= 1:
        out.append(f"{'summer' if row.season_swing > 0 else 'winter'} use far above the other season")
    return "; ".join(out) if out else "No single pattern stands out; the combination of features drives the score"


def score_drivers(features: pd.Series, bundle: dict) -> pd.Series | None:
    """How much each feature group pushed one consumer's score up (+) or down (-). XGBoost models only."""
    model = bundle["model"]
    if not isinstance(model[-1], XGBClassifier):
        return None
    X = model[:-1].transform(features[FEATURE_NAMES].to_frame().T.astype(float))
    contrib = model[-1].get_booster().predict(DMatrix(X), pred_contribs=True)[0, :-1]
    return pd.Series(contrib, index=[FEATURES[f][0] for f in FEATURE_NAMES]).groupby(level=0).sum().sort_values()


def score_consumers(monthly: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Score every consumer in a monthly table. Consumers the model cannot judge are reported, not guessed."""
    feats = build_features(monthly)
    idle = (monthly.max(axis=1) <= 0) & (feats.months_seen > 0)
    short = feats.months_seen < MIN_MONTHS
    ok = ~(idle | short)
    out = feats.copy()
    out["use_group"] = pd.Categorical([None] * len(out), categories=["Low use", "Medium use", "High use"], ordered=True)
    out["risk_score"], out["risk_band"] = np.nan, np.where(idle, NO_USE, TOO_SHORT)
    out["reasons"] = np.where(idle, "Meter shows zero in every month; check whether the connection is active",
                              f"Fewer than {MIN_MONTHS} usable months")
    if ok.any():
        raw = raw_score(bundle["model"], feats.loc[ok, FEATURE_NAMES])
        out.loc[ok, "risk_score"] = risk_score(raw, bundle["t_medium"], bundle["t_high"], bundle["top"])
        out.loc[ok, "risk_band"] = risk_band(raw, bundle["t_medium"], bundle["t_high"])
        out["use_group"] = pd.Categorical(np.where(ok, np.asarray(use_group(feats.avg_kwh, bundle["use_cuts"])), None),
                                          categories=["Low use", "Medium use", "High use"], ordered=True)
        out.loc[ok, "reasons"] = feats[ok].apply(reasons, axis=1)
    return out.sort_values("risk_score", ascending=False, na_position="last")

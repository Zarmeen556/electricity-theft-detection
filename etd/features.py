"""Feature extraction from a consumer x month table (kWh, NaN = missing month)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

SUMMER = (6, 7, 8)        # Northern Hemisphere, as in the SGCC data
WINTER = (12, 1, 2)
SUDDEN_DROP = 0.5         # a month at least 50% below the month before counts as a sudden drop

# name -> (group, description). This is the single list the models, app and report all use.
FEATURES = {
    "avg_kwh": ("Level", "Average monthly use"),
    "median_kwh": ("Level", "Median monthly use"),
    "highest_kwh": ("Highest / lowest", "Highest monthly use"),
    "lowest_kwh": ("Highest / lowest", "Lowest monthly use"),
    "highest_to_avg": ("Highest / lowest", "Highest month divided by the average"),
    "lowest_to_avg": ("Highest / lowest", "Lowest month divided by the average"),
    "highest_3m_to_avg": ("Highest / lowest", "Highest 3-month stretch divided by the average"),
    "lowest_3m_to_avg": ("Highest / lowest", "Lowest 3-month stretch divided by the average"),
    "variation": ("Variability", "Standard deviation divided by the average"),
    "typical_change": ("Variability", "Average month-to-month change, relative to the average"),
    "biggest_drop_pct": ("Sudden drops", "Largest fall from one month to the next (share)"),
    "biggest_drop_rel": ("Sudden drops", "Largest one-month fall in kWh, relative to the average"),
    "sudden_drop_share": ("Sudden drops", "Share of months that fell 50% or more"),
    "lasting_drop": ("Sudden drops", "Largest fall between one 3-month period and the next (share)"),
    "zero_share": ("Zero months", "Share of months with zero use"),
    "longest_zero_share": ("Zero months", "Longest run of zero months, as a share of all months"),
    "near_zero_share": ("Zero months", "Share of months under 10% of the consumer's median"),
    "summer_kwh": ("Summer vs winter", "Average use in June-August"),
    "winter_kwh": ("Summer vs winter", "Average use in December-February"),
    "summer_winter_log": ("Summer vs winter", "Log ratio of summer to winter use"),
    "season_swing": ("Summer vs winter", "Summer-winter gap, relative to the average"),
    "spring_to_avg": ("Summer vs winter", "March-May use divided by the average"),
    "autumn_to_avg": ("Summer vs winter", "September-November use divided by the average"),
    "latest_kwh": ("Level", "Average use in the last 3 months"),
    "recent_change": ("Trend", "Last 6 months compared with everything before"),
    "year_change": ("Trend", "Last 12 months compared with the same months a year earlier"),
    "trend": ("Trend", "Straight-line slope per month, relative to the average"),
}
FEATURE_NAMES = list(FEATURES)
REQUESTED_GROUPS = ("Sudden drops", "Zero months", "Highest / lowest", "Summer vs winter")


def _longest_run(mask: np.ndarray) -> np.ndarray:
    best = run = np.zeros(len(mask), dtype=int)
    for t in range(mask.shape[1]):
        run = np.where(mask[:, t], run + 1, 0)
        best = np.maximum(best, run)
    return best


def build_features(monthly: pd.DataFrame) -> pd.DataFrame:
    """One row of features per consumer, plus a few plain counts for display (not model inputs)."""
    v = monthly.to_numpy(dtype=float)
    periods = pd.PeriodIndex(monthly.columns, freq="M")
    cal = periods.month.to_numpy()
    seen = ~np.isnan(v)
    n = np.maximum(seen.sum(1), 1)
    f: dict[str, np.ndarray] = {}

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        avg = np.nanmean(v, 1)
        safe = np.where(avg > 0, avg, np.nan)
        med = np.nanmedian(v, 1)
        hi, lo = np.nanmax(v, 1), np.nanmin(v, 1)
        f.update(avg_kwh=avg, median_kwh=med, highest_kwh=hi, lowest_kwh=lo,
                 highest_to_avg=hi / safe, lowest_to_avg=lo / safe,
                 variation=np.nanstd(v, 1) / safe)

        # --- sudden drops (only between two consecutive observed months)
        step = np.diff(v, axis=1)
        prev = v[:, :-1]
        # Ignore falls that start from almost nothing: 2 kWh -> 0 is not a meaningful drop.
        pct = np.where(prev > 0.1 * safe[:, None], -step / prev, np.nan)
        pairs = np.maximum((~np.isnan(step)).sum(1), 1)
        f["typical_change"] = np.nanmean(np.abs(step), 1) / safe
        f["biggest_drop_pct"] = np.clip(np.nan_to_num(np.nanmax(pct, 1)), 0, 1)
        f["biggest_drop_rel"] = np.clip(np.nan_to_num(np.nanmax(-step, 1)), 0, None) / safe
        sudden = np.nan_to_num(pct) >= SUDDEN_DROP
        f["sudden_drop_share"] = sudden.sum(1) / pairs

        lasting = np.zeros(len(v))
        for t in range(3, v.shape[1] - 2):
            a, b = v[:, t - 3:t], v[:, t:t + 3]
            before, after = a.mean(1), b.mean(1)          # NaN if any month is missing
            fall = np.where(before > 0.1 * safe, 1 - after / before, np.nan)
            lasting = np.fmax(lasting, fall)
        f["lasting_drop"] = np.clip(lasting, 0, 1)

        three = np.stack([v[:, t:t + 3].mean(1) for t in range(v.shape[1] - 2)], 1)
        f["highest_3m_to_avg"] = np.nanmax(three, 1) / safe
        f["lowest_3m_to_avg"] = np.nanmin(three, 1) / safe

        # --- zero-consumption months
        zero = seen & (v <= 0)
        longest_zero = _longest_run(zero)
        f["zero_share"] = zero.sum(1) / n
        f["longest_zero_share"] = longest_zero / n
        f["near_zero_share"] = (seen & (v < 0.1 * med[:, None])).sum(1) / n

        # --- summer vs winter
        s = np.nanmean(np.where(np.isin(cal, SUMMER), v, np.nan), 1)
        w = np.nanmean(np.where(np.isin(cal, WINTER), v, np.nan), 1)
        f.update(summer_kwh=s, winter_kwh=w,
                 summer_winter_log=np.log((s + 0.05 * safe) / (w + 0.05 * safe)),
                 season_swing=(s - w) / safe,
                 spring_to_avg=np.nanmean(np.where(np.isin(cal, (3, 4, 5)), v, np.nan), 1) / safe,
                 autumn_to_avg=np.nanmean(np.where(np.isin(cal, (9, 10, 11)), v, np.nan), 1) / safe)

        # --- trend
        T = v.shape[1]
        order = np.where(seen, np.cumsum(seen[:, ::-1], 1)[:, ::-1], 0)     # 1 = latest observed month
        f["latest_kwh"] = np.nanmean(np.where((order >= 1) & (order <= 3), v, np.nan), 1)
        late = np.nanmean(np.where((order >= 1) & (order <= 6), v, np.nan), 1)
        early = np.nanmean(np.where(order > 6, v, np.nan), 1)
        f["recent_change"] = np.clip((late - early) / safe, -5, 5)
        if T >= 13:
            now, ago = v[:, 12:][:, -12:], v[:, :-12][:, -12:]
            both = ~np.isnan(now) & ~np.isnan(ago)
            a, b = np.where(both, now, 0).sum(1), np.where(both, ago, 0).sum(1)
            f["year_change"] = np.where(both.sum(1) >= 3, (a - b) / np.where(a + b > 0, a + b, np.nan), np.nan)
        else:
            f["year_change"] = np.full(len(v), np.nan)
        x = np.where(seen, np.arange(T, dtype=float), np.nan)
        xc = x - np.nanmean(x, 1)[:, None]
        f["trend"] = np.nansum(xc * v, 1) / np.nansum(xc ** 2, 1) / safe

    out = pd.DataFrame(f, index=monthly.index)[FEATURE_NAMES].replace([np.inf, -np.inf], np.nan)
    # Display-only facts for the dashboard and reports
    out["months_seen"] = seen.sum(1)
    out["zero_months"] = zero.sum(1)
    out["sudden_drops"] = sudden.sum(1)
    has_drop = np.nan_to_num(pct).max(1) > 0 if pct.shape[1] else np.zeros(len(v), bool)
    where = np.argmax(np.nan_to_num(pct), 1) + 1 if pct.shape[1] else np.zeros(len(v), int)
    out["biggest_drop_month"] = np.where(has_drop, np.asarray(monthly.columns.astype(str))[where], "")
    return out

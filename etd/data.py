"""Data collection and preprocessing.

Two entry points:
* prepare_sgcc()      - raw SGCC daily file -> clean monthly table used for training
* read_consumption()  - any uploaded table (wide/long, daily/monthly) -> the same monthly shape
"""
from __future__ import annotations

import struct
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

SGCC_URL = "https://raw.githubusercontent.com/henryRDlab/ElectricityTheftDetection/master/"
SGCC_PARTS = ("data.z01", "data.z02", "data.zip")

MIN_DAYS_PER_MONTH = 10   # a month needs this many daily readings to be usable
MIN_MONTHS = 6            # a consumer needs this many usable months to be scored
SPIKE_FACTOR = 3          # daily readings above 3 x the consumer's own 99th percentile are capped

ID_NAMES = ("cons_no", "consumer_id", "consumer", "customer_id", "customer", "meter_id", "meter", "id")
LABEL_NAMES = ("flag", "label", "theft", "is_theft", "fraud")
DATE_NAMES = ("month", "date", "period", "reading_date", "billing_month")
KWH_NAMES = ("kwh", "consumption", "units", "usage", "consumption_kwh", "monthly_kwh", "value")


# ---------------------------------------------------------------- SGCC dataset
def download_sgcc(folder: Path) -> Path:
    """Download the three archive parts, join them and extract data.csv (checksum verified)."""
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "data.csv"
    if out.exists():
        return out
    for part in SGCC_PARTS:
        if not (folder / part).exists():
            print("downloading", part)
            urllib.request.urlretrieve(SGCC_URL + part, folder / part)
    blob = b"".join((folder / p).read_bytes() for p in SGCC_PARTS)
    head, central = blob.index(b"PK\x03\x04"), blob.rindex(b"PK\x01\x02")
    name_len, extra_len = struct.unpack("<HH", blob[head + 26:head + 30])
    crc, size, _ = struct.unpack("<III", blob[central + 16:central + 28])
    start = head + 30 + name_len + extra_len
    raw = zlib.decompressobj(-15).decompress(blob[start:start + size])
    if zlib.crc32(raw) != crc:
        raise ValueError("Dataset checksum does not match - delete the parts and download again.")
    out.write_bytes(raw)
    return out


def daily_to_monthly(daily: pd.DataFrame, min_days: int = MIN_DAYS_PER_MONTH) -> pd.DataFrame:
    """Average daily use x days in the month; months with too few readings become missing."""
    periods = daily.columns.to_period("M")
    t = daily.T.groupby(periods)
    mean, seen = t.mean().T, t.count().T
    need = np.minimum(min_days, np.asarray(t.size()))          # partial months at the edges
    return (mean * mean.columns.days_in_month).where(seen >= need)


def cap_spikes(daily: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Cap impossible single-day spikes at SPIKE_FACTOR x the consumer's own 99th percentile."""
    v = daily.to_numpy(dtype=float, copy=True)
    with np.errstate(all="ignore"):
        ref = pd.DataFrame(np.where(v > 0, v, np.nan)).quantile(0.99, axis=1).to_numpy()
    cap = (SPIKE_FACTOR * ref)[:, None]
    hit = v > cap
    return pd.DataFrame(np.where(hit, cap, v), index=daily.index, columns=daily.columns), int(hit.sum())


def prepare_sgcc(csv: Path) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Return (monthly kWh, theft label, log of what each cleaning step did)."""
    raw = pd.read_csv(csv).set_index("CONS_NO")
    y = raw.pop("FLAG").astype(int)
    raw.columns = pd.to_datetime(raw.columns)
    daily = raw[sorted(raw.columns)]
    log = {"consumers_raw": len(daily), "theft_raw": int(y.sum()), "days": daily.shape[1],
           "missing_share": float(daily.isna().to_numpy().mean())}

    daily = daily.mask(daily < 0)
    empty = daily.isna().all(axis=1)
    log["removed_no_readings"] = int(empty.sum())
    daily, y = daily[~empty], y[~empty]

    # Identical profiles: keep one copy; if copies carry different labels, keep none.
    key = pd.util.hash_pandas_object(daily.fillna(-1), index=False)
    conflict = y.groupby(key).transform("nunique") > 1
    repeat = key.duplicated() & ~conflict
    log["removed_conflicting_labels"], log["removed_duplicates"] = int(conflict.sum()), int(repeat.sum())
    daily, y = daily[~(conflict | repeat)], y[~(conflict | repeat)]

    daily, log["spikes_capped"] = cap_spikes(daily)
    monthly = daily_to_monthly(daily)

    short = monthly.notna().sum(axis=1) < MIN_MONTHS
    log["removed_short_history"] = int(short.sum())
    monthly, y = monthly[~short], y[~short]
    idle = monthly.fillna(0).max(axis=1) <= 0
    log["set_aside_never_used"], log["never_used_theft"] = int(idle.sum()), int(y[idle].sum())
    monthly, y = monthly[~idle], y[~idle]

    monthly.columns = monthly.columns.astype(str)
    log.update(consumers_clean=len(monthly), theft_clean=int(y.sum()), months=monthly.shape[1])
    return monthly.astype("float32"), y, log


# ---------------------------------------------------------------- uploaded files
def _find(cols: dict[str, object], names: tuple[str, ...]):
    return next((cols[n] for n in names if n in cols), None)


def _as_date(col) -> pd.Timestamp | None:
    """Parse a column heading as a date; plain numbers and words are not dates."""
    if isinstance(col, (pd.Timestamp, np.datetime64)) or hasattr(col, "year"):
        return pd.Timestamp(col)
    text = str(col).strip()
    if not any(ch.isdigit() for ch in text) or not any(ch in text for ch in "-/ ") or len(text) < 6:
        return None
    try:
        return pd.to_datetime(text)
    except (ValueError, TypeError):
        return None


def _clean_kwh(values: pd.DataFrame | pd.Series):
    num = values.apply(pd.to_numeric, errors="coerce") if isinstance(values, pd.DataFrame) \
        else pd.to_numeric(values, errors="coerce")
    return num.where((num >= 0) & np.isfinite(num))


def read_consumption(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None, list[str]]:
    """Turn an uploaded table into (monthly kWh, labels or None, notes for the user).

    Wide: one row per consumer, one column per month (2024-01) or day (2024-01-31).
    Long: one row per reading with consumer id, date/month and kWh columns.
    Raises ValueError with a readable message when the table cannot be understood.
    """
    notes: list[str] = []
    df = df.dropna(how="all").dropna(axis=1, how="all")
    names = {str(c).strip().lower().replace(" ", "_"): c for c in df.columns}
    id_col, label_col = _find(names, ID_NAMES), _find(names, LABEL_NAMES)
    date_col, kwh_col = _find(names, DATE_NAMES), _find(names, KWH_NAMES)
    if id_col is None:
        raise ValueError("No consumer ID column found. Name it consumer_id (or CONS_NO).")
    if df[id_col].isna().any():
        notes.append(f"{int(df[id_col].isna().sum())} rows without a consumer ID were ignored.")
    df = df[df[id_col].notna()].copy()
    df[id_col] = df[id_col].astype(str).str.strip()

    if date_col is not None and kwh_col is not None:                       # long format
        when = pd.to_datetime(df[date_col], errors="coerce")
        if when.isna().all():
            raise ValueError(f"The '{date_col}' column does not contain readable dates.")
        if when.isna().any():
            notes.append(f"{int(when.isna().sum())} rows with unreadable dates were ignored.")
        rows = pd.DataFrame({"id": df[id_col], "when": when, "kwh": _clean_kwh(df[kwh_col])}).dropna(subset=["when"])
        repeats = int(rows.duplicated(["id", "when"]).sum())
        if repeats:
            notes.append(f"{repeats} repeated readings (same consumer and date) were ignored; the first was kept.")
            rows = rows.drop_duplicates(["id", "when"])
        table = rows.pivot(index="id", columns="when", values="kwh").sort_index(axis=1)
        labels = df.groupby(id_col)[label_col].first() if label_col is not None else None
    else:                                                                  # wide format
        dates = {c: d for c in df.columns if c not in (id_col, label_col) and (d := _as_date(c)) is not None}
        if len(dates) < MIN_MONTHS:
            raise ValueError("Could not find consumption columns. Use one column per month (2024-01, 2024-02, ...) "
                             "or three columns: consumer_id, month, kwh.")
        repeats = int(df.duplicated(id_col).sum())
        if repeats:
            notes.append(f"{repeats} repeated consumer IDs were ignored; the first row of each was kept.")
            df = df.drop_duplicates(id_col)
        df = df.set_index(id_col)
        bad = df[list(dates)]
        table = _clean_kwh(bad)
        lost = int(bad.notna().to_numpy().sum() - table.notna().to_numpy().sum())
        if lost:
            notes.append(f"{lost} negative or non-numeric readings were treated as missing.")
        table.columns = pd.DatetimeIndex(list(dates.values()))
        table = table.sort_index(axis=1)
        labels = df[label_col] if label_col is not None else None

    per_month = pd.Series(1, index=table.columns).groupby(table.columns.to_period("M")).sum()
    if per_month.median() > 3:
        table, _ = cap_spikes(table)
        table = daily_to_monthly(table)
        notes.append("Daily readings were combined into monthly totals.")
    else:
        table = table.T.groupby(table.columns.to_period("M")).sum(min_count=1).T
    # Put skipped calendar months back as missing so 'previous month' always means the previous month.
    table = table.reindex(columns=pd.period_range(table.columns.min(), table.columns.max(), freq="M"))
    table.columns = table.columns.astype(str)
    table.index.name = "consumer_id"

    if labels is not None:
        labels = pd.to_numeric(labels, errors="coerce")
        labels = labels.reindex(table.index).astype("Int64") if labels.dropna().isin([0, 1]).all() else None
    return table.astype("float64"), labels, notes

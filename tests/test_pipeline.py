"""Checks on cleaning, features, upload reading and risk scoring."""
import numpy as np
import pandas as pd
import pytest

from etd.data import cap_spikes, daily_to_monthly, read_consumption
from etd.features import FEATURE_NAMES, build_features
from etd.models import use_group
from etd.risk import risk_band, risk_score, score_consumers, score_drivers

MONTHS = [str(p) for p in pd.period_range("2023-01", periods=24, freq="M")]


def table(*rows, months=MONTHS):
    return pd.DataFrame(rows, columns=months[:len(rows[0])], index=[f"C{i}" for i in range(len(rows))], dtype=float)


# ---------- the features the reviewer asked for
def test_steady_consumer_has_no_warning_signs():
    f = build_features(table([200] * 24)).iloc[0]
    assert f.zero_months == 0 and f.sudden_drops == 0 and f.biggest_drop_pct == 0
    assert f.highest_kwh == f.lowest_kwh == 200 and abs(f.season_swing) < 1e-9 and abs(f.trend) < 1e-9


def test_sudden_drop_is_measured_and_dated():
    f = build_features(table([200] * 12 + [50] * 12)).iloc[0]
    assert f.biggest_drop_pct == pytest.approx(0.75) and f.sudden_drops == 1
    assert f.biggest_drop_month == "2024-01" and f.lasting_drop == pytest.approx(0.75)


def test_zero_months_count_and_longest_run():
    f = build_features(table([100] * 10 + [0] * 3 + [100] * 5 + [0] + [100] * 5)).iloc[0]
    assert f.zero_months == 4 and f.zero_share == pytest.approx(4 / 24)
    assert f.longest_zero_share == pytest.approx(3 / 24)


def test_summer_and_winter_use():
    row = [300 if int(m[-2:]) in (6, 7, 8) else 100 for m in MONTHS]
    f = build_features(table(row)).iloc[0]
    assert f.summer_kwh == 300 and f.winter_kwh == 100 and f.season_swing > 0 and f.summer_winter_log > 0
    assert f.highest_kwh == 300 and f.lowest_kwh == 100


def test_missing_months_are_not_drops_or_zeros():
    f = build_features(table([200] * 10 + [np.nan] * 4 + [200] * 10)).iloc[0]
    assert f.sudden_drops == 0 and f.zero_months == 0 and f.months_seen == 20


def test_drop_from_almost_nothing_is_ignored():
    f = build_features(table([200] * 10 + [2, 0] + [200] * 12)).iloc[0]
    assert f.sudden_drops == 1                       # 200 -> 2 counts, 2 -> 0 does not


def test_history_length_is_not_a_model_input():
    assert not {"months_seen", "zero_months", "sudden_drops"} & set(FEATURE_NAMES)


# ---------- cleaning
def test_daily_to_monthly_scales_partial_months_and_drops_sparse_ones():
    days = pd.date_range("2024-01-01", "2024-02-29")
    d = pd.DataFrame([np.full(len(days), 2.0)], columns=days)
    d.iloc[0, 15:31] = np.nan                        # January has 15 readings: still usable
    d.iloc[0, 36:] = np.nan                          # February has 5 readings: not usable
    m = daily_to_monthly(d).iloc[0]
    assert m.iloc[0] == pytest.approx(62) and np.isnan(m.iloc[1])


def test_spike_is_capped():
    d = pd.DataFrame([[5.0] * 499 + [800003.0]])
    out, n = cap_spikes(d)
    assert n == 1 and out.iloc[0].max() == pytest.approx(15)


# ---------- uploads
def wide(n=12, **extra):
    return pd.DataFrame({"Consumer ID": ["A", "B"], **{m: [100, 50] for m in MONTHS[:n]}, **extra})


def test_wide_and_long_files_give_the_same_table():
    w, _, _ = read_consumption(wide())
    long = wide().melt("Consumer ID", var_name="month", value_name="kwh").rename(columns={"Consumer ID": "consumer_id"})
    l, _, _ = read_consumption(long)
    pd.testing.assert_frame_equal(w, l, check_names=False)


def test_skipped_calendar_month_becomes_missing():
    m, _, _ = read_consumption(wide().drop(columns="2023-05"))
    assert list(m.columns) == MONTHS[:12] and m["2023-05"].isna().all()


def test_bad_readings_and_repeated_ids_are_reported():
    d = wide().astype(object)
    d.loc[0, "2023-03"], d.loc[1, "2023-04"] = -5, "n/a?"
    m, _, notes = read_consumption(pd.concat([d, d.iloc[[0]]]))
    assert len(m) == 2 and np.isnan(m.loc["A", "2023-03"]) and np.isnan(m.loc["B", "2023-04"])
    assert any("repeated" in n for n in notes) and any("negative" in n for n in notes)


def test_rows_without_an_id_are_reported():
    d = wide().astype(object)
    d.loc[1, "Consumer ID"] = None
    m, _, notes = read_consumption(d)
    assert len(m) == 1 and any("without a consumer ID" in n for n in notes)


def test_labels_are_read_when_present():
    _, y, _ = read_consumption(wide(FLAG=[1, 0]))
    assert y.tolist() == [1, 0]


@pytest.mark.parametrize("bad", [pd.DataFrame({"name": ["x"], "kwh": [1]}), pd.DataFrame({"consumer_id": ["x"], "kwh": [1]})])
def test_unusable_files_give_a_readable_error(bad):
    with pytest.raises(ValueError):
        read_consumption(bad)


# ---------- risk score
def test_score_is_monotonic_and_bands_match_cutoffs():
    raw = np.linspace(0, 1, 101)
    s, b = risk_score(raw, 0.1, 0.4, 0.9), risk_band(raw, 0.1, 0.4)
    assert (np.diff(s) >= 0).all() and s.min() == 0 and s.max() == 100
    assert ((s >= 70) == (b == "High")).all() and ((s < 40) == (b == "Low")).all()


def test_use_groups():
    assert list(use_group([10, 150, 900], [100, 300])) == ["Low use", "Medium use", "High use"]


def test_drivers_add_up_to_the_model_output():
    import joblib
    from pathlib import Path
    root = Path(__file__).parent.parent
    bundle = joblib.load(root / "models" / "model.joblib")
    monthly, _, _ = read_consumption(pd.read_csv(root / "data" / "sample_consumers.csv").head(5))
    scored = score_consumers(monthly, bundle)
    x = scored[FEATURE_NAMES].astype(float)
    margin = bundle["model"][-1].predict(bundle["model"][:-1].transform(x), output_margin=True)
    push = [score_drivers(r, bundle).sum() for _, r in scored.iterrows()]
    assert np.ptp(margin - push) < 1e-3              # differ only by the model's constant starting value


def test_connection_that_never_used_electricity_is_not_scored():
    import joblib
    from pathlib import Path
    bundle = joblib.load(Path(__file__).parent.parent / "models" / "model.joblib")
    out = score_consumers(table([0] * 24, [150] * 24, [100] * 3 + [np.nan] * 21), bundle)
    assert out.risk_band["C0"] == "No recorded use" and np.isnan(out.risk_score["C0"])
    assert out.risk_band["C2"] == "Not enough data" and out.risk_score["C1"] >= 0

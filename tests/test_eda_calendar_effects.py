import numpy as np
import pandas as pd
import pytest

from invopt.eda import calendar_effects as ce

WEEKDAY_FACTOR = dict(
    zip(ce.WEEKDAYS, [1.3, 1.25, 0.9, 0.85, 0.85, 0.9, 1.05], strict=True)
)  # Saturday first


def make_calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    calendar = pd.DataFrame(index=dates.rename("date"))
    for column in ("event_name_1", "event_type_1", "event_name_2", "event_type_2"):
        calendar[column] = pd.Series(np.nan, index=calendar.index, dtype=object)
    calendar["snap_CA"] = (dates.day <= 10).astype(int)
    return calendar


def weekday_series(dates: pd.DatetimeIndex, base: float = 1000.0) -> pd.Series:
    factors = np.array([WEEKDAY_FACTOR[name] for name in dates.day_name()])
    return pd.Series(base * factors, index=dates.rename("date"), name="total")


def test_aggregate_demand_totals_and_groups():
    dates = pd.date_range("2011-01-29", periods=3, name="date")
    demand = pd.DataFrame(
        {"a": [1.0, 2, 3], "b": [10.0, 20, 30], "c": [100.0, 200, 300]}, index=dates
    )
    items = pd.DataFrame(
        {"dept_id": ["D1", "D2", "D1"], "state_id": ["CA", "CA", "TX"]}, index=demand.columns
    )
    assert ce.aggregate_demand(demand).tolist() == [111.0, 222.0, 333.0]
    by_dept = ce.aggregate_demand(demand, items, "dept_id")
    assert by_dept["D1"].tolist() == [101.0, 202.0, 303.0]
    by_both = ce.aggregate_demand(demand, items, ["state_id", "dept_id"])
    assert sorted(by_both.columns) == ["CA_D1", "CA_D2", "TX_D1"]
    assert by_both.sum(axis=1).tolist() == [111.0, 222.0, 333.0]
    with pytest.raises(ValueError):
        ce.aggregate_demand(demand, by="dept_id")


def test_weekday_profile_recovers_the_planted_factors():
    dates = pd.date_range("2011-01-29", periods=364)  # starts on a Saturday, 52 full weeks
    profile = ce.weekday_profile(weekday_series(dates))
    assert profile.index.tolist() == ce.WEEKDAYS
    expected = np.array(list(WEEKDAY_FACTOR.values()))
    np.testing.assert_allclose(profile.to_numpy(), expected / expected.mean())


def test_monthly_profile_ignores_partial_years():
    dates = pd.date_range("2011-06-01", "2015-06-30", name="date")
    total = pd.Series(100.0 + 10.0 * dates.month, index=dates)
    total[dates.year.isin([2011, 2015])] *= 50.0  # would wreck the profile if included
    profile = ce.monthly_profile(total)
    assert profile[12] / profile[1] == pytest.approx(220.0 / 110.0)
    assert profile.index.tolist() == list(range(1, 13))


def test_snap_uplift_is_recovered_within_weekday():
    dates = pd.date_range("2011-01-29", periods=728)
    calendar = make_calendar(dates)
    snap = calendar["snap_CA"].to_numpy().astype(bool)
    total = weekday_series(dates) * np.where(snap, 1.2, 1.0)
    result = ce.snap_uplift(total, calendar["snap_CA"])
    assert result["weekday_adjusted"] == pytest.approx(1.2)
    assert result["snap_days"] == snap.sum()


def event_fixture() -> tuple[pd.Series, pd.DataFrame, list[pd.Timestamp]]:
    dates = pd.date_range("2011-01-29", periods=400)
    calendar = make_calendar(dates)
    total = weekday_series(dates)
    feast_days = [dates[60], dates[165], dates[270]]
    for day in feast_days:
        calendar.loc[day, ["event_name_1", "event_type_1"]] = ["Feast", "Cultural"]
        total[day] *= 2.0
        total[day - pd.Timedelta(days=1)] *= 1.5
    closed = dates[200]
    calendar.loc[closed, ["event_name_2", "event_type_2"]] = ["Closure", "National"]
    total[closed] = 0.0
    return total, calendar, feast_days


def test_event_days_reads_both_event_slots():
    _, calendar, feast_days = event_fixture()
    events = ce.event_days(calendar)
    assert events["event_name"].tolist() == ["Feast", "Feast", "Closure", "Feast"]
    assert events["date"].tolist()[:2] == feast_days[:2]
    assert set(events["event_type"]) == {"Cultural", "National"}


def test_event_study_is_centred_on_the_event_day():
    total, calendar, _ = event_fixture()
    study = ce.event_study(total, calendar, window=3)
    assert study.index.tolist() == [-3, -2, -1, 0, 1, 2, 3]
    assert study.loc[0, "Cultural"] == pytest.approx(2.0)
    assert study.loc[-1, "Cultural"] == pytest.approx(1.5)
    assert study.loc[[-3, -2, 1, 2, 3], "Cultural"].to_numpy() == pytest.approx(1.0)
    assert study.loc[0, "National"] == pytest.approx(0.0)


def test_event_uplift_lists_each_named_event():
    total, calendar, _ = event_fixture()
    uplift = ce.event_uplift(total, calendar)
    assert uplift.index.tolist() == ["Closure", "Feast"]  # sorted by the ratio on the day
    assert uplift.loc["Feast", "n"] == 3
    assert uplift.loc["Feast", "event_type"] == "Cultural"
    assert uplift.loc["Feast", ["day_before", "on_day", "day_after"]].to_numpy(
        dtype=float
    ) == pytest.approx([1.5, 2.0, 1.0])
    assert uplift.loc["Closure", "on_day"] == pytest.approx(0.0)


def test_regression_recovers_planted_multiplicative_effects():
    dates = pd.date_range("2011-01-29", periods=728)
    calendar = make_calendar(dates)
    total = weekday_series(dates, base=1e6)  # large, so log(1 + x) is log(x)
    snap = calendar["snap_CA"].to_numpy().astype(bool)
    total = total * np.where(snap, 1.15, 1.0)
    feast = dates[np.arange(40, 728, 90)]
    calendar.loc[feast, ["event_name_1", "event_type_1"]] = ["Feast", "Cultural"]
    total[feast] *= 0.8
    total[dates[300]] = 0.0  # a closure, dropped by default

    effects, r2 = ce.calendar_regression(total, calendar, snap_col="snap_CA")
    effect = effects.set_index(["group", "term"])["effect"]
    assert r2 > 0.9999
    assert effect["snap", "snap_CA"] == pytest.approx(1.15, rel=1e-3)
    assert effect["event", "Cultural"] == pytest.approx(0.8, rel=1e-3)
    assert effect["weekday", "Tuesday"] == pytest.approx(0.85 / 1.3, rel=1e-3)
    assert ("weekday", "Saturday") not in effect.index  # the reference level

    _, r2_with_closure = ce.calendar_regression(
        total, calendar, snap_col="snap_CA", drop_closed=False
    )
    assert r2_with_closure < r2

import numpy as np
import pandas as pd
import pytest

from invopt.eda import price as pr


def frame(columns: dict) -> pd.DataFrame:
    table = pd.DataFrame(columns, dtype=float)
    table.index = pd.date_range("2011-01-29", periods=len(table), name="date")
    return table


def promo_prices(n_weeks: int = 60, every: int = 6, base: float = 10.0, cut: float = 0.8):
    """Weekly prices at ``base`` with a one-week cut every ``every`` weeks."""
    weekly = np.full(n_weeks, base)
    weekly[every - 1 :: every] = base * cut
    return np.repeat(weekly, 7)


def test_relative_price_never_reads_the_future():
    rng = np.random.default_rng(0)
    prices = frame({"a": rng.uniform(1, 5, size=200), "b": promo_prices()[:200]})
    base = pr.relative_price(prices, window_days=28, min_periods=7)

    for t in (60, 120, 199):
        changed = prices.copy()
        changed.iloc[t + 1 :] *= 100.0  # rewrite everything after day t
        other = pr.relative_price(changed, window_days=28, min_periods=7)
        pd.testing.assert_frame_equal(other.iloc[: t + 1], base.iloc[: t + 1])
        pd.testing.assert_frame_equal(
            pr.promotion_flags(other).iloc[: t + 1], pr.promotion_flags(base).iloc[: t + 1]
        )


def test_relative_price_is_price_over_the_trailing_median():
    prices = frame({"a": np.r_[np.full(40, 10.0), np.full(7, 9.0), np.full(10, 10.0)]})
    relative = pr.relative_price(prices, window_days=28, min_periods=14)
    assert relative["a"].iloc[:14].isna().all()  # not enough history yet
    assert relative["a"].iloc[20] == pytest.approx(1.0)
    assert relative["a"].iloc[40:47].to_numpy() == pytest.approx(0.9)
    assert relative["a"].iloc[50] == pytest.approx(1.0)


def test_a_ten_percent_cut_is_flagged_at_95_but_not_at_85():
    prices = frame({"a": np.r_[np.full(40, 10.0), np.full(7, 9.0), np.full(10, 10.0)]})
    relative = pr.relative_price(prices, window_days=28, min_periods=14)
    assert pr.promotion_flags(relative, 0.95)["a"].sum() == 7
    assert pr.promotion_flags(relative, 0.85)["a"].sum() == 0
    assert not pr.promotion_flags(relative)["a"].iloc[:14].any()  # unknown is not a promotion


def test_price_change_summary_counts_and_sizes_changes():
    prices = frame(
        {
            "two_changes": np.r_[np.full(10, 10.0), np.full(10, 9.0), np.full(10, 10.0)],
            "flat": np.full(30, 4.0),
            "late": np.r_[np.full(10, np.nan), np.full(10, 2.0), np.full(10, 3.0)],
        }
    )
    summary = pr.price_change_summary(prices)
    assert summary["n_changes"].tolist() == [2, 0, 1]
    assert summary.loc["two_changes", "median_abs_change"] == pytest.approx((0.1 + 1 / 9) / 2)
    assert np.isnan(summary.loc["flat", "median_abs_change"])
    assert summary.loc["flat", "price_cv"] == pytest.approx(0.0)
    assert summary.loc["late", "priced_days"] == 20
    assert summary.loc["late", "price_growth"] == pytest.approx(0.5)
    assert summary.loc["two_changes", "price_growth"] == pytest.approx(0.0)


def test_promotion_uplift_per_series_and_pooled():
    prices = frame({"small": promo_prices(), "big": promo_prices()})
    relative = pr.relative_price(prices)
    on_promo = pr.promotion_flags(relative).to_numpy()
    demand = frame({"small": np.full(len(prices), 10.0), "big": np.full(len(prices), 100.0)})
    demand = demand * np.where(on_promo, [2.0, 3.0], 1.0)

    table, pooled = pr.promotion_uplift(demand, relative)
    assert table.loc["small", "uplift"] == pytest.approx(2.0)
    assert table.loc["big", "uplift"] == pytest.approx(3.0)
    assert table["promo_days"].iloc[0] == on_promo[:, 0].sum()
    # Pooled weights by volume: (10*2 + 100*3) / (10 + 100) per promotion day.
    assert pooled == pytest.approx(320.0 / 110.0)

    too_few, _ = pr.promotion_uplift(demand, relative, min_days=10_000)
    assert too_few["uplift"].isna().all()


def test_planted_elasticity_is_recovered():
    prices = frame(
        {
            "a": promo_prices(cut=0.8),
            "b": promo_prices(cut=0.7, every=5),
            "c": promo_prices(cut=0.9, every=4),
            "d": promo_prices(cut=0.6, every=7),
        }
    )
    relative = pr.relative_price(prices)
    rel = relative.fillna(1.0).to_numpy()
    elasticity = np.array([-1.5, -1.5, -0.5, -0.5])
    demand = frame(dict(zip("abcd", (1e5 * rel**elasticity).T, strict=True)))

    pooled = pr.price_elasticity(demand, relative, min_obs=20)
    assert pooled.index.tolist() == ["all"]
    assert -1.5 < pooled.loc["all", "elasticity"] < -0.5
    assert pooled.loc["all", "n_series"] == 4

    groups = pd.Series(["elastic", "elastic", "inelastic", "inelastic"], index=list("abcd"))
    by_group = pr.price_elasticity(demand, relative, groups=groups, min_obs=20)
    assert by_group.loc["elastic", "elasticity"] == pytest.approx(-1.5, abs=0.02)
    assert by_group.loc["inelastic", "elasticity"] == pytest.approx(-0.5, abs=0.02)
    assert by_group.loc["elastic", "se"] < 0.05


def test_series_without_price_variation_are_left_out_of_the_elasticity():
    prices = frame({"moves": promo_prices(), "flat": np.full(420, 3.0)})
    relative = pr.relative_price(prices)
    demand = frame(
        {"moves": 1e4 * relative["moves"].fillna(1.0) ** -1.0, "flat": np.full(420, 50.0)}
    )
    result = pr.price_elasticity(demand, relative, min_obs=20)
    assert result.loc["all", "n_series"] == 1
    assert result.loc["all", "elasticity"] == pytest.approx(-1.0, abs=0.02)


def test_price_cuts_measures_how_long_each_cut_lasts():
    prices = frame(
        {
            "short_promo": np.r_[np.full(20, 10.0), np.full(7, 8.0), np.full(23, 10.0)],
            "lasting_cut": np.r_[np.full(30, 10.0), np.full(20, 7.0)],
            "small_cut": np.r_[np.full(25, 10.0), np.full(25, 9.8)],
            "late": np.r_[np.full(10, np.nan), np.full(20, 5.0), np.full(20, 4.0)],
        }
    )
    cuts = pr.price_cuts(prices).set_index("series_id")
    assert sorted(cuts.index) == ["lasting_cut", "late", "short_promo"]  # 2% is not a cut
    assert cuts.loc["short_promo", "days"] == 7
    assert cuts.loc["short_promo", "depth"] == pytest.approx(0.2)
    assert cuts.loc["short_promo", "date"] == prices.index[20]
    assert np.isnan(cuts.loc["lasting_cut", "days"])
    assert cuts.loc["lasting_cut", "days_observed"] == 20
    assert cuts.loc["late", "depth"] == pytest.approx(0.2)


def test_cuts_and_increases_can_have_different_responses():
    weeks = 120
    cut = np.repeat(np.where(np.arange(weeks) % 6 == 2, 0.8, 1.0), 7)
    rise = np.repeat(np.where(np.arange(weeks) % 6 == 4, 1.2, 1.0), 7)
    prices = frame({"a": 10.0 * cut * rise, "b": 4.0 * cut * rise})
    relative = pr.relative_price(prices)
    rel = relative.fillna(1.0).to_numpy()
    # Sales respond to cuts with elasticity -2 and do not respond to increases at all.
    response = np.minimum(rel, 1.0) ** -2.0
    demand = frame({"a": 1e5 * response[:, 0], "b": 3e5 * response[:, 1]})

    both = pr.price_elasticity(demand, relative, min_obs=20, asymmetric=True).loc["all"]
    assert both["elasticity_cuts"] == pytest.approx(-2.0, abs=0.02)
    assert both["elasticity_increases"] == pytest.approx(0.0, abs=0.02)
    assert both["se_cuts"] < 0.05
    assert both["n_series"] == 2

    pooled = pr.price_elasticity(demand, relative, min_obs=20).loc["all", "elasticity"]
    assert -2.0 < pooled < 0.0  # one slope for both sides hides the difference


def test_detrending_removes_a_life_cycle_confound():
    weeks = 120
    weekly_price = np.where(np.arange(weeks) >= 60, 12.0, 10.0)  # one lasting increase
    prices = frame({"a": np.repeat(weekly_price, 7), "b": np.repeat(weekly_price, 7) / 2})
    relative = pr.relative_price(prices)
    growth = np.exp(0.002 * np.arange(weeks * 7))  # sales grow all along, whatever the price
    demand = frame({"a": 1e5 * growth, "b": 2e5 * growth})

    plain = pr.price_elasticity(demand, relative, min_obs=20).loc["all", "elasticity"]
    detrended = pr.price_elasticity(demand, relative, min_obs=20, detrend=True)
    assert abs(detrended.loc["all", "elasticity"]) < abs(plain)
    assert detrended.loc["all", "n_series"] == 2


def test_price_event_study_lines_up_weeks_with_the_event():
    n = 400
    cut_price = np.r_[np.full(200, 10.0), np.full(n - 200, 8.0)]
    rise_price = np.r_[np.full(150, 5.0), np.full(n - 150, 6.0)]
    edge_price = np.r_[np.full(n - 10, 3.0), np.full(10, 2.0)]  # too close to the end
    prices = frame({"cut": cut_price, "rise": rise_price, "edge": edge_price})
    demand = frame(
        {
            "cut": np.where(np.arange(n) >= 200, 20.0, 10.0),  # doubles on the day of the cut
            "rise": np.full(n, 7.0),  # does not react
            "edge": np.full(n, 4.0),
        }
    )

    cuts = pr.price_event_study(demand, prices, "cut", weeks_before=4, weeks_after=6)
    assert cuts.index.tolist() == list(range(-4, 6))
    assert (cuts["n_events"] == 1).all()
    assert cuts.loc[-4:-1, "pooled"].to_numpy() == pytest.approx(1.0)
    assert cuts.loc[0:5, "pooled"].to_numpy() == pytest.approx(2.0)
    assert cuts.loc[0, "median"] == pytest.approx(2.0)

    rises = pr.price_event_study(demand, prices, "increase", weeks_before=4, weeks_after=6)
    assert (rises["n_events"] == 1).all()
    assert rises["pooled"].to_numpy() == pytest.approx(1.0)

    none = pr.price_event_study(demand[["edge"]], prices[["edge"]], "increase")
    assert (none["n_events"] == 0).all() and none["pooled"].isna().all()
    with pytest.raises(ValueError):
        pr.price_event_study(demand, prices, "sideways")

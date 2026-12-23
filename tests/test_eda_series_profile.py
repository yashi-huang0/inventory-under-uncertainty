import numpy as np
import pandas as pd
import pytest

from invopt import data
from invopt.eda import series_profile as sp
from invopt.eda._util import aggregate_time, group_sum, permute_active

pytest.importorskip("scipy")


def frame(columns: dict) -> pd.DataFrame:
    table = pd.DataFrame(columns, dtype=float)
    table.index = pd.date_range("2011-01-29", periods=len(table), name="date")
    return table


def test_launch_is_the_first_sale_and_never_sold_is_missing():
    demand = frame(
        {"late": [0, 0, 3, 0, 1], "never": [0, 0, 0, 0, 0], "first_day": [2, 0, 0, 0, 0]}
    )

    launch = sp.launch_dates(demand)
    assert launch["late"] == demand.index[2]
    assert pd.isna(launch["never"])
    assert launch["first_day"] == demand.index[0]

    active = sp.active_mask(demand)
    assert active["late"].tolist() == [False, False, True, True, True]
    assert not active["never"].any()
    assert active["first_day"].all()

    summary = sp.launch_summary(demand, min_history_days=1)
    assert summary["history_days"].tolist() == [3, 0, 5]
    assert summary["late_launch"].tolist() == [True, False, False]


def test_zero_share_ignores_days_before_launch():
    demand = frame(
        {
            "late_but_steady": [0] * 10 + [4] * 10,
            "every_other_day": [1, 0] * 10,
            "never": [0] * 20,
        }
    )
    share = sp.zero_share(demand)
    assert share["late_but_steady"] == 0.0  # not 0.5
    assert share["every_other_day"] == 0.5
    assert np.isnan(share["never"])


def test_aggregate_time_sums_blocks_and_drops_the_partial_one():
    demand = frame({"a": np.arange(10.0), "b": [1.0, np.nan] * 5})
    weekly = aggregate_time(demand[["a"]], 4)
    assert weekly["a"].tolist() == [6.0, 22.0]  # rows 8 and 9 are dropped
    assert weekly.index.tolist() == [demand.index[0], demand.index[4]]
    assert aggregate_time(demand, 4, how="mean")["b"].tolist() == [1.0, 1.0]
    assert aggregate_time(demand["a"], 5).tolist() == [10.0, 35.0]


def test_group_sum_adds_columns_with_the_same_label():
    demand = frame({"a": [1, 2], "b": [10, 20], "c": [100, 200]})
    grouped = group_sum(demand, ["x", "y", "x"])
    assert grouped["x"].tolist() == [101.0, 202.0]
    assert grouped["y"].tolist() == [10.0, 20.0]


def test_four_constructed_series_land_in_the_four_classes():
    n = 63
    every_third = np.arange(n) % 3 == 0
    alternating = np.where(np.arange(n) % 2 == 0, 1.0, 20.0)
    sparse_sizes = np.zeros(n)
    sparse_sizes[every_third] = np.where(np.arange(every_third.sum()) % 2 == 0, 1.0, 20.0)
    one_sale = np.zeros(n)
    one_sale[5] = 3
    demand = frame(
        {
            "smooth": np.full(n, 5.0),
            "intermittent": np.where(every_third, 5.0, 0.0),
            "erratic": alternating,
            "lumpy": sparse_sizes,
            "one_sale": one_sale,
        }
    )
    classes = sp.demand_classes(demand)
    assert classes["pattern"].to_dict() == {
        "smooth": "smooth",
        "intermittent": "intermittent",
        "erratic": "erratic",
        "lumpy": "lumpy",
        "one_sale": "too_sparse",
    }
    assert classes.loc["intermittent", "adi"] == pytest.approx(3.0)
    assert classes.loc["smooth", "cv2"] == pytest.approx(0.0)
    sizes = alternating
    assert classes.loc["erratic", "cv2"] == pytest.approx(sizes.var() / sizes.mean() ** 2)
    assert classes.loc["erratic", "adi"] == pytest.approx(1.0)

    # Weekly totals of an every-third-day seller have a sale in every week.
    weekly = sp.demand_classes(demand, period=7)
    assert weekly.loc["intermittent", "adi"] == pytest.approx(1.0)
    assert weekly.loc["intermittent", "pattern"] == "smooth"


def test_price_coverage_reports_gaps_and_unpriced_sales():
    demand = frame({"covered": [0, 2, 1, 0, 3], "gap": [1, 2, 0, 4, 0]})
    prices = frame({"covered": [5, 5, 5, 5, 5], "gap": [np.nan, np.nan, 2, 2, 2]})
    coverage = sp.price_coverage(prices, demand)
    assert coverage.loc["covered", "priced_share"] == 1.0
    assert coverage.loc["covered", "priced_days_before_launch"] == 1
    assert coverage.loc["gap", "priced_share"] == pytest.approx(3 / 5)
    assert coverage.loc["gap", "units_sold_without_price"] == 3.0


def test_concentration_shares_sum_to_one_and_abc_follows_the_cutoffs():
    demand = frame({"big": [85.0], "mid": [10.0], "small": [5.0]})
    prices = frame({"big": [1.0], "mid": [1.0], "small": [1.0]})
    table = sp.concentration(demand, prices)
    assert table.index.tolist() == ["big", "mid", "small"]
    assert table["share"].sum() == pytest.approx(1.0)
    assert table["cum_share"].iloc[-1] == pytest.approx(1.0)
    assert table["abc"].tolist() == ["A", "B", "C"]
    # Without prices the ranking uses units.
    assert sp.concentration(demand)["units"].tolist() == [85.0, 10.0, 5.0]


def count_data(seed: int = 0, n: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    poisson = rng.poisson(4.0, size=n)
    negbin = rng.negative_binomial(1.0, 1.0 / (1.0 + 4.0), size=n)  # size 1, mean 4
    poisson[0] = negbin[0] = 4  # both series start with a sale
    return frame({"poisson": poisson, "negbin": negbin})


def test_count_fit_tells_poisson_from_negative_binomial():
    demand = count_data()
    spread = sp.dispersion(demand)
    assert spread.loc["poisson", "vmr"] == pytest.approx(1.0, abs=0.1)
    assert spread.loc["negbin", "vmr"] == pytest.approx(5.0, rel=0.15)

    fits = sp.count_fit(demand)
    assert fits["best"].to_dict() == {"poisson": "poisson", "negbin": "negbin"}
    assert fits.loc["negbin", "nb_size"] == pytest.approx(1.0, rel=0.15)
    assert fits.loc["negbin", "mean"] == pytest.approx(4.0, rel=0.1)


def test_poisson_quantiles_undercover_overdispersed_demand():
    demand = count_data(seed=1)
    cover = sp.tail_coverage(demand, sp.count_fit(demand), horizon=3, taus=(0.95,))
    assert cover.loc["poisson", "poisson_0.95"] >= 0.94
    assert cover.loc["negbin", "poisson_0.95"] < 0.85
    assert cover.loc["negbin", "negbin_0.95"] >= 0.93


def test_daily_quantiles_add_up_to_more_than_the_quantile_of_the_total():
    demand = count_data(seed=2)
    result = sp.quantile_additivity(demand, horizon=3, tau=0.95)
    assert (result["ratio"] > 1.0).all()
    x = demand["poisson"].to_numpy()
    assert result.loc["poisson", "sum_of_daily"] == pytest.approx(3 * np.quantile(x, 0.95))


def test_an_inserted_stockout_is_flagged_and_ordinary_zeros_are_not():
    rng = np.random.default_rng(3)
    n = 400
    fast = rng.poisson(5.0, size=n).astype(float)
    fast[0] = 5
    fast[100:130] = 0  # a 30-day gap in a fast seller
    slow = (rng.random(n) < 0.3).astype(float)  # sells on 30% of days, no gaps planted
    slow[0] = 1
    ends_dead = rng.poisson(5.0, size=n).astype(float)
    ends_dead[0] = 5
    ends_dead[-40:] = 0  # delisted
    demand = frame({"fast": fast, "slow": slow, "ends_dead": ends_dead})

    summary, runs = sp.zero_runs(demand)
    assert summary.loc["slow", "n_runs"] == 0
    assert summary.loc["fast", "n_runs"] == 1
    assert summary.loc["fast", "flagged_days"] == 30
    assert summary.loc["fast", "flagged_share"] == pytest.approx(30 / n)

    fast_run = runs[runs["series_id"] == "fast"].iloc[0]
    assert fast_run["start"] == demand.index[100]
    assert fast_run["length"] == 30
    assert not fast_run["open_ended"]
    assert runs.loc[runs["series_id"] == "ends_dead", "open_ended"].tolist() == [True]


def test_summary_table_has_one_row_per_series(tmp_path):
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=12, n_days=140, seed=1)
    subset = data.load_m5(raw)
    table = sp.summarize_series(subset)

    assert table.index.equals(subset.demand.columns)
    assert table["zero_share"].between(0, 1).all()
    assert table["priced_share"].between(0, 1).all()
    assert set(table["pattern"]) <= set(sp.PATTERNS)
    assert set(table["abc"]) <= {"A", "B", "C"}
    assert table["units"].sum() == pytest.approx(subset.demand.to_numpy().sum())


def test_permute_active_keeps_the_values_and_the_leading_zeros():
    demand = frame({"late": [0, 0, 0] + list(range(1, 30)), "full": list(range(1, 33))})
    shuffled = permute_active(demand, seed=0)
    assert shuffled["late"].iloc[:3].tolist() == [0.0, 0.0, 0.0]
    assert sorted(shuffled["late"].iloc[3:]) == sorted(demand["late"].iloc[3:])
    assert sorted(shuffled["full"]) == sorted(demand["full"])
    assert shuffled["full"].tolist() != demand["full"].tolist()
    assert demand["full"].tolist() == list(range(1, 33))  # the input is not modified

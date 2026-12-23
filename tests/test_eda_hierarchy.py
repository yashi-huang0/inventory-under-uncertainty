import numpy as np
import pandas as pd
import pytest

from invopt import data, eda
from invopt.eda import hierarchy as hi


def daily_index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2011-01-29", periods=n, name="date")


def item_table(series: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Items table from (item_id, dept_id, store_id) triples."""
    table = pd.DataFrame(series, columns=["item_id", "dept_id", "store_id"])
    table["cat_id"] = table["dept_id"].str.split("_").str[0]
    table["state_id"] = table["store_id"].str.split("_").str[0]
    table.index = pd.Index(table["item_id"] + "_" + table["store_id"], name="series_id")
    return table


@pytest.fixture(scope="module")
def two_states(tmp_path_factory):
    raw = tmp_path_factory.mktemp("m5")
    data.make_synthetic_m5(
        raw, n_items=6, n_days=140, store_ids=("CA_1", "TX_1"), dept_ids=("FOODS_1", "FOODS_2")
    )
    return data.load_m5(raw, store_id=None, cat_id=None)


def test_every_level_adds_up_to_the_grand_total(two_states):
    demand, items = two_states.demand, two_states.items
    grand = demand.sum(axis=1).to_numpy()
    for keys in hi.LEVELS.values():
        totals = hi.aggregate_level(demand, items, keys)
        assert totals.sum(axis=1).to_numpy() == pytest.approx(grand)
    assert hi.aggregate_level(demand, items, ()).columns.tolist() == ["total"]
    assert hi.aggregate_level(demand, items, ("store_id",)).shape[1] == 2
    assert hi.aggregate_level(demand, items, ("item_id",)).shape[1] == items["item_id"].nunique()
    assert hi.aggregate_level(demand, items, ("item_id", "store_id")).shape[1] == demand.shape[1]


def test_level_summary_counts_series_and_gets_smoother_with_aggregation(two_states):
    summary = hi.level_summary(two_states.demand, two_states.items)
    assert summary.index.tolist() == list(range(1, 13))
    assert summary.loc[1, "n_series"] == 1
    assert summary.loc[2, "n_series"] == 2
    assert summary.loc[9, "n_series"] == 4  # two stores x two departments
    assert summary.loc[12, "n_series"] == two_states.demand.shape[1]
    assert summary.loc[1, "defined_by"] == "total"
    assert summary.loc[9, "defined_by"] == "store x dept"
    assert summary.loc[1, "zero_share"] <= summary.loc[12, "zero_share"]
    assert summary.loc[1, "weekly_cv"] < summary.loc[12, "weekly_cv"]
    shares = summary[["smooth", "erratic", "intermittent", "lumpy"]].sum(axis=1)
    assert (shares <= 1.0 + 1e-9).all() and shares.loc[1] == pytest.approx(1.0)


def test_weekly_log_changes_are_differences_of_log_weekly_totals():
    totals = pd.DataFrame({"a": np.r_[np.full(7, 1.0), np.full(7, 2.0), np.zeros(7)]})
    totals.index = daily_index(21)
    changes = hi.weekly_log_changes(totals)
    assert changes["a"].iloc[0] == pytest.approx(np.log(2.0))
    assert np.isnan(changes["a"].iloc[1])  # a week without sales has no log


def test_residual_correlation_finds_the_pair_that_shares_more_than_the_trend():
    rng = np.random.default_rng(0)
    weeks, n = 260, 6
    common = np.cumsum(rng.normal(0.01, 0.05, size=weeks))  # trend every group shares
    extra = rng.normal(0, 0.08, size=weeks)  # a shock only the first two groups share
    logs = common[:, None] + rng.normal(0, 0.03, size=(weeks, n))
    logs[:, :2] += extra[:, None]
    totals = pd.DataFrame(np.repeat(1000 * np.exp(logs), 7, axis=0), index=daily_index(weeks * 7))
    totals.columns = list("abcdef")

    views = hi.comovement(totals)
    off_diagonal = ~np.eye(n, dtype=bool)
    assert views["levels"].to_numpy()[off_diagonal].min() > 0.9  # the trend dominates
    assert views["residual"].loc["a", "b"] > 0.6
    others = views["residual"].loc[list("cdef"), list("cdef")].to_numpy()
    assert others[~np.eye(4, dtype=bool)].max() < 0.3
    assert set(views) == {"levels", "changes", "residual"}

    labels = ["x", "x", "y", "y", "z", "z"]
    split = eda.within_across(views["residual"], labels)
    assert split["n_within"] == 3 and split["n_across"] == 12
    assert split["within"] > split["across"]


def test_within_across_on_a_hand_built_matrix():
    corr = pd.DataFrame([[1.0, 0.8, 0.1], [0.8, 1.0, 0.3], [0.1, 0.3, 1.0]])
    split = eda.within_across(corr, ["CA", "CA", "TX"])
    assert split["within"] == pytest.approx(0.8)
    assert split["across"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        eda.within_across(corr, ["CA", "TX"])


def test_lagged_correlation_peaks_where_one_series_follows_the_other():
    rng = np.random.default_rng(1)
    a = rng.normal(size=300)
    frame = pd.DataFrame({"a": a, "b": np.roll(a, 2)})  # b repeats a two periods later
    lagged = hi.lagged_correlation(frame.iloc[5:], max_lag=3)
    assert lagged.index.tolist() == [-3, -2, -1, 0, 1, 2, 3]
    assert lagged["a | b"].idxmax() == 2
    assert lagged.loc[2, "a | b"] > 0.99
    assert abs(lagged.loc[0, "a | b"]) < 0.2


def test_same_item_correlation_separates_item_effects_from_department_effects():
    rng = np.random.default_rng(2)
    weeks, n_items = 120, 8
    stores, depts = ["CA_1", "CA_2", "TX_1"], ["FOODS_1", "FOODS_2"]
    triples = [(f"item_{i}", depts[i % 2], s) for s in stores for i in range(n_items)]
    items = item_table(triples)
    index = daily_index(weeks * 7)

    def build(item_shock_scale: float) -> pd.DataFrame:
        dept_factor = {d: rng.normal(0, 4, size=weeks) for d in depts}
        item_shock = {f"item_{i}": rng.normal(0, 4, size=weeks) for i in range(n_items)}
        columns = {}
        for item_id, dept_id, store_id in triples:
            weekly = (
                60
                + dept_factor[dept_id]
                + item_shock_scale * item_shock[item_id]
                + rng.normal(0, 2, size=weeks)
            )
            columns[f"{item_id}_{store_id}"] = np.repeat(np.clip(weekly, 1, None) / 7, 7)
        return pd.DataFrame(columns, index=index)

    # The same item shares its own shock across stores, on top of the department factor.
    pairs, per_item = hi.same_item_correlation(build(1.0), items)
    assert len(pairs) == 3 and pairs["n_items"].eq(n_items).all()
    assert pairs.set_index(["store_a", "store_b"]).loc[("CA_1", "CA_2"), "same_state"]
    assert pairs["same_state"].sum() == 1
    assert pairs["adjusted"].min() > 0.4
    assert per_item.shape[0] == n_items and per_item["dept_id"].isin(depts).all()

    mismatched, _ = hi.same_item_correlation(build(1.0), items, mismatch_seed=0)
    assert mismatched["adjusted"].max() < 0.25  # a different item shares no item shock

    # With only a department factor, raw correlation is high and the adjusted one is not.
    only_dept, _ = hi.same_item_correlation(build(0.0), items)
    assert only_dept["raw"].min() > 0.5
    assert only_dept["adjusted"].abs().max() < 0.25


def test_same_item_correlation_needs_enough_shared_history():
    items = item_table([("item_0", "FOODS_1", "CA_1"), ("item_0", "FOODS_1", "TX_1")])
    rng = np.random.default_rng(3)
    demand = pd.DataFrame(
        rng.poisson(5, size=(140, 2)).astype(float), index=daily_index(140), columns=items.index
    )
    pairs, _ = hi.same_item_correlation(demand, items, min_periods=52)
    assert pairs["n_items"].iloc[0] == 0 and np.isnan(pairs["raw"].iloc[0])


def test_price_dispersion_counts_weeks_with_one_price_everywhere():
    items = item_table(
        [
            ("same", "FOODS_1", "CA_1"),
            ("same", "FOODS_1", "TX_1"),
            ("differs", "FOODS_1", "CA_1"),
            ("differs", "FOODS_1", "TX_1"),
            ("alone", "FOODS_1", "CA_1"),
        ]
    )
    weeks = 10
    texas = np.where(np.arange(weeks) < 5, 2.0, 2.5)  # equal for five weeks, then 25% dearer
    weekly = pd.DataFrame(
        {
            "same_CA_1": np.full(weeks, 3.0),
            "same_TX_1": np.full(weeks, 3.0),
            "differs_CA_1": np.full(weeks, 2.0),
            "differs_TX_1": texas,
            "alone_CA_1": np.full(weeks, 1.0),
        }
    )
    prices = pd.DataFrame(np.repeat(weekly.to_numpy(), 7, axis=0), columns=weekly.columns)
    prices.index = daily_index(weeks * 7)
    prices.iloc[:14, 0] = np.nan  # not yet listed in one store for two weeks

    per_item, agreement = hi.price_dispersion(prices, items)
    assert per_item.loc["same", "n_periods"] == 8
    assert per_item.loc["same", "share_identical"] == pytest.approx(1.0)
    assert per_item.loc["differs", "share_identical"] == pytest.approx(0.5)
    assert per_item.loc["differs", "mean_range"] == pytest.approx(0.125)
    assert per_item.loc["alone", "n_periods"] == 0
    assert np.isnan(per_item.loc["alone", "share_identical"])
    assert agreement.loc["CA_1", "TX_1"] == pytest.approx(13 / 18)
    assert agreement.loc["TX_1", "CA_1"] == agreement.loc["CA_1", "TX_1"]


def test_snap_by_state_uses_each_states_own_snap_days():
    items = item_table(
        [("a", "FOODS_1", "CA_1"), ("b", "HOBBIES_1", "CA_1"), ("a", "FOODS_1", "TX_1")]
    )
    index = daily_index(364)
    calendar = pd.DataFrame(
        {"snap_CA": (index.day <= 10).astype(int), "snap_TX": (index.day > 20).astype(int)},
        index=index,
    )
    demand = pd.DataFrame(10.0, index=index, columns=items.index)
    demand["a_CA_1"] *= np.where(calendar["snap_CA"] == 1, 2.0, 1.0)
    demand["a_TX_1"] *= np.where(calendar["snap_TX"] == 1, 1.5, 1.0)

    uplift = hi.snap_by_state(demand, items, calendar)
    assert uplift.loc["CA", "FOODS"] == pytest.approx(2.0)
    assert uplift.loc["CA", "HOBBIES"] == pytest.approx(1.0)
    assert uplift.loc["TX", "FOODS"] == pytest.approx(1.5)
    assert np.isnan(uplift.loc["TX", "HOBBIES"])  # Texas has no hobbies series here

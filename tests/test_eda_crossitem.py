import numpy as np
import pandas as pd
import pytest

from invopt.eda import crossitem as ci


def weekly_index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2013-01-05", periods=n, freq="7D", name="date")


def planted_panel(seed: int = 0, weeks: int = 156, n_items: int = 24):
    """Weekly sales with a shared trend and season, and one pair of substitutes.

    Items 0 and 1 trade sales: whatever one gains in a week the other loses.
    """
    rng = np.random.default_rng(seed)
    index = weekly_index(weeks)
    season = 0.2 * np.sin(2 * np.pi * index.day_of_year.to_numpy() / 365.25)
    trend = np.linspace(0.0, 0.3, weeks)
    group_shock = rng.normal(0, 0.1, size=weeks)
    logs = (
        np.log(200.0)
        + (season + trend + group_shock)[:, None]
        + rng.normal(0, 0.08, size=(weeks, n_items))
    )
    switch = rng.normal(0, 0.25, size=weeks)
    logs[:, 0] += switch
    logs[:, 1] -= switch
    columns = [f"item_{i:02d}" for i in range(n_items)]
    return pd.DataFrame(np.exp(logs), index=index, columns=columns)


def test_weekly_panel_keeps_regular_sellers_with_full_history():
    days = 7 * 60
    index = pd.date_range("2011-01-29", periods=days, name="date")
    demand = pd.DataFrame(
        {
            "regular": np.full(days, 5.0),
            "slow": np.full(days, 0.5),
            "late": np.r_[np.zeros(7 * 30), np.full(days - 7 * 30, 5.0)],
            "gappy": np.where((np.arange(days) // 7) % 4 == 0, 0.0, 5.0),
        },
        index=index,
    )
    panel = ci.weekly_panel(demand, n_periods=40, min_mean=10.0, max_zero_share=0.05)
    assert panel.columns.tolist() == ["regular"]
    assert panel.shape[0] == 40 and panel["regular"].iloc[0] == 35.0
    # A window that starts after the late launch accepts that series.
    assert "late" in ci.weekly_panel(demand, n_periods=20).columns
    with pytest.raises(ValueError):
        ci.weekly_panel(demand, n_periods=500)


def test_residualize_removes_trend_season_and_the_group_factor():
    weekly = planted_panel()
    plain = ci.residualize(weekly)
    grouped = ci.residualize(weekly, groups=["g"] * weekly.shape[1])
    assert plain.shape == weekly.shape
    assert abs(plain.mean().mean()) < 1e-9
    trend = np.linspace(-1, 1, len(weekly))
    assert abs(np.corrcoef(trend, plain["item_05"])[0, 1]) < 1e-6

    def typical(frame: pd.DataFrame) -> float:
        corr = frame.iloc[:, 2:].corr().to_numpy()  # leave the planted pair out
        return float(np.median(corr[np.triu_indices_from(corr, k=1)]))

    assert typical(plain) > 0.3  # the group shock is still shared
    assert abs(typical(grouped)) < 0.1
    with pytest.raises(ValueError):
        ci.residualize(weekly, groups=["g"])
    with pytest.raises(ValueError):
        ci.residualize(weekly.iloc[:5])  # five weeks cannot carry trend and month terms


def test_the_planted_substitutes_are_the_most_negative_pair_and_survive_fdr():
    weekly = planted_panel()
    residuals = ci.residualize(weekly, groups=["g"] * weekly.shape[1])
    pairs, null = ci.pair_table(residuals, n_draws=20, seed=0)
    assert len(pairs) == 24 * 23 // 2
    assert (pairs.loc[0, "a"], pairs.loc[0, "b"]) == ("item_00", "item_01")
    assert pairs.loc[0, "corr"] < -0.8
    assert pairs["corr"].is_monotonic_increasing
    assert np.all(np.diff(null) >= 0) and null.size == 20 * len(pairs)

    found = pairs[ci.benjamini_hochberg(pairs["p_value"], q=0.1)]
    assert (found.iloc[0]["a"], found.iloc[0]["b"]) == ("item_00", "item_01")
    # Items 0 and 1 are in the group total of every other item, so a few weak links to them
    # can appear. Pairs that involve neither must not be selected.
    untouched = ~found["a"].isin(["item_00", "item_01"]) & ~found["b"].isin(["item_00", "item_01"])
    assert untouched.sum() <= 2


def test_independent_items_yield_almost_no_discoveries():
    rng = np.random.default_rng(5)
    residuals = pd.DataFrame(rng.normal(size=(156, 30)), index=weekly_index(156))
    pairs, _ = ci.pair_table(residuals, n_draws=20, seed=1)
    assert ci.benjamini_hochberg(pairs["p_value"], q=0.1).sum() <= 2
    assert pairs["p_value"].between(0, 1).all()
    with pytest.raises(ValueError):
        ci.pair_table(residuals.iloc[:6])


def test_benjamini_hochberg_on_a_worked_example():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216, np.nan])
    # With ten tests at q = 0.05 the cutoffs are 0.005, 0.010, 0.015, ...: two discoveries.
    assert ci.benjamini_hochberg(p, q=0.05).tolist() == [True, True] + [False] * 9
    # A later p-value under its cutoff rescues the earlier ones (step-up rule).
    assert ci.benjamini_hochberg([0.04, 0.02, 0.03], q=0.05).all()
    assert not ci.benjamini_hochberg([np.nan, np.nan]).any()


def test_factor_structure_separates_one_factor_from_none():
    rng = np.random.default_rng(2)
    index = weekly_index(120)
    factor = rng.normal(size=(120, 1))
    one_factor = pd.DataFrame(factor + 0.5 * rng.normal(size=(120, 40)), index=index)
    no_factor = pd.DataFrame(rng.normal(size=(120, 40)), index=index)

    with_factor = ci.factor_structure(one_factor, n_components=5)
    assert with_factor.index.tolist() == [1, 2, 3, 4, 5]
    assert with_factor.loc[1, "share"] > 0.7
    assert with_factor.loc[1, "share"] > 5 * with_factor.loc[1, "null_share"]
    assert with_factor["cumulative"].is_monotonic_increasing

    without = ci.factor_structure(no_factor, n_components=5)
    assert without.loc[1, "share"] < 1.5 * without.loc[1, "null_share"]


def test_pooling_ratio_between_independent_and_perfectly_correlated():
    rng = np.random.default_rng(3)
    independent = pd.DataFrame(rng.normal(size=(5000, 16)))
    ratio = ci.pooling_ratio(independent)
    assert ratio["if_independent"] == pytest.approx(0.25, abs=0.01)  # 1 / sqrt(16)
    assert ratio["actual"] == pytest.approx(ratio["if_independent"], abs=0.02)
    assert ratio["n_items"] == 16

    column = rng.normal(size=500)
    in_step = pd.DataFrame({i: (i + 1) * column for i in range(5)})
    assert ci.pooling_ratio(in_step)["actual"] == pytest.approx(1.0)
    offsetting = pd.DataFrame({"a": column, "b": -column})
    assert ci.pooling_ratio(offsetting)["actual"] == pytest.approx(0.0, abs=1e-9)


def test_recent_cut_flags_cover_the_weeks_after_a_cut_and_never_before():
    prices = pd.DataFrame(
        {
            "cut": np.r_[np.full(10, 10.0), np.full(20, 8.0)],
            "small": np.r_[np.full(10, 10.0), np.full(20, 9.8)],
            "rise": np.r_[np.full(10, 10.0), np.full(20, 12.0)],
            "late": np.r_[np.full(5, np.nan), np.full(10, 4.0), np.full(15, 3.0)],
        },
        index=weekly_index(30),
    )
    flags = ci.recent_cut_flags(prices, min_cut=0.05, n_periods=8)
    assert flags["cut"].to_numpy().nonzero()[0].tolist() == list(range(10, 18))
    assert not flags["small"].any() and not flags["rise"].any()
    assert flags["late"].to_numpy().nonzero()[0].tolist() == list(range(15, 23))

    changed = prices.copy()
    changed.iloc[12:] = 1.0  # rewriting the future must not change earlier flags
    pd.testing.assert_frame_equal(ci.recent_cut_flags(changed).iloc[:12], flags.iloc[:12])


def test_cross_price_effect_recovers_a_planted_substitute_and_complement():
    rng = np.random.default_rng(4)
    weeks = 156
    index = weekly_index(weeks)
    price_a = np.where((np.arange(weeks) // 13) % 2 == 0, 10.0, 8.0)  # a alternates 10 and 8
    prices = pd.DataFrame(
        {"a": price_a, "sub": np.full(weeks, 5.0), "comp": np.full(weeks, 5.0), "flat": 3.0},
        index=index,
    )
    noise = rng.normal(0, 0.02, size=(weeks, 3))
    weekly = pd.DataFrame(
        {
            "a": 500.0 * (price_a / 10.0) ** -2.0,
            "sub": 400.0 * (price_a / 10.0) ** 0.8 * np.exp(noise[:, 0]),  # loses when a is cheap
            "comp": 400.0 * (price_a / 10.0) ** -0.5 * np.exp(noise[:, 1]),  # gains with a
            "flat": 300.0 * np.exp(noise[:, 2]),
        },
        index=index,
    )
    effects = ci.cross_price_effect(
        weekly, prices, [("a", "sub"), ("a", "comp"), ("a", "flat"), ("flat", "sub")]
    ).set_index(["a", "b"])
    assert effects.loc[("a", "sub"), "cross_elasticity"] == pytest.approx(0.8, abs=0.05)
    assert effects.loc[("a", "comp"), "cross_elasticity"] == pytest.approx(-0.5, abs=0.05)
    assert abs(effects.loc[("a", "flat"), "t"]) < 3
    assert effects.loc[("a", "sub"), "t"] > 10
    assert effects.loc[("a", "sub"), "a_price_changes"] == 11
    assert np.isnan(effects.loc[("flat", "sub"), "cross_elasticity"])  # the price never moved


def test_competing_cut_effect_recovers_planted_own_and_cannibalisation_effects():
    rng = np.random.default_rng(6)
    weeks, n_items = 156, 40
    index = weekly_index(weeks)
    groups = np.repeat(["g1", "g2"], n_items // 2)
    cut_start = rng.random((weeks, n_items)) < 0.03
    flags = np.zeros((weeks, n_items), dtype=bool)
    for lag in range(4):
        flags[lag:] |= cut_start[: weeks - lag]
    flags = pd.DataFrame(flags, index=index, columns=[f"i{j}" for j in range(n_items)])

    own = flags.to_numpy(dtype=float)
    share = np.zeros_like(own)
    for group in ("g1", "g2"):
        members = np.flatnonzero(groups == group)
        share[:, members] = (own[:, members].sum(axis=1, keepdims=True) - own[:, members]) / (
            len(members) - 1
        )
    base = rng.uniform(4.0, 6.0, size=n_items)
    logs = base + 0.4 * own - 1.5 * share + rng.normal(0, 0.05, size=(weeks, n_items))
    weekly = pd.DataFrame(np.expm1(logs), index=index, columns=flags.columns)

    effect = ci.competing_cut_effect(weekly, flags, groups)
    assert effect.loc["own_cut", "coef"] == pytest.approx(0.4, abs=0.02)
    assert effect.loc["competing_share", "coef"] == pytest.approx(-1.5, abs=0.15)
    assert effect.loc["competing_share", "t"] < -5
    assert effect.attrs["n_obs"] == weeks * n_items

    no_effect = pd.DataFrame(
        np.expm1(base + rng.normal(0, 0.05, size=(weeks, n_items))),
        index=index,
        columns=flags.columns,
    )
    assert abs(ci.competing_cut_effect(no_effect, flags, groups).loc["competing_share", "t"]) < 3
    with pytest.raises(ValueError):
        ci.competing_cut_effect(weekly, flags, groups[:5])


def test_clustering_recovers_two_planted_blocks():
    rng = np.random.default_rng(7)
    factors = rng.normal(size=(200, 2))
    block = np.repeat([0, 1], 10)
    frame = pd.DataFrame(factors[:, block] + 0.6 * rng.normal(size=(200, 20)))
    labels = ci.cluster_items(frame.corr(), n_clusters=2)
    assert labels.nunique() == 2
    assert ci.adjusted_rand(labels, block) == pytest.approx(1.0)


def test_adjusted_rand_is_one_for_a_relabelling_and_near_zero_for_noise():
    rng = np.random.default_rng(8)
    first = rng.integers(0, 4, size=2000)
    assert ci.adjusted_rand(first, (first + 1) % 4) == pytest.approx(1.0)
    assert abs(ci.adjusted_rand(first, rng.integers(0, 4, size=2000))) < 0.02
    assert ci.adjusted_rand([0, 0, 1, 1], [0, 0, 1, 2]) == pytest.approx(4 / 7)


def test_pair_replication_tells_shared_structure_from_noise():
    rng = np.random.default_rng(9)
    items = [f"item_{i}" for i in range(15)]
    loadings = rng.normal(size=(3, 15))  # the pair structure the products share

    def store_corr(names, seed, shared=True):
        draw = np.random.default_rng(seed)
        columns = [items.index(name) for name in names]
        load = loadings[:, columns] if shared else draw.normal(size=(3, len(names)))
        sales = draw.normal(size=(300, 3)) @ load + draw.normal(size=(300, len(names)))
        return pd.DataFrame(sales, columns=names).corr()

    corrs = {
        "CA_1": store_corr(items, 1),
        "TX_1": store_corr(items[2:], 2),  # carries 13 of the 15 items
        "noise": store_corr(items, 3, shared=False),
    }
    agreement = ci.pair_replication(corrs)
    assert agreement.loc["CA_1", "TX_1"] > 0.8
    assert abs(agreement.loc["CA_1", "noise"]) < 0.3
    assert agreement.loc["TX_1", "CA_1"] == agreement.loc["CA_1", "TX_1"]

    table = ci.pairs_across_stores(corrs, [("item_2", "item_3"), ("item_0", "item_3")])
    assert table.loc[("item_2", "item_3"), "TX_1"] == corrs["TX_1"].at["item_2", "item_3"]
    assert np.isnan(table.loc[("item_0", "item_3"), "TX_1"])  # item_0 is not sold there


def test_pair_features_count_shared_empty_weeks_and_spot_equal_prices():
    index = weekly_index(8)
    weekly = pd.DataFrame(
        {
            "a": [5, 0, 4, 0, 6, 5, 0, 3],
            "b": [7, 0, 6, 2, 0, 8, 0, 9],
            "c": [1, 2, 0, 3, 4, 5, 6, 7],
        },
        index=index,
        dtype=float,
    )
    prices = pd.DataFrame(
        {"a": [np.nan] + [2.5] * 7, "b": [2.5] * 8, "c": [2.5] * 4 + [3.0] * 4}, index=index
    )
    features = ci.pair_features(weekly, prices, [("a", "b"), ("a", "c"), ("b", "c")])
    features = features.set_index(["a", "b"])
    assert features.loc[("a", "b"), "shared_zero_periods"] == 2
    assert features.loc[("a", "c"), "shared_zero_periods"] == 0
    assert features.loc[("a", "b"), "same_price"]  # the week without a price is skipped
    assert not features.loc[("b", "c"), "same_price"]

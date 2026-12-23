from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from invopt import cli, compare, constrained, data, frontier
from invopt.backtest import CellSums

REPO_ROOT = Path(__file__).resolve().parents[1]
TAUS = (0.7, 0.8, 0.9, 0.95)
MISS = (0.20, 0.12, 0.06, 0.02)  # share of demand lost at each level: fill 0.80 to 0.98
COVER = (1.0, 2.0, 3.5, 6.0)  # days of supply at each level
PRICE = 2.0
N_BLOCKS, N_ITEMS = 8, 24


def make_cells(seed: int = 0) -> CellSums:
    """Five methods with known relations, in totals where every ratio is the same in every cell.

    ``tsb_negbin`` loses ``MISS`` of demand and holds ``COVER`` days of supply at the four
    levels. ``glm_negbin`` is a copy of it. ``lgbm_negbin`` holds 0.8 times the stock for the
    same sales and has 0.9 times the pinball loss. ``ma_cover``, an ordering rule, holds 1.5
    times the stock. ``ma_poisson`` sells less: its fill rate runs from 0.70 to 0.90.
    """
    rng = np.random.default_rng(seed)
    shape = (N_BLOCKS, N_ITEMS)
    demand = 7.0 * rng.gamma(2.0, 1.0, N_ITEMS)[None, :] * rng.uniform(0.7, 1.3, N_BLOCKS)[:, None]
    shared = {"scored": np.full(shape, 7.0), "measured": np.full(shape, 7.0), "demand": demand}
    on_hand = np.stack([cover * demand for cover in COVER])
    base = {
        "pinball": np.stack([demand * rng.uniform(0.5, 1.5, shape) for _ in TAUS]),
        "covered": np.stack([np.full(shape, 7.0 * tau) for tau in TAUS]),
        "holding_value": PRICE * on_hand,
        "lost_value": np.stack([PRICE * miss * demand for miss in MISS]),
        "sales": np.stack([(1.0 - miss) * demand for miss in MISS]),
        "on_hand": on_hand,
        "stockout_days": np.stack([np.full(shape, 7.0 * miss) for miss in MISS]),
    }
    methods = {
        "tsb_negbin": base,
        "glm_negbin": {name: values.copy() for name, values in base.items()},
        "lgbm_negbin": {
            **base,
            "pinball": 0.9 * base["pinball"],
            "holding_value": 0.8 * base["holding_value"],
            "on_hand": 0.8 * base["on_hand"],
        },
        "ma_cover": {
            **base,
            "holding_value": 1.5 * base["holding_value"],
            "on_hand": 1.5 * base["on_hand"],
        },
        "ma_poisson": {
            **base,
            "sales": np.stack([share * demand for share in (0.70, 0.78, 0.85, 0.90)]),
        },
    }
    return CellSums(TAUS, 7, shared, methods)


@pytest.fixture(scope="module")
def cells() -> CellSums:
    return make_cells()


@pytest.fixture(scope="module")
def replicates(cells) -> compare.Replicates:
    return frontier.resample(cells, n_boot=300, seed=0)


def value_per_day(cells: CellSums) -> float:
    """Sales value asked for on an average day: the unit the costs below are counted in."""
    return PRICE * cells.shared["demand"].sum() / (7.0 * N_BLOCKS)


def test_stock_and_lost_sales_are_valued_per_day(cells, replicates):
    unit = value_per_day(cells)
    np.testing.assert_allclose(
        replicates.point["tsb_negbin"]["stock_value"], unit * np.array(COVER)
    )
    np.testing.assert_allclose(replicates.point["tsb_negbin"]["lost_value"], unit * np.array(MISS))
    np.testing.assert_allclose(replicates.point["tsb_negbin"]["days_of_supply"], COVER)
    np.testing.assert_allclose(
        replicates.point["tsb_negbin"]["stockout_free_days"], 1.0 - np.array(MISS)
    )
    assert replicates.draws["tsb_negbin"]["stock_value"].shape == (300, len(TAUS))
    # Every replicate has the same ratios, since they are the same in every cell.
    fill = np.tile(1.0 - np.array(MISS), (300, 1))
    np.testing.assert_allclose(replicates.draws["tsb_negbin"]["fill_rate"], fill)
    np.testing.assert_allclose(
        replicates.draws["tsb_negbin"]["days_of_supply"], np.tile(COVER, (300, 1))
    )
    # The stock of a replicate moves with the items and weeks drawn.
    assert replicates.draws["tsb_negbin"]["stock_value"][:, 0].std() > 0
    # The same replicates as `invopt compare` draws, with both cost rates at one.
    plain = compare.resample(cells, 1.0, 1.0, n_boot=300, seed=0)
    np.testing.assert_allclose(
        plain.draws["lgbm_negbin"]["pinball_loss"], replicates.draws["lgbm_negbin"]["pinball_loss"]
    )
    np.testing.assert_allclose(
        plain.point["ma_cover"]["holding_cost"] / (7.0 * N_BLOCKS),
        replicates.point["ma_cover"]["stock_value"],
    )


def test_select_items_keeps_the_totals_of_those_items(cells):
    keep = np.arange(N_ITEMS) < 5
    part = frontier.select_items(cells, keep)

    assert part.taus == cells.taus and part.block_days == 7
    assert part.shared["demand"].shape == (N_BLOCKS, 5)
    np.testing.assert_array_equal(part.shared["demand"], cells.shared["demand"][:, :5])
    np.testing.assert_array_equal(
        part.methods["lgbm_negbin"]["on_hand"], cells.methods["lgbm_negbin"]["on_hand"][:, :, :5]
    )
    with pytest.raises(ValueError, match="one flag per item"):
        frontier.select_items(cells, np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="at least one"):
        frontier.select_items(cells, np.zeros(N_ITEMS, dtype=bool))


def test_methods_are_read_at_the_same_fill_rate(cells, replicates):
    # A 91% fill rate lies halfway between the levels 0.8 (88%) and 0.9 (94%).
    table = frontier.read_at(replicates, 0.91, reference="tsb_negbin")
    unit = value_per_day(cells)

    assert table.index.tolist() == [
        "lgbm_negbin",
        "tsb_negbin",
        "glm_negbin",
        "ma_cover",
        "ma_poisson",
    ]
    own = table.loc["tsb_negbin"]
    assert own["level"] == pytest.approx(0.85)
    assert own["stock_value"] == pytest.approx(unit * 2.75)
    assert own["stock_value_lower"] < own["stock_value"] < own["stock_value_upper"]
    assert own["days_of_supply"] == pytest.approx(2.75)
    assert own["stockout_free_days"] == pytest.approx(0.91)
    assert own["reached"] == 1.0 and own["target"] == 0.91

    less = table.loc["lgbm_negbin"]
    assert less["stock_value"] == pytest.approx(0.8 * unit * 2.75)
    # The paired difference is the same in every replicate: an interval of no width.
    for name in ("stock_value_vs_reference", "stock_value_vs_reference_lower"):
        assert less[name] == pytest.approx(-20.0)
    assert less["stock_value_vs_best"] == pytest.approx(0.0)
    assert own["stock_value_vs_best"] == pytest.approx(25.0)
    assert table.loc["glm_negbin", "stock_value_vs_reference"] == pytest.approx(0.0)

    # A rule has stock at that fill rate and no nominal level.
    rule = table.loc["ma_cover"]
    assert np.isnan(rule["level"]) and rule["group"] == "rule"
    assert rule["stock_value_vs_reference"] == pytest.approx(50.0)

    # A sweep that ends at 90% has nothing at 91%: no value is extrapolated.
    short = table.loc["ma_poisson"]
    assert short["reached"] == 0.0
    assert short[["level", "stock_value", "days_of_supply", "stock_value_vs_best"]].isna().all()

    lower = frontier.read_at(replicates, 0.85)
    assert "stock_value_vs_reference" not in lower and lower["stock_value"].notna().all()
    with pytest.raises(ValueError, match="not among the methods"):
        frontier.read_at(replicates, 0.9, reference="croston_negbin")


def test_the_frontier_is_one_table_per_fill_rate(replicates):
    grid = [0.82, 0.86, 0.90, 0.94]
    table = frontier.curves(replicates, grid, reference="tsb_negbin")

    assert len(table) == 5 * len(grid) and set(table["target"]) == set(grid)
    own = table[table["method"] == "tsb_negbin"].sort_values("target")
    assert own["stock_value"].is_monotonic_increasing  # more service, more stock
    less = table[table["method"] == "lgbm_negbin"]
    np.testing.assert_allclose(less["stock_value_vs_reference"], -20.0)
    short = table[table["method"] == "ma_poisson"].set_index("target")["stock_value"]
    assert short.loc[[0.82, 0.86]].notna().all() and short.loc[[0.90, 0.94]].isna().all()


def test_pinball_loss_is_compared_with_the_reference(replicates):
    table = frontier.pinball_table(replicates, "tsb_negbin")

    assert "ma_cover" not in table.index  # a rule has no forecast
    assert table.loc["lgbm_negbin", "pinball"] == pytest.approx(
        0.9 * table.loc["tsb_negbin", "pinball"]
    )
    assert table.loc["lgbm_negbin", "pinball_vs_reference"] == pytest.approx(-10.0)
    assert table.loc["lgbm_negbin", "pinball_vs_reference_upper"] == pytest.approx(-10.0)
    assert (table["pinball_lower"] < table["pinball"]).all()
    assert "pinball_vs_reference" not in frontier.pinball_table(replicates)


def test_each_cost_ratio_takes_the_cheapest_level(cells, replicates):
    # Per unit of sales value a day, the cost at level k is COVER[k] + ratio * MISS[k]:
    #   ratio 4:   1.8   2.48  3.74  6.08   -> level 0.7, the edge of the sweep
    #   ratio 19:  4.8   4.28  4.64  6.38   -> level 0.8; the newsvendor level 0.95 costs 6.38
    #   ratio 40:  9.0   6.8   5.9   6.8    -> level 0.9
    #   ratio 300: 61    38    21.5  12     -> level 0.95, the edge again
    table = frontier.cost_sweep(replicates, replicates, [4, 19, 40, 300], reference="tsb_negbin")
    unit = value_per_day(cells)
    own = table[table["method"] == "tsb_negbin"].set_index("ratio")

    assert len(table) == 4 * 5
    assert own["level"].tolist() == [0.7, 0.8, 0.9, 0.95]
    assert own["at_edge"].tolist() == [True, False, False, True]
    np.testing.assert_allclose(own["cost"], unit * np.array([1.8, 4.28, 5.9, 12.0]))
    np.testing.assert_allclose(own["fill_rate"], [0.80, 0.88, 0.94, 0.98])
    np.testing.assert_allclose(own["critical_ratio"], [0.8, 0.95, 40 / 41, 300 / 301])
    np.testing.assert_allclose(own["hindsight_gap"], 0.0, atol=1e-9)  # chosen where it is scored
    assert (own["cost_lower"] < own["cost"]).all() and (own["cost"] < own["cost_upper"]).all()
    # The newsvendor rule names a level of the sweep at the ratios 4 and 19 only.
    assert own.loc[4, "newsvendor_gap"] == pytest.approx(100 * (2.48 / 1.8 - 1))
    assert own.loc[19, "newsvendor_gap"] == pytest.approx(100 * (6.38 / 4.28 - 1))
    assert own.loc[19, "newsvendor_gap_lower"] == pytest.approx(100 * (6.38 / 4.28 - 1))
    assert own.loc[[40, 300], "newsvendor_gap"].isna().all()

    # With 0.8 times the stock: 4.6, 3.88, 3.94, 5.18 at a ratio of 19.
    less = table[table["method"] == "lgbm_negbin"].set_index("ratio")
    assert less.loc[19, "level"] == 0.8
    assert less.loc[19, "cost_vs_reference"] == pytest.approx(100 * (3.88 / 4.28 - 1))
    assert less.loc[19, "cost_vs_best"] == pytest.approx(0.0)
    assert own.loc[19, "cost_vs_best"] == pytest.approx(100 * (4.28 / 3.88 - 1))
    rule = table[table["method"] == "ma_cover"].set_index("ratio")
    assert rule["level"].isna().all() and rule["newsvendor_gap"].isna().all()
    assert rule.loc[19, "setting"] == 1 and rule.loc[19, "cost_vs_reference"] > 0


def test_the_trade_off_gives_fill_rate_and_cost_at_every_level(cells, replicates):
    # Holding 0.01 and a lost margin of 0.19 of the price: the ratio of 19 of the test above.
    table = frontier.tradeoff(replicates, 0.01, 0.19)
    unit = value_per_day(cells)
    own = table[table["method"] == "tsb_negbin"].sort_values("setting")

    assert len(table) == 5 * 4
    assert own["level"].tolist() == list(TAUS)
    np.testing.assert_allclose(own["fill_rate"], [0.80, 0.88, 0.94, 0.98])
    np.testing.assert_allclose(own["cost"], 0.01 * unit * np.array([4.8, 4.28, 4.64, 6.38]))
    np.testing.assert_allclose(own["holding_cost"], 0.01 * unit * np.array(COVER))
    np.testing.assert_allclose(own["holding_cost"] + own["lost_cost"], own["cost"])
    assert own["cheapest"].tolist() == [False, True, False, False]
    assert own["chosen"].tolist() == own["cheapest"].tolist()  # chosen where it is scored
    assert (own["cost_lower"] < own["cost"]).all() and (own["cost"] < own["cost_upper"]).all()
    # Every cell loses the same share, so the fill rate does not vary over the replicates.
    np.testing.assert_allclose(own["fill_rate_lower"], own["fill_rate"])
    # The same sales with 0.8 times the stock: the curve lies below at every fill rate.
    less = table[table["method"] == "lgbm_negbin"].sort_values("setting")
    np.testing.assert_allclose(less["fill_rate"], own["fill_rate"])
    assert (less["cost"].to_numpy() < own["cost"].to_numpy()).all()
    rule = table[table["method"] == "ma_cover"]
    assert rule["level"].isna().all() and rule["setting"].tolist() == [0, 1, 2, 3]

    # Chosen on a part where three times as much is lost: the level 0.9, see the next test.
    worse = make_cells()
    for sums in worse.methods.values():
        sums["lost_value"] = 3.0 * sums["lost_value"]
    elsewhere = frontier.tradeoff(replicates, 0.01, 0.19, frontier.resample(worse, 50))
    own = elsewhere[elsewhere["method"] == "tsb_negbin"].sort_values("setting")
    assert own["chosen"].tolist() == [False, False, True, False]
    assert own["cheapest"].tolist() == [False, True, False, False]

    with pytest.raises(ValueError, match="positive"):
        frontier.tradeoff(replicates, 0.0, 0.19)
    other = frontier.resample(CellSums((0.5, 0.6, 0.7, 0.8), 7, cells.shared, cells.methods), 20)
    with pytest.raises(ValueError, match="same service levels"):
        frontier.tradeoff(replicates, 0.01, 0.19, other)


def test_a_level_chosen_on_another_part_can_cost_more(cells, replicates):
    # On the part where the level is chosen, three times as much is lost: at a ratio of 19
    # the costs there are 12.4, 8.84, 6.92, 7.14, so the level 0.9 is taken. Paid for on the
    # other part that is 4.64, against 4.28 for the level that was cheapest there.
    worse = make_cells()
    for sums in worse.methods.values():
        sums["lost_value"] = 3.0 * sums["lost_value"]
    choose = frontier.resample(worse, n_boot=300, seed=0)
    table = frontier.cost_sweep(choose, replicates, [19], reference="tsb_negbin")
    own = table.set_index("method").loc["tsb_negbin"]

    assert own["level"] == 0.9
    assert own["cost"] == pytest.approx(value_per_day(cells) * 4.64)
    assert own["hindsight_gap"] == pytest.approx(100 * (4.64 / 4.28 - 1))

    with pytest.raises(ValueError, match="not among the methods"):
        frontier.cost_sweep(replicates, replicates, [19], reference="croston_negbin")
    with pytest.raises(ValueError, match="positive"):
        frontier.cost_sweep(replicates, replicates, [0])
    other = frontier.resample(CellSums((0.5, 0.6, 0.7, 0.8), 7, cells.shared, cells.methods), 20)
    with pytest.raises(ValueError, match="same service levels"):
        frontier.cost_sweep(other, replicates, [19])


def test_a_level_fixed_on_one_part_is_scored_on_another(cells, replicates):
    # Chosen where it is scored. The reference reaches 80%, 88%, 94% and 98% at its four
    # levels, so a target of 90% takes the level 0.9 and one of 95% the level 0.95.
    rates = (0.01, 0.19)
    table = frontier.fixed_service(replicates, replicates, [0.90, 0.95], *rates, "tsb_negbin")
    assert len(table) == 2 * len(cells.methods)
    own = table[table["method"] == "tsb_negbin"].set_index("target")
    assert own["level"].to_dict() == {0.90: 0.9, 0.95: 0.95}
    assert own["chosen"].all() and not own["at_edge"].any()
    np.testing.assert_allclose(own["fill_rate_chosen"], [0.94, 0.98])
    np.testing.assert_allclose(own["fill_rate"], [0.94, 0.98])
    np.testing.assert_allclose(own["fill_rate_vs_target"], [4.0, 3.0])
    # Every replicate has the same fill rate, so the interval has no width.
    np.testing.assert_allclose(own["fill_rate_vs_target_lower"], [4.0, 3.0])
    np.testing.assert_allclose(own["fill_rate_vs_target_upper"], [4.0, 3.0])
    unit = value_per_day(cells)
    np.testing.assert_allclose(own["stock_value"], unit * np.array([3.5, 6.0]))
    np.testing.assert_allclose(own["days_of_supply"], [3.5, 6.0])
    np.testing.assert_allclose(
        own["cost"], unit * (0.01 * np.array([3.5, 6.0]) + 0.19 * np.array([0.06, 0.02]))
    )
    assert (own["cost_lower"] < own["cost"]).all() and (own["cost"] < own["cost_upper"]).all()
    # After the fact the sweep reaches 90% a third of the way from 0.8 to 0.9.
    assert own.loc[0.90, "level_needed"] == pytest.approx(0.8 + 0.1 / 3)
    assert own.loc[0.95, "level_needed"] == pytest.approx(0.9 + 0.05 / 4)

    # A method with the same sales and 0.8 times the stock, at the same levels.
    lighter = table[table["method"] == "lgbm_negbin"].set_index("target")
    np.testing.assert_allclose(lighter["fill_rate_vs_reference"], 0.0, atol=1e-12)
    np.testing.assert_allclose(lighter["stock_value_vs_reference"], -20.0)
    expected = (0.01 * 0.8 * 3.5 + 0.19 * 0.06) / (0.01 * 3.5 + 0.19 * 0.06)
    assert lighter.loc[0.90, "cost_vs_reference"] == pytest.approx(100 * (expected - 1))
    assert lighter.loc[0.90, "cost_vs_reference_lower"] == pytest.approx(100 * (expected - 1))
    # An ordering rule has a setting and no level.
    rule = table[table["method"] == "ma_cover"].set_index("target")
    assert rule["level"].isna().all() and rule["setting"].to_dict() == {0.90: 2, 0.95: 3}
    assert rule["level_needed"].isna().all()
    # A method that never reaches the target has no level, and nothing is put in its place.
    short = table[table["method"] == "ma_poisson"].set_index("target").loc[0.95]
    assert not short["chosen"] and short["setting"] == -1
    assert np.isnan(
        short[["level", "fill_rate", "fill_rate_vs_target", "stock_value", "cost"]].astype(float)
    ).all()
    assert np.isnan(short["stock_value_vs_reference"])


def test_a_level_fixed_on_an_easier_part_misses_the_target(cells, replicates):
    # On the part where the level is chosen half as much is lost: 90%, 94%, 97% and 99%.
    # A target of 92% takes the level 0.8 there. On the other part that level gives 88%.
    easier = make_cells()
    for sums in easier.methods.values():
        lost = sums["lost_value"] / PRICE
        sums["sales"] = sums["sales"] + 0.5 * lost
        sums["lost_value"] = 0.5 * sums["lost_value"]
    choose = frontier.resample(easier, n_boot=300, seed=0)
    table = frontier.fixed_service(choose, replicates, [0.92, 0.85], 0.01, 0.19)
    own = table[table["method"] == "tsb_negbin"].set_index("target")

    assert own.loc[0.92, "level"] == 0.8
    assert own.loc[0.92, "fill_rate_chosen"] == pytest.approx(0.94)
    assert own.loc[0.92, "fill_rate"] == pytest.approx(0.88)
    assert own.loc[0.92, "fill_rate_vs_target"] == pytest.approx(-4.0)
    assert own.loc[0.92, "fill_rate_vs_target_upper"] == pytest.approx(-4.0)  # clear of zero
    assert own.loc[0.92, "cost"] == pytest.approx(value_per_day(cells) * (0.01 * 2 + 0.19 * 0.12))
    # After the fact the level 0.9 would not have been enough by much: 88% at 0.8, 94% at 0.9.
    assert own.loc[0.92, "level_needed"] == pytest.approx(0.8 + 0.1 * 4 / 6)
    # The lowest level of the sweep already reaches 85% there: a lower one might do.
    assert own.loc[0.85, "level"] == 0.7 and own.loc[0.85, "at_edge"]
    assert own.loc[0.85, "fill_rate_vs_target"] == pytest.approx(-5.0)
    assert "fill_rate_vs_reference" not in table  # no reference was named

    with pytest.raises(ValueError, match="not among the methods"):
        frontier.fixed_service(choose, replicates, [0.9], 0.01, 0.19, "croston_negbin")
    with pytest.raises(ValueError, match="positive"):
        frontier.fixed_service(choose, replicates, [0.9], 0.0, 0.19)
    with pytest.raises(ValueError, match="fill rate"):
        frontier.fixed_service(choose, replicates, [1.2], 0.01, 0.19)
    other = frontier.resample(CellSums((0.5, 0.6, 0.7, 0.8), 7, cells.shared, cells.methods), 20)
    with pytest.raises(ValueError, match="same service levels"):
        frontier.fixed_service(other, replicates, [0.9], 0.01, 0.19)


def test_rank_agreement_along_the_frontier_and_the_costs():
    assert frontier.spearman(
        pd.Series({"a": 1, "b": 2, "c": 3}), pd.Series({"a": 5, "b": 7, "c": 9})
    )[1] == pytest.approx(1.0)
    n, rho = frontier.spearman(
        pd.Series({"a": 1, "b": 2, "c": 3, "d": 4}),
        pd.Series({"a": 9, "b": 7, "c": np.nan, "d": 1}),
    )
    assert n == 3 and rho == pytest.approx(-1.0)  # the method without a value is left out
    assert np.isnan(frontier.spearman(pd.Series({"a": 1, "b": 2}), pd.Series({"a": 1, "b": 2}))[1])

    pinball = pd.DataFrame({"pinball": [1.0, 2.0, 3.0]}, index=["a", "b", "c"])
    stock = pd.DataFrame(
        {
            "method": ["a", "b", "c", "rule"] * 2,
            "target": [0.9] * 4 + [0.95] * 4,
            "stock_value": [10, 20, 30, 5, 30, 20, 10, 5],
        }
    )
    sweep = pd.DataFrame({"method": ["a", "b", "c"], "ratio": [19.0] * 3, "cost": [1, 3, 2]})
    table = frontier.rank_agreement(pinball, stock, sweep)

    assert table["against"].tolist() == ["stock at a fill rate"] * 2 + ["cost at a ratio"]
    assert table["at"].tolist() == [0.9, 0.95, 19.0] and table["methods"].tolist() == [3, 3, 3]
    np.testing.assert_allclose(table["rho"], [1.0, -1.0, 0.5])


def segment_cells() -> tuple[CellSums, np.ndarray]:
    """In segment ``b`` LightGBM holds half the stock, and the Poisson regression forecasts best."""
    cells = make_cells()
    labels = np.where(np.arange(N_ITEMS) < 10, "a", "b")
    inside = labels == "b"
    base = cells.methods["tsb_negbin"]
    less = dict(cells.methods["lgbm_negbin"])
    for name in ("holding_value", "on_hand"):
        less[name] = less[name].copy()
        less[name][:, :, inside] = 0.5 * base[name][:, :, inside]
    cells.methods["lgbm_negbin"] = less
    cells.methods["glm_negbin"]["pinball"][:, :, inside] *= 0.5
    return cells, labels


def test_the_comparison_inside_each_segment():
    cells, labels = segment_cells()
    table = frontier.by_segment(cells, labels, 0.91, "tsb_negbin", n_boot=200)

    assert set(table["segment"]) == {"a", "b"} and len(table) == 2 * 5
    sizes = table.drop_duplicates("segment").set_index("segment")
    assert sizes["n_items"].to_dict() == {"a": 10, "b": 14}
    assert sizes["demand_share"].sum() == pytest.approx(1.0)
    share = cells.shared["demand"][:, :10].sum() / cells.shared["demand"].sum()
    assert sizes.loc["a", "demand_share"] == pytest.approx(share)

    less = table[table["method"] == "lgbm_negbin"].set_index("segment")
    assert less.loc["a", "stock_value_vs_reference"] == pytest.approx(-20.0)
    assert less.loc["b", "stock_value_vs_reference"] == pytest.approx(-50.0)
    np.testing.assert_allclose(less["pinball_vs_reference"], -10.0)
    cheap = table[table["method"] == "glm_negbin"].set_index("segment")
    assert cheap.loc["a", "pinball_vs_reference"] == pytest.approx(0.0)
    assert cheap.loc["b", "pinball_vs_reference"] == pytest.approx(-50.0)

    # With no fill rate given, each segment is read where the reference is at a level.
    own = frontier.by_segment(cells, labels, None, "tsb_negbin", n_boot=50, at_level=0.9)
    np.testing.assert_allclose(own["target"], 0.94)
    at_level = own[own["method"] == "tsb_negbin"]
    np.testing.assert_allclose(at_level["level"], 0.9)
    np.testing.assert_allclose(at_level["days_of_supply"], 3.5)
    one = frontier.by_segment(cells, labels, 0.91, "tsb_negbin", n_boot=50, order=["b", "c"])
    assert set(one["segment"]) == {"b"}

    # A segment with no demand has no fill rate to be read at: it is left out, not an error.
    empty, quiet = segment_cells()
    empty.shared["demand"][:, :10] = 0.0
    kept = frontier.by_segment(empty, quiet, None, "tsb_negbin", n_boot=50, at_level=0.9)
    assert set(kept["segment"]) == {"b"}

    with pytest.raises(ValueError, match="one entry per item"):
        frontier.by_segment(cells, labels[:5], 0.91)
    with pytest.raises(ValueError, match="reference method"):
        frontier.by_segment(cells, labels)


def test_a_method_per_segment_is_chosen_by_pinball_loss_and_put_together():
    cells, labels = segment_cells()
    choice = frontier.choose_by_segment(cells, labels)
    assert choice == {"a": "lgbm_negbin", "b": "glm_negbin"}  # the rule is never chosen
    assert frontier.choose_by_segment(cells, labels, ["tsb_negbin", "ma_poisson", "ma_cover"]) == {
        "a": "tsb_negbin",
        "b": "tsb_negbin",
    }
    with pytest.raises(ValueError, match="No forecasting method"):
        frontier.choose_by_segment(cells, labels, ["ma_cover"])

    joined = frontier.with_composite(cells, labels, choice)
    assert set(joined.methods) == {*cells.methods, frontier.COMPOSITE}
    assert frontier.COMPOSITE not in cells.methods  # the totals given are left as they were
    sums = joined.methods[frontier.COMPOSITE]
    for name in sums:
        np.testing.assert_array_equal(
            sums[name][:, :, :10], cells.methods["lgbm_negbin"][name][:, :, :10]
        )
        np.testing.assert_array_equal(
            sums[name][:, :, 10:], cells.methods["glm_negbin"][name][:, :, 10:]
        )
    # It forecasts better than either of the two methods it is made of.
    loss = frontier.pinball_table(frontier.resample(joined, n_boot=50))["pinball"]
    assert loss[frontier.COMPOSITE] < min(loss["lgbm_negbin"], loss["glm_negbin"])
    assert frontier.group_of(frontier.COMPOSITE) == "composite"
    assert frontier.label_of(frontier.COMPOSITE) == frontier.COMPOSITE_LABEL

    with pytest.raises(ValueError, match=r"segments \['b'\]"):
        frontier.with_composite(cells, labels, {"a": "lgbm_negbin"})


def test_the_cheapest_level_is_located_between_the_levels_of_a_sweep():
    # A parabola through three points of a parabola is that parabola, whatever the spacing.
    taus = np.array(TAUS)
    assert frontier.fitted_level(taus, (taus - 0.83) ** 2) == pytest.approx(0.83)
    assert frontier.fitted_level(taus, 3.0 + 2.0 * (taus - 0.91) ** 2) == pytest.approx(0.91)
    # The same value on both sides of the cheapest level: halfway between the two.
    assert frontier.fitted_level(taus, [9.0, 6.8, 5.9, 6.8]) == pytest.approx(0.875)
    # At an edge the cost may fall further outside the sweep: no level is named.
    assert np.isnan(frontier.fitted_level(taus, [1.0, 2.0, 3.0, 4.0]))
    assert np.isnan(frontier.fitted_level(taus, [4.0, 3.0, 2.0, 1.0]))
    # One row per replicate.
    rows = np.stack([(taus - 0.83) ** 2, [1.0, 2.0, 3.0, 4.0], (taus - 0.78) ** 2])
    np.testing.assert_allclose(frontier.fitted_level(taus, rows), [0.83, np.nan, 0.78])
    with pytest.raises(ValueError, match="one value per level"):
        frontier.fitted_level(taus, [1.0, 2.0, 3.0])

    # The newsvendor rule with that many days of holding names the level again.
    assert frontier.holding_days(19, 19 / 22) == pytest.approx(3.0)
    assert frontier.holding_days(19, 0.95) == pytest.approx(1.0)
    np.testing.assert_allclose(frontier.holding_days(9, np.array([0.9, 0.75])), [1.0, 3.0])


def test_the_level_taken_is_set_against_the_two_rules(cells, replicates):
    # Lead time 2 and a daily review: a protection interval of 3 days. Costs per unit of
    # sales value a day, as in the test of the cost ratios above:
    #   ratio 4:   1.8   2.48  3.74  6.08   -> 0.7, the edge. Newsvendor 0.8; interval rule
    #                                          4/7 = 0.57, more than half a step below 0.7
    #   ratio 19:  4.8   4.28  4.64  6.38   -> 0.8. Newsvendor 0.95; interval rule 19/22 =
    #                                          0.86, nearest level 0.9
    #   ratio 300: 61    38    21.5  12     -> 0.95, the edge. Both rules above 0.975
    table = frontier.level_rules(replicates, replicates, [4, 19, 300], 2, 1, ["tsb_negbin"])
    own = table.set_index("ratio")

    assert table["method"].tolist() == ["tsb_negbin"] * 3
    assert (own["protection_interval"] == 3).all()
    np.testing.assert_allclose(own["newsvendor"], [0.8, 0.95, 300 / 301])
    np.testing.assert_allclose(own["interval_rule"], [4 / 7, 19 / 22, 300 / 303])
    assert own["level"].tolist() == [0.7, 0.8, 0.95]
    assert own["at_edge"].tolist() == [True, False, True]
    # In these totals the coverage is the level and the share of stockout days is MISS.
    np.testing.assert_allclose(own["coverage"], [0.7, 0.8, 0.95])
    np.testing.assert_allclose(own["stockout_days"], [0.20, 0.12, 0.02])

    # Through (0.7, 4.8), (0.8, 4.28), (0.9, 4.64) the parabola is lowest at 0.8 + 0.1 / 11.
    fitted = 0.8 + 0.1 / 11
    assert own.loc[19, "fitted_level"] == pytest.approx(fitted)
    assert own.loc[19, "holding_days"] == pytest.approx(19 * (1 - fitted) / fitted)
    # Every cell has the same ratios, so every replicate names the same level.
    assert own.loc[19, "fitted_level_lower"] == pytest.approx(fitted)
    assert own.loc[19, "holding_days_upper"] == pytest.approx(19 * (1 - fitted) / fitted)
    assert own.loc[19, "inside"] == 1.0 and own.loc[4, "inside"] == 0.0
    assert own.loc[[4, 300], ["fitted_level", "holding_days"]].isna().all().all()

    assert own.loc[19, "newsvendor_step"] == 0.95 and own.loc[19, "interval_step"] == 0.9
    assert own.loc[19, "newsvendor_gap"] == pytest.approx(100 * (6.38 / 4.28 - 1))
    assert own.loc[19, "interval_gap"] == pytest.approx(100 * (4.64 / 4.28 - 1))
    assert own.loc[19, "interval_gap_lower"] == pytest.approx(100 * (4.64 / 4.28 - 1))
    assert own.loc[4, "newsvendor_step"] == 0.8
    assert own.loc[4, "newsvendor_gap"] == pytest.approx(100 * (2.48 / 1.8 - 1))
    assert np.isnan(own.loc[4, "interval_step"]) and np.isnan(own.loc[4, "interval_gap"])
    assert own.loc[300, ["newsvendor_step", "interval_step", "interval_gap"]].isna().all()

    # A lead time of 6 days: the interval rule names 19/26 = 0.73, nearest level 0.7.
    longer = frontier.level_rules(replicates, replicates, [19], 6, 1, ["tsb_negbin"]).iloc[0]
    assert longer["protection_interval"] == 7 and longer["interval_step"] == 0.7
    assert longer["interval_gap"] == pytest.approx(100 * (4.8 / 4.28 - 1))
    # A weekly review with a lead time of 2 days: 9 days, 19/28 = 0.68, the level 0.7 again.
    weekly = frontier.level_rules(replicates, replicates, [19], 2, 7, ["tsb_negbin"]).iloc[0]
    assert weekly["protection_interval"] == 9 and weekly["interval_step"] == 0.7

    # Chosen on a part where three times as much is lost: the level 0.9, which is the level
    # of the interval rule. The newsvendor level costs 6.38 against 4.64 where it is paid.
    worse = make_cells()
    for sums in worse.methods.values():
        sums["lost_value"] = 3.0 * sums["lost_value"]
    choose = frontier.resample(worse, n_boot=50, seed=0)
    other = frontier.level_rules(choose, replicates, [19], 2).set_index("method")
    assert other.loc["tsb_negbin", "level"] == 0.9
    assert other.loc["tsb_negbin", "interval_gap"] == pytest.approx(0.0)
    assert other.loc["tsb_negbin", "newsvendor_gap"] == pytest.approx(100 * (6.38 / 4.64 - 1))
    # Every forecasting method by default; an ordering rule has no service level.
    assert set(other.index) == {"tsb_negbin", "glm_negbin", "lgbm_negbin", "ma_poisson"}

    with pytest.raises(ValueError, match="No forecasting method"):
        frontier.level_rules(replicates, replicates, [19], 2, 1, ["ma_cover"])
    with pytest.raises(ValueError, match="positive"):
        frontier.level_rules(replicates, replicates, [0], 2)
    with pytest.raises(ValueError, match="review period"):
        frontier.level_rules(replicates, replicates, [19], 2, 0)
    shifted = frontier.resample(CellSums((0.5, 0.6, 0.7, 0.8), 7, cells.shared, cells.methods), 20)
    with pytest.raises(ValueError, match="same service levels"):
        frontier.level_rules(shifted, replicates, [19], 2)


def test_the_rules_are_summed_up_over_the_ratios(replicates):
    # The ratios 4, 19 and 300 of the test above, and 40: costs 9.0, 6.8, 5.9, 6.8, so the
    # level 0.9 with a fitted level of 0.875. Its newsvendor level 40/41 lies just outside
    # the sweep; the interval rule names 40/43 = 0.93, nearest level 0.95.
    table = frontier.level_summary(replicates, replicates, [4, 19, 40, 300], 2, 1, ["tsb_negbin"])
    own = table.set_index("method").loc["tsb_negbin"]
    fitted = 0.8 + 0.1 / 11
    days = [19 * (1 - fitted) / fitted, 40 * 0.125 / 0.875]

    assert own["protection_interval"] == 3
    assert own["fitted_ratios"] == 2  # at 4 and 300 the cheapest level is an edge
    assert own["holding_days"] == pytest.approx(np.median(days))
    assert own["holding_days_lower"] == pytest.approx(np.median(days))
    assert own["newsvendor_ratios"] == 2  # 4 and 19
    assert own["newsvendor_gap"] == pytest.approx(100 * np.mean([2.48 / 1.8 - 1, 6.38 / 4.28 - 1]))
    assert own["interval_ratios"] == 2  # 19 and 40
    assert own["interval_gap"] == pytest.approx(100 * np.mean([4.64 / 4.28 - 1, 6.8 / 5.9 - 1]))
    assert own["interval_gap_upper"] == pytest.approx(own["interval_gap"])

    # No ratio with a level inside the sweep, and no ratio at which a rule is inside it.
    edge = frontier.level_summary(replicates, replicates, [300], 2, 1, ["tsb_negbin"]).iloc[0]
    assert edge["fitted_ratios"] == 0 and np.isnan(edge["holding_days"])
    assert edge["interval_ratios"] == 0 and np.isnan(edge["interval_gap"])


def test_scenarios_are_set_against_the_base_one(cells, replicates):
    longer = make_cells()
    for sums in longer.methods.values():
        sums["holding_value"] = 2.0 * sums["holding_value"]
        sums["on_hand"] = 2.0 * sums["on_hand"]
    scenarios = {"default": replicates, "lead_7": frontier.resample(longer, n_boot=300, seed=0)}
    table = frontier.scenario_table(scenarios, {"default": 3, "lead_7": 8}, 0.91, "tsb_negbin")

    assert table["scenario"].tolist() == ["default"] * 5 + ["lead_7"] * 5
    rows = table.set_index(["scenario", "method"])
    assert rows.loc[("default", "tsb_negbin"), "stock_vs_base"] == pytest.approx(1.0)
    assert rows.loc[("lead_7", "tsb_negbin"), "stock_vs_base"] == pytest.approx(2.0)
    assert rows.loc[("lead_7", "tsb_negbin"), "sqrt_rule"] == pytest.approx(np.sqrt(8 / 3))
    assert rows.loc[("lead_7", "tsb_negbin"), "protection_interval"] == 8
    assert rows.loc[("lead_7", "tsb_negbin"), "days_of_supply"] == pytest.approx(5.5)
    assert rows.loc[("lead_7", "lgbm_negbin"), "stock_value_vs_reference"] == pytest.approx(-20.0)
    assert rows.loc[("lead_7", "lgbm_negbin"), "pinball_vs_reference"] == pytest.approx(-10.0)
    assert np.isnan(rows.loc[("lead_7", "ma_poisson"), "stock_vs_base"])
    with pytest.raises(ValueError, match="base scenario"):
        frontier.scenario_table(scenarios, {"default": 3, "lead_7": 8}, 0.91, base="lead_1")


def test_a_method_keeps_its_colour_in_every_figure():
    colours = frontier.line_colours(["tsb_negbin", "lgbm_negbin", "ma_normal", "tsb_negbin"])
    assert list(colours) == ["tsb_negbin", "lgbm_negbin", "ma_normal"]
    assert list(colours.values()) == list(frontier.LINE_COLOURS[:3])
    with pytest.raises(ValueError, match="At most"):
        frontier.line_colours([f"method_{k}" for k in range(len(frontier.LINE_COLOURS) + 1)])


def test_frontier_command_writes_the_report_and_the_figures(tmp_path, capsys, monkeypatch):
    pytest.importorskip("matplotlib")
    raw = data.make_synthetic_m5(tmp_path / "raw", n_items=40, n_days=364, seed=2)
    config = cli.load_config(REPO_ROOT / "configs" / "default.yaml")
    config["data"]["raw_dir"] = str(raw)
    config["simulation"]["test_days"] = 28
    config["backtest"].update(
        {
            "n_folds": 3,
            "fold_days": 28,
            "step_days": 28,
            "min_train_days": 150,
            "methods": ["empirical_quantile", "ma_normal", "ma_negbin", "tsb_negbin"],
        }
    )
    config["compare"]["n_boot"] = 60
    config["frontier"]["cost_ratios"] = [4, 19, 100]
    config["frontier"]["level_ratios"] = [9, 19, 40]
    config["output"]["reports_dir"] = str(tmp_path / "reports")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="needs both parts"):
        cli.main(["frontier", "--config", str(path)])
    for part in ("--validation", "--holdout"):
        cli.main(["backtest", part, "--config", str(path)])
        cli.main(["backtest", part, "--config", str(path), "--scenario", "lead_1"])
    capsys.readouterr()
    cli.main(["frontier", "--config", str(path)])
    printed = capsys.readouterr().out
    reports = tmp_path / "reports"

    assert "frontier.md" in printed and "frontier.png" in printed
    for name in (
        "frontier",
        "frontier_tradeoff",
        "frontier_cost_ratio",
        "frontier_patterns",
        "frontier_scenarios",
        "frontier_levels",
    ):
        assert (reports / "figures" / f"{name}.png").stat().st_size > 10_000, name
    text = (reports / "frontier.md").read_text(encoding="utf-8")
    for heading in (
        "## 1. The frontier: stock against fill rate",
        "## 2. Total cost against fill rate, across the service levels",
        "### Test period: every method at the level that is cheapest on the validation part",
        "## 3. The cost ratio",
        "## 4. Does the forecast ranking carry over to the decision?",
        "## 5. By demand pattern",
        "### One method for all items, or one per pattern?",
        "## 6. Lead time and review period",
        "## 7. The service level under lost sales",
    ):
        assert heading in text, heading
    assert "![Days of holding implied by the level taken](figures/frontier_levels.png)" in text
    assert "| Method | lead_1: 2 days | default: 3 days |" in text  # by protection interval
    assert (
        "Fixed days of cover" in text and "![Stock against fill rate](figures/frontier.png)" in text
    )
    assert "**lead_1**: lead time 1 day, an order every day" in text
    assert "lead_7" not in text  # a scenario that was not run is left out

    curves = pd.read_csv(reports / "frontier_curves.csv")
    assert set(curves["part"]) == {"validation", "test"}
    assert set(curves["method"]) == {
        "empirical_quantile",
        "ma_normal",
        "ma_negbin",
        "tsb_negbin",
        "ma_cover",
    }
    assert curves["target"].min() == pytest.approx(0.84) and curves[
        "target"
    ].max() == pytest.approx(0.97)
    sweep = pd.read_csv(reports / "frontier_cost_ratio.csv")
    assert set(sweep["ratio"]) == {4.0, 19.0, 100.0}
    # On validation the level is chosen where it is scored.
    assert (sweep.loc[sweep["part"] == "validation", "hindsight_gap"].abs() < 1e-9).all()
    levels = pd.read_csv(reports / "frontier_levels.csv")
    assert set(levels["scenario"]) == {"default", "lead_1"}
    assert set(levels["part"]) == {"validation", "test"}
    assert set(levels["ratio"]) == {9.0, 19.0, 40.0}
    assert set(levels["method"]) == {"ma_normal", "tsb_negbin"}  # the forecasts of `highlight`
    by_scenario = levels.drop_duplicates("scenario").set_index("scenario")
    assert by_scenario["protection_interval"].to_dict() == {"default": 3, "lead_1": 2}
    # Where the level is chosen, no rule is cheaper than it.
    chosen_there = levels[levels["part"] == "validation"]
    assert (chosen_there[["interval_gap", "newsvendor_gap"]].min() > -1e-9).all()
    summary = pd.read_csv(reports / "frontier_level_summary.csv")
    assert len(summary) == 2 * 2 * 2  # two parts, two scenarios, two methods
    curve = pd.read_csv(reports / "frontier_tradeoff.csv")
    assert len(curve) == 2 * 5 * 6  # two parts, five methods, six levels
    # One level per method is the cheapest of its part, and one is chosen on validation.
    assert (curve.groupby(["part", "method"])["cheapest"].sum() == 1).all()
    assert (curve.groupby(["part", "method"])["chosen"].sum() == 1).all()
    on_validation = curve[curve["part"] == "validation"]
    assert (on_validation["cheapest"] == on_validation["chosen"]).all()
    costs = config["costs"]
    assert (
        f"a lost unit costs {costs['stockout_margin'] / costs['holding_rate_per_day']:g} times"
        in text
    )
    scenarios = pd.read_csv(reports / "frontier_scenarios.csv")
    assert set(scenarios["scenario"]) == {"default", "lead_1"}
    assert set(scenarios["protection_interval"]) == {3, 2}
    patterns = pd.read_csv(reports / "frontier_patterns.csv")
    shares = patterns.drop_duplicates(["part", "segment"]).groupby("part")["demand_share"].sum()
    np.testing.assert_allclose(shares, 1.0)
    assert (reports / "frontier_ranks.csv").is_file()

    # Service fixed in advance: the level is chosen on validation for both parts.
    assert "## 8. Service fixed in advance" in text
    assert "### Test period: the level that reaches a 95% fill rate on the validation part" in text
    assert "### On a finer sweep" not in text  # no forecast is stored on a finer grid
    service = pd.read_csv(reports / "frontier_service.csv")
    assert set(service["route"]) == {"sweep"} and set(service["part"]) == {"validation", "test"}
    assert len(service) == 2 * 2 * 5  # two parts, two targets, five methods
    keys = ["target", "method"]
    sides = service[service["part"] == "validation"].merge(
        service[service["part"] == "test"], on=keys, suffixes=("_validation", "_test")
    )
    with_level = sides[sides["chosen_validation"]]
    assert len(sides) == 2 * 5 and len(with_level)
    assert (sides["chosen_validation"] == sides["chosen_test"]).all()
    np.testing.assert_array_equal(with_level["setting_validation"], with_level["setting_test"])
    # Where it is chosen the level reaches the target, and it is the lowest that does.
    assert (with_level["fill_rate_validation"] >= with_level["target"]).all()
    np.testing.assert_allclose(
        with_level["fill_rate_validation"], with_level["fill_rate_chosen_test"]
    )
    below = curve[curve["part"] == "validation"].merge(with_level, on="method")
    below = below[below["setting"] < below["setting_validation"]]
    assert (below["fill_rate"] < below["target"]).all()
    # On the test period the same level gives the fill rate of the trade-off table.
    on_test = curve[curve["part"] == "test"].merge(
        with_level, left_on=["method", "setting"], right_on=["method", "setting_test"]
    )
    assert len(on_test) == len(with_level)
    np.testing.assert_allclose(on_test["fill_rate"], on_test["fill_rate_test"])
    np.testing.assert_allclose(on_test["cost"], on_test["cost_test"])
    on_the_sweep = service

    # With forecasts stored on a finer grid for both parts, the same on that grid. The
    # sections before it are written as they were.
    config["capacity"].update(
        {
            "methods": ["ma_negbin", "tsb_negbin"],
            "limits": ["units"],
            "thetas": [1.0],
            "level_step": 0.05,
        }
    )
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    cli.main(["constrained", "--config", str(path)])
    cli.main(["frontier", "--config", str(path)])
    half = (reports / "frontier.md").read_text(encoding="utf-8")
    assert half == text  # the test period has no stored forecast yet: nothing is fitted
    cli.main(["constrained", "--holdout", "--config", str(path)])

    def no_fit(name, cfg=None):
        raise AssertionError(f"{name} was forecast again")

    monkeypatch.setattr(constrained, "build_forecaster", no_fit)
    cli.main(["frontier", "--config", str(path)])
    finer = (reports / "frontier.md").read_text(encoding="utf-8")
    cut = "### On a finer sweep"
    assert cut in finer and finer.split(cut)[0] == text.split("## What the intervals")[0]
    assert "at every stored level from 0.50 to 0.95" in finer
    service = pd.read_csv(reports / "frontier_service.csv")
    pd.testing.assert_frame_equal(
        service[service["route"] == "sweep"].reset_index(drop=True), on_the_sweep
    )
    fine = service[service["route"] == "fine"]
    assert set(fine["method"]) == {"ma_negbin", "tsb_negbin"} and len(fine) == 2 * 2 * 2
    # The finer sweep holds the levels of the backtest, so its level is never higher, and
    # where it is the same level the run is the same run.
    both = fine.merge(
        service[service["route"] == "sweep"],
        on=["part", "target", "method"],
        suffixes=("", "_sweep"),
    )
    both = both[both["chosen"] & both["chosen_sweep"]]
    assert len(both) and (both["level"] <= both["level_sweep"] + 1e-9).all()
    same = both[np.isclose(both["level"], both["level_sweep"])]
    np.testing.assert_allclose(same["fill_rate"], same["fill_rate_sweep"], rtol=1e-5)
    np.testing.assert_allclose(same["stock_value"], same["stock_value_sweep"], rtol=1e-5)

import numpy as np
import pytest

from invopt import bootstrap


def random_sums(n_levels: int = 2, n_blocks: int = 5, n_items: int = 4, seed: int = 0):
    """Totals with the shapes the harness keeps, filled with random numbers."""
    rng = np.random.default_rng(seed)
    shared = {name: rng.uniform(1.0, 9.0, (n_blocks, n_items)) for name in bootstrap.SHARED_SUMS}
    method = {
        name: rng.uniform(0.0, 5.0, (n_levels, n_blocks, n_items)) for name in bootstrap.METHOD_SUMS
    }
    return shared, method


def test_weights_count_every_draw_and_depend_on_the_seed_only():
    blocks, items = bootstrap.resample_weights(6, 9, n_boot=50, seed=3)

    assert blocks.shape == (50, 6) and items.shape == (50, 9)
    assert (blocks.sum(axis=1) == 6).all() and (items.sum(axis=1) == 9).all()
    assert blocks.min() >= 0 and blocks.max() > 1  # with replacement
    again = bootstrap.resample_weights(6, 9, n_boot=50, seed=3)
    np.testing.assert_array_equal(blocks, again[0])
    np.testing.assert_array_equal(items, again[1])
    other = bootstrap.resample_weights(6, 9, n_boot=50, seed=4)
    assert not np.array_equal(blocks, other[0])
    # Blocks and items are drawn independently of each other.
    assert abs(np.corrcoef(blocks[:, 0], items[:, 0])[0, 1]) < 0.5
    with pytest.raises(ValueError, match="positive"):
        bootstrap.resample_weights(0, 9)


def test_totals_of_an_earlier_version_are_named_as_such():
    shared, method = random_sums()
    old = {name: values for name, values in method.items() if name != "stockout_days"}
    with pytest.raises(ValueError, match="earlier version"):
        bootstrap.point_metrics(shared, old, 0.1, 1.0)
    with pytest.raises(ValueError, match="stockout_days"):
        bootstrap.replicate_metrics(shared, old, bootstrap.resample_weights(5, 4, 10), 0.1, 1.0)


def test_weighted_totals_equal_the_totals_of_the_resampled_table():
    shared, method = random_sums()
    weights = bootstrap.resample_weights(5, 4, n_boot=20, seed=1)
    flat = bootstrap.weighted_totals(shared["demand"], weights)
    by_level = bootstrap.weighted_totals(method["pinball"], weights)

    assert flat.shape == (20,) and by_level.shape == (20, 2)
    for r in range(20):
        rows = np.repeat(np.arange(5), weights[0][r])  # the blocks drawn, with repeats
        cols = np.repeat(np.arange(4), weights[1][r])
        assert flat[r] == pytest.approx(shared["demand"][np.ix_(rows, cols)].sum())
        for k in range(2):
            direct = method["pinball"][k][np.ix_(rows, cols)].sum()
            assert by_level[r, k] == pytest.approx(direct)
    with pytest.raises(ValueError, match="shape"):
        bootstrap.weighted_totals(np.ones(3), weights)


def test_metrics_are_ratios_of_totals_and_costs_are_priced_here():
    totals = {
        "scored": 200.0,
        "measured": 100.0,
        "demand": 50.0,
        "pinball": np.array([40.0, 20.0]),
        "covered": np.array([160.0, 190.0]),
        "sales": np.array([40.0, 45.0]),
        "on_hand": np.array([300.0, 500.0]),
        "holding_value": np.array([1000.0, 2000.0]),
        "lost_value": np.array([30.0, 10.0]),
        "stockout_days": np.array([20.0, 5.0]),
    }
    metrics = bootstrap.metrics_from_totals(totals, holding_rate_per_day=0.01, stockout_margin=0.5)

    np.testing.assert_allclose(metrics["pinball_loss"], [0.2, 0.1])
    np.testing.assert_allclose(metrics["coverage"], [0.8, 0.95])
    np.testing.assert_allclose(metrics["fill_rate"], [0.8, 0.9])
    np.testing.assert_allclose(metrics["avg_on_hand"], [3.0, 5.0])
    np.testing.assert_allclose(metrics["stockout_free_days"], [0.8, 0.95])
    np.testing.assert_allclose(metrics["days_of_supply"], [6.0, 10.0])  # units held per unit a day
    np.testing.assert_allclose(metrics["holding_cost"], [10.0, 20.0])
    np.testing.assert_allclose(metrics["stockout_cost"], [15.0, 5.0])
    np.testing.assert_allclose(metrics["total_cost"], [25.0, 25.0])
    assert metrics["mean_pinball"] == pytest.approx(0.15)
    assert set(bootstrap.LEVEL_METRICS) | {"mean_pinball"} == set(metrics)

    # Another cost setting changes the costs and nothing else.
    dearer = bootstrap.metrics_from_totals(totals, holding_rate_per_day=0.02, stockout_margin=0.5)
    np.testing.assert_allclose(dearer["total_cost"], [35.0, 45.0])
    np.testing.assert_allclose(dearer["fill_rate"], metrics["fill_rate"])

    # A replicate that draws no demand has no fill rate, not a division error.
    empty = bootstrap.metrics_from_totals({**totals, "demand": 0.0}, 0.01, 0.5)
    assert np.isnan(empty["fill_rate"]).all()


def test_the_point_estimate_is_the_replicate_that_draws_everything_once():
    shared, method = random_sums(seed=5)
    point = bootstrap.point_metrics(shared, method, 0.01, 0.3)
    once = (np.ones((1, 5), dtype=int), np.ones((1, 4), dtype=int))
    draws = bootstrap.replicate_metrics(shared, method, once, 0.01, 0.3)

    for name, value in point.items():
        np.testing.assert_allclose(draws[name][0], value)
    assert point["pinball_loss"].shape == (2,) and point["mean_pinball"].shape == ()

    weights = bootstrap.resample_weights(5, 4, n_boot=30, seed=2)
    many = bootstrap.replicate_metrics(shared, method, weights, 0.01, 0.3)
    assert many["total_cost"].shape == (30, 2) and many["mean_pinball"].shape == (30,)


def test_replicates_keep_ratios_between_methods():
    # A method whose totals are 0.9 times another's is 10% lower in every replicate.
    shared, method = random_sums(seed=7)
    scaled = {name: 0.9 * values for name, values in method.items()}
    weights = bootstrap.resample_weights(5, 4, n_boot=40, seed=0)
    base = bootstrap.replicate_metrics(shared, method, weights, 0.01, 0.3)
    lower = bootstrap.replicate_metrics(shared, scaled, weights, 0.01, 0.3)

    for name in ("pinball_loss", "total_cost", "mean_pinball"):
        np.testing.assert_allclose(lower[name], 0.9 * base[name])
        assert base[name].std() > 0  # while each one alone moves from draw to draw


def test_values_are_read_where_the_sweep_reaches_a_fill_rate():
    fill = np.array([0.80, 0.90, 0.96])
    cost = np.array([10.0, 20.0, 50.0])

    assert bootstrap.at_fill_rate(fill, cost, 0.85) == pytest.approx(15.0)  # halfway
    assert bootstrap.at_fill_rate(fill, cost, 0.93) == pytest.approx(35.0)
    assert bootstrap.at_fill_rate(fill, cost, 0.90) == pytest.approx(20.0)  # on a level
    assert bootstrap.at_fill_rate(fill, cost, 0.96) == pytest.approx(50.0)  # on the top level
    # Outside the sweep there is no value: above the top, and at or below the lowest level.
    assert np.isnan(bootstrap.at_fill_rate(fill, cost, 0.97))
    assert np.isnan(bootstrap.at_fill_rate(fill, cost, 0.80))
    assert np.isnan(bootstrap.at_fill_rate(fill, cost, 0.50))

    # The service levels themselves as values: the nominal level a method needs.
    taus = np.array([0.7, 0.8, 0.9])
    assert bootstrap.at_fill_rate(fill, taus, 0.85) == pytest.approx(0.75)

    # One row per replicate, each read on its own sweep.
    fills = np.array([[0.80, 0.90, 0.96], [0.70, 0.84, 0.92], [0.90, 0.95, 0.99]])
    costs = np.array([[10.0, 20.0, 50.0], [1.0, 2.0, 4.0], [5.0, 6.0, 7.0]])
    read = bootstrap.at_fill_rate(fills, costs, 0.88)
    assert read.shape == (3,) and np.isnan(read[2])
    np.testing.assert_allclose(read[:2], [18.0, 3.0])
    np.testing.assert_allclose(bootstrap.at_fill_rate(fills, taus, 0.88)[:2], [0.78, 0.85])

    # A flat stretch of the sweep is not divided by zero: the first level that reaches it.
    assert bootstrap.at_fill_rate(np.array([0.8, 0.9, 0.9]), cost, 0.9) == pytest.approx(20.0)
    flat = bootstrap.at_fill_rate(np.array([0.7, 0.7, 0.9]), cost, 0.8)
    assert flat == pytest.approx(35.0)

    with pytest.raises(ValueError, match="fill rate in"):
        bootstrap.at_fill_rate(fill, cost, 1.2)
    with pytest.raises(ValueError, match="two service levels"):
        bootstrap.at_fill_rate(fill[:1], cost[:1], 0.8)


def test_percentile_interval_cuts_equal_tails():
    samples = np.arange(101.0)
    lower, upper = bootstrap.percentile_interval(samples, 0.95)
    assert (lower, upper) == pytest.approx((2.5, 97.5))
    lower, upper = bootstrap.percentile_interval(samples, 0.5)
    assert (lower, upper) == pytest.approx((25.0, 75.0))

    # Along the first axis, and replicates without a value are left out.
    table = np.column_stack([samples, 2.0 * samples])
    table[0, 1] = np.nan
    lower, upper = bootstrap.percentile_interval(table, 0.9)
    assert lower.shape == (2,) and lower[0] == pytest.approx(5.0)
    assert upper[1] == pytest.approx(2.0 * 95.05)
    with pytest.raises(ValueError, match="between 0 and 1"):
        bootstrap.percentile_interval(samples, 1.0)


def test_intervals_cover_the_truth_about_as_often_as_they_say():
    # Cells with an item effect and a week effect, the case the two-way resampling is for.
    rng = np.random.default_rng(11)
    n_blocks, n_items, runs, hits = 20, 40, 120, 0
    for _ in range(runs):
        item = rng.normal(0.0, 1.0, n_items)
        week = rng.normal(0.0, 1.0, n_blocks)
        cells = 10.0 + week[:, None] + item[None, :] + rng.normal(0.0, 1.0, (n_blocks, n_items))
        weights = bootstrap.resample_weights(
            n_blocks, n_items, n_boot=300, seed=int(rng.integers(1e9))
        )
        totals = bootstrap.weighted_totals(cells, weights)
        counts = bootstrap.weighted_totals(np.ones_like(cells), weights)
        lower, upper = bootstrap.percentile_interval(totals / counts, 0.95)
        hits += lower <= 10.0 <= upper
    # Owen (2007): the intervals err on the wide side. Never far below the stated 95%.
    assert hits / runs > 0.9

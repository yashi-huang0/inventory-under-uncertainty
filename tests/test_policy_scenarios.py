"""Scenarios of daily demand from quantiles of totals: values by hand and what must hold."""

import numpy as np
import pytest

from invopt.policy.scenarios import (
    demand_paths,
    path_ranks,
    scenario_quantiles,
    weekday_ranks,
)


def test_scenario_quantiles_lie_on_the_line_between_stored_levels():
    taus = [0.25, 0.5, 0.75]
    table = np.array([[2.0, 0.0], [4.0, 0.0], [8.0, 6.0]])

    two = scenario_quantiles(table, taus, 2)  # levels 0.25 and 0.75: both stored
    np.testing.assert_allclose(two, [[2.0, 0.0], [8.0, 6.0]])

    four = scenario_quantiles(table, taus, 4)  # levels 0.125, 0.375, 0.625, 0.875
    # Half of the way from zero to the first stored value, then halfway between stored
    # values, then the last stored value, since nothing is known above it.
    np.testing.assert_allclose(four[:, 0], [1.0, 3.0, 6.0, 8.0])
    np.testing.assert_allclose(four[:, 1], [0.0, 0.0, 3.0, 6.0])


def test_scenario_quantiles_keep_the_other_axes_and_rise_with_the_level():
    rng = np.random.default_rng(0)
    taus = np.arange(1, 100) / 100
    table = np.sort(rng.gamma(2.0, 3.0, size=(99, 5, 4)), axis=0)

    values = scenario_quantiles(table, taus, 20)

    assert values.shape == (20, 5, 4)
    assert (np.diff(values, axis=0) >= 0).all()
    # Level 0.975 lies halfway between the stored levels 0.97 and 0.98.
    np.testing.assert_allclose(values[-1], (table[96] + table[97]) / 2, rtol=1e-6)


def test_scenario_quantiles_reject_levels_that_do_not_fit():
    with pytest.raises(ValueError, match="one level per row"):
        scenario_quantiles(np.zeros((3, 2)), [0.2, 0.8], 4)
    with pytest.raises(ValueError, match="rise"):
        scenario_quantiles(np.zeros((2, 2)), [0.8, 0.2], 4)
    with pytest.raises(ValueError, match="at least 1"):
        scenario_quantiles(np.zeros((2, 2)), [0.2, 0.8], 0)


def test_path_ranks_by_hand_with_ties():
    # One item, three windows of two days. Running totals: (1, 1), (0, 5), (1, 3).
    windows = np.array([[[1.0], [0.0]], [[0.0], [5.0]], [[1.0], [2.0]]])

    ranks = path_ranks(windows)[:, :, 0]

    # Day 0: window 1 is lowest. Windows 0 and 2 tie at 1 and the whole window decides:
    # window 0 (total 1) comes before window 2 (total 3).
    np.testing.assert_array_equal(ranks[:, 0], [1, 0, 2])
    # Day 1: totals 1, 5, 3.
    np.testing.assert_array_equal(ranks[:, 1], [0, 2, 1])


def test_path_ranks_of_equal_windows_follow_their_order_on_every_day():
    ranks = path_ranks(np.zeros((4, 3, 2)))

    np.testing.assert_array_equal(ranks, np.broadcast_to(np.arange(4)[:, None, None], (4, 3, 2)))


def test_paths_from_the_windows_own_totals_give_the_windows_back():
    rng = np.random.default_rng(1)
    windows = rng.poisson(1.5, size=(12, 5, 7)).astype(float)
    totals = np.sort(np.cumsum(windows, axis=1), axis=0)  # (windows, days, items), rising
    totals = np.swapaxes(totals, 0, 1)  # (days, scenarios, items)

    paths = demand_paths(totals, path_ranks(windows))

    np.testing.assert_array_equal(paths, windows)


def test_paths_keep_the_values_of_every_horizon():
    rng = np.random.default_rng(2)
    n_days, n_scen, n_items = 4, 9, 6
    # Totals that grow by more than their spread, so no order of ranks can make one fall.
    totals = 10.0 * np.arange(1, n_days + 1)[:, None, None] + np.sort(
        rng.uniform(0, 5, size=(n_days, n_scen, n_items)), axis=1
    )
    ranks = path_ranks(rng.poisson(2.0, size=(n_scen, n_days, n_items)))

    paths = demand_paths(totals, ranks)

    running = np.cumsum(paths, axis=1)
    np.testing.assert_allclose(np.sort(running, axis=0), np.swapaxes(totals, 0, 1))
    assert (paths >= 0).all()


def test_paths_with_the_same_rank_every_day_are_steps_of_the_quantiles():
    totals = np.array([[[1.0], [2.0]], [[1.0], [5.0]], [[4.0], [5.0]]])  # (3 days, 2, 1)

    paths = demand_paths(totals)

    np.testing.assert_array_equal(paths[:, :, 0], [[1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])


def test_a_running_total_that_would_fall_is_held():
    # The scenario that is high on day 0 is low over two days: 5, then 3.
    totals = np.array([[[1.0], [5.0]], [[3.0], [9.0]]])
    ranks = np.array([[[1], [0]], [[0], [1]]])

    paths = demand_paths(totals, ranks)

    np.testing.assert_array_equal(paths[:, :, 0], [[5.0, 0.0], [1.0, 8.0]])


def test_weekday_ranks_use_the_latest_windows_that_end_in_time():
    rng = np.random.default_rng(3)
    history = rng.poisson(2.0, size=(60, 3)).astype(float)
    n_scen, n_days = 4, 5

    ranks = weekday_ranks(history, n_scen, n_days)

    assert ranks.shape == (7, n_scen, n_days, 3)
    # A window that starts where the history ends: the latest that fits starts 7 days back.
    starts = [60 - 7 * k for k in (1, 2, 3, 4)]
    expected = path_ranks(np.stack([history[s : s + n_days] for s in starts]))
    np.testing.assert_array_equal(ranks[0], expected)
    # Three days later the window a week back would run past the end, so it starts at 49.
    starts = [63 - 7 * k for k in (2, 3, 4, 5)]
    expected = path_ranks(np.stack([history[s : s + n_days] for s in starts]))
    np.testing.assert_array_equal(ranks[3], expected)


def test_weekday_ranks_need_enough_history():
    with pytest.raises(ValueError, match="need"):
        weekday_ranks(np.zeros((20, 2)), 4, 5)

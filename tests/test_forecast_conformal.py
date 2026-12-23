import numpy as np
import pandas as pd
import pytest

from invopt import data
from invopt.forecast import (
    CONFORMAL_METHODS,
    FACTORIES,
    History,
    assert_no_lookahead,
    build_forecaster,
    memoized,
)
from invopt.forecast import base as base_module
from invopt.forecast.classical import daily_sigma, window_totals
from invopt.forecast.conformal import VARIANTS, conformal, conformal_shift

HORIZON = 3


def make_history(demand: np.ndarray) -> History:
    demand = np.asarray(demand, dtype=float)
    n_days, n_items = demand.shape
    dates = pd.date_range("2011-01-29", periods=n_days, freq="D")
    items = pd.DataFrame({"dept_id": ["FOODS_1"] * n_items})
    return History(demand, np.ones_like(demand), dates, pd.DataFrame(index=dates), items)


def constant(value: float = 0.0):
    """A forecaster that knows nothing: the same number for every level, day and item."""

    def forecast(history, test_start, horizon, taus):
        return np.full((len(taus), history.n_days - test_start, history.demand.shape[1]), value)

    return forecast


def gamma_demand(seed: int, n_days: int, scales: list[float]) -> np.ndarray:
    """Independent days without ties, each item on its own scale."""
    rng = np.random.default_rng(seed)
    return rng.gamma(2.0, 1.0, size=(n_days, len(scales))) * np.asarray(scales)


def coverage_by_item(history: History, quantiles: np.ndarray, test_start: int) -> np.ndarray:
    """Share of known outcomes at or below the quantile, shape (levels, items)."""
    outcome = window_totals(history.demand, HORIZON)[test_start:]
    known = np.isfinite(outcome)
    return ((outcome[None] <= quantiles) & known[None]).sum(axis=1) / known.sum(axis=0)


def test_the_shift_is_the_finite_sample_quantile_of_the_scores():
    column = np.array([[3.0], [1.0], [4.0], [2.0]])
    assert conformal_shift(column, 0.5)[0] == 3.0  # k = ceil(5 * 0.5) = 3
    assert conformal_shift(column, 0.8)[0] == 4.0  # k = ceil(5 * 0.8) = 4, not 5
    assert conformal_shift(column, 0.1)[0] == 1.0
    assert np.isposinf(conformal_shift(column, 0.9)[0])  # four scores cannot promise 90%
    assert np.isneginf(conformal_shift(column, 0.0)[0])

    # Missing scores are left out, column by column, and each column can have its own level.
    table = np.array([[1.0, 5.0], [np.nan, 7.0], [3.0, 6.0], [np.nan, np.nan]])
    np.testing.assert_array_equal(conformal_shift(table, 0.5), [3.0, 6.0])
    np.testing.assert_array_equal(conformal_shift(table, np.array([0.3, 0.75])), [1.0, 7.0])

    # 19 scores are the fewest that promise 95%: the largest of them.
    scores = np.arange(19.0)[:, None]
    assert conformal_shift(scores, 0.95)[0] == 18.0
    assert np.isposinf(conformal_shift(scores[:18], 0.95)[0])
    assert np.isposinf(conformal_shift(np.empty((0, 2)), 0.5)).all()
    with pytest.raises(ValueError, match="rows, columns"):
        conformal_shift(np.arange(4.0), 0.5)


def test_an_uninformed_forecast_is_moved_to_the_level_it_claims():
    # Items on very different scales, so one shift for all cannot suit each of them.
    history = make_history(gamma_demand(1, 600, [1.0, 1.0, 2.0, 2.0, 5.0, 5.0, 20.0, 20.0]))
    taus = (0.7, 0.9, 0.95)
    spread = {}
    for variant in ("pooled", "scaled", "item", "adaptive"):
        quantiles = conformal(constant(1.0), variant)(history, 200, HORIZON, taus)
        covered = coverage_by_item(history, quantiles, 200)
        # Over all items the share covered is the level, whatever the variant.
        np.testing.assert_allclose(covered.mean(axis=1), taus, atol=0.02)
        spread[variant] = np.ptp(covered, axis=1).max()
    raw = coverage_by_item(history, constant(1.0)(history, 200, HORIZON, taus), 200)
    assert raw.max() < 0.3  # the base forecast itself covers almost nothing

    # Pooled, an item on a small scale is always covered and one on a large scale rarely.
    assert spread["pooled"] > 0.5
    # Scaled by the item's own spread the items are far closer to each other, and calibrated
    # per item every one of them is near the level.
    assert spread["scaled"] < 0.2 and spread["item"] < 0.12 and spread["adaptive"] < 0.12


def test_per_item_calibration_reads_the_items_own_latest_scores():
    history = make_history(gamma_demand(2, 300, [1.0, 4.0]))
    outcome = window_totals(history.demand, HORIZON)
    quantiles = conformal(constant(0.0), "item", window=50)(history, 200, HORIZON, (0.8,))

    for day in (200, 240, 299):
        # Known on `day`: the outcomes of the 50 days up to day - HORIZON.
        known = np.sort(outcome[day - HORIZON - 49 : day - HORIZON + 1], axis=0)
        expected = known[int(np.ceil(51 * 0.8)) - 1]
        np.testing.assert_allclose(quantiles[0, day - 200], expected)


def test_the_adaptive_level_holds_the_share_of_misses_through_a_shift():
    demand = gamma_demand(3, 700, [1.0, 3.0, 10.0])
    demand[450:] *= 3.0  # demand triples in the middle of the test period
    history = make_history(demand)
    outcome = window_totals(demand, HORIZON)[200:]
    known = np.isfinite(outcome)

    def miss_rate(quantiles: np.ndarray) -> np.ndarray:
        return ((outcome > quantiles[0]) & known).sum(axis=0) / known.sum(axis=0)

    adaptive = conformal(constant(1.0), "adaptive", gamma=0.05)(history, 200, HORIZON, (0.9,))
    # Gibbs and Candès (2021): the long-run miss rate is within about 1 / (days * gamma) of
    # the target for every series, here 1 / (500 * 0.05) = 0.04, shift or no shift.
    np.testing.assert_allclose(miss_rate(adaptive), 0.1, atol=0.04)
    # In the weeks after the shift it misses less often than fixed-level calibration.
    after = slice(250, 250 + 60)
    fixed = conformal(constant(1.0), "item")(history, 200, HORIZON, (0.9,))
    misses = [(outcome[after] > q[0, after]).mean() for q in (adaptive, fixed)]
    assert misses[0] < misses[1]

    # With a step of nearly zero the level never moves: the per-item method.
    still = conformal(constant(1.0), "adaptive", gamma=1e-9)(history, 200, HORIZON, (0.7, 0.9))
    fixed = conformal(constant(1.0), "item")(history, 200, HORIZON, (0.7, 0.9))
    np.testing.assert_allclose(still, fixed)


def test_items_that_have_not_sold_keep_the_base_forecast_and_new_items_borrow():
    demand = gamma_demand(4, 400, [1.0, 2.0, 3.0, 2.0])
    demand[:300, 3] = 0.0  # item 3 launches on day 300, inside the test period
    history = make_history(demand)
    taus = (0.7, 0.95)
    pooled = conformal(constant(0.0), "pooled")(history, 200, HORIZON, taus)
    item = conformal(constant(0.0), "item")(history, 200, HORIZON, taus)

    for quantiles in (pooled, item):
        # Up to and including the launch day no sale has been seen: the base forecast, zero.
        np.testing.assert_array_equal(quantiles[:, :101, 3], 0.0)
        assert (quantiles[:, 101:, 3] > 0).all()
        assert (quantiles[:, :, :3] > 0).all()
    # An item needs 19 scores of its own for the 0.95 level and 3 for 0.70. The first score
    # of item 3 is known on day 301 + HORIZON. Until it has enough it gets the pooled shift.
    first_score = 101 + HORIZON
    np.testing.assert_array_equal(item[1, 101 : first_score + 18, 3], pooled[1, 101:122, 3])
    assert not np.array_equal(item[1, first_score + 18 :, 3], pooled[1, first_score + 18 :, 3])
    np.testing.assert_array_equal(item[0, 101 : first_score + 2, 3], pooled[0, 101:106, 3])
    assert item[0, first_score + 2, 3] != pooled[0, first_score + 2, 3]


def test_the_first_scores_come_from_a_call_that_is_given_no_test_rows():
    history = make_history(gamma_demand(5, 300, [1.0, 2.0]))
    calls = []

    def spy(past, test_start, horizon, taus):
        calls.append((past.n_days, len(past.dates), past.prices.shape[0], test_start))
        return constant(1.0)(past, test_start, horizon, taus)

    conformal(spy, "item", window=40)(history, 200, HORIZON, (0.8,))
    # The test period from the whole history, then days 158 to 199 from the first 200 rows.
    assert calls == [(300, 300, 300, 200), (200, 200, 200, 200 - (40 + HORIZON - 1))]

    # With no room before the test period there is one call. The base forecast stands
    # until the first outcomes are known, and for one more day: the two scores of that day
    # cannot promise 80%, the four of the next day can.
    calls.clear()
    short = conformal(spy, "item", window=40)(history, HORIZON, HORIZON, (0.8,))
    assert calls == [(300, 300, 300, HORIZON)]
    np.testing.assert_array_equal(short[:, : HORIZON + 1], 1.0)
    assert (short[:, HORIZON + 1 :] != 1.0).all()


def test_split_keeps_training_calibration_and_test_days_apart():
    demand = gamma_demand(6, 500, [1.0, 2.0, 5.0, 20.0])
    history = make_history(demand)
    taus = (0.7, 0.9)
    window, test_start = 60, 200
    start = test_start - (window + HORIZON - 1)
    calls = []

    def spy(past, first_day, horizon, levels):
        calls.append((past.n_days, first_day))
        return constant(1.0)(past, first_day, horizon, levels)

    split = conformal(spy, "split", window=window)(history, test_start, HORIZON, taus)
    # One call: the model is fitted before the calibration days and forecasts them and the
    # test period.
    assert calls == [(500, start)]

    # The shift is read from the scaled scores of the days before the test period whose
    # outcome was known by then, and from no other day.
    scale = np.maximum(np.sqrt(HORIZON) * daily_sigma(demand, window), 1.0)
    outcome = window_totals(demand, HORIZON)
    days = slice(start, test_start - HORIZON + 1)
    scores = np.sort(((outcome[days] - 1.0) / scale[days]).ravel())
    assert scores.size == window * 4
    for k, tau in enumerate(taus):
        shift = scores[int(np.ceil((scores.size + 1) * tau)) - 1]
        np.testing.assert_allclose(split[k], 1.0 + shift * scale[test_start:])
        # The same number on the first and on the last test day: the set does not roll.
        moved = (split[k] - 1.0) / scale[test_start:]
        np.testing.assert_allclose(moved, moved[0, 0])

    # On the first test day the rolling variant has the same scores. Later it has others.
    rolling = conformal(constant(1.0), "scaled", window=window)(history, test_start, HORIZON, taus)
    np.testing.assert_allclose(split[:, 0], rolling[:, 0])
    assert not np.allclose(split[:, 100:], rolling[:, 100:])

    # What happens in the test period cannot reach the shift: tripled demand from the
    # first test day on changes the scale of later days and nothing else.
    changed = demand.copy()
    changed[test_start:] *= 3.0
    after = conformal(constant(1.0), "split", window=window)(
        make_history(changed), test_start, HORIZON, taus
    )
    new_scale = np.maximum(np.sqrt(HORIZON) * daily_sigma(changed, window), 1.0)[test_start:]
    np.testing.assert_allclose((after - 1.0) / new_scale, (split - 1.0) / scale[test_start:])

    # It covers at its level on days it has never seen. A fixed set is one draw, so with
    # few scores the coverage of one run is well off the level: here there are many.
    for seed in range(3):
        many = make_history(gamma_demand(seed, 900, [1.0, 1.0, 2.0, 2.0, 5.0, 5.0, 20.0, 20.0] * 3))
        quantiles = conformal(constant(1.0), "split", window=200)(many, 400, HORIZON, taus)
        covered = coverage_by_item(many, quantiles, 400).mean(axis=1)
        np.testing.assert_allclose(covered, taus, atol=0.04)

    # With no room before the test period there is nothing to calibrate on.
    calls.clear()
    short = conformal(spy, "split", window=window)(history, HORIZON, HORIZON, taus)
    assert calls == [(500, HORIZON)]
    np.testing.assert_array_equal(short, 1.0)


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    raw = data.make_synthetic_m5(
        tmp_path_factory.mktemp("raw"),
        n_items=10,
        n_days=320,
        seed=7,
        dept_ids=("FOODS_1", "FOODS_2"),
    )
    return History.from_subset(data.load_m5(raw))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("base", ["ma_poisson", "tsb_negbin", "glm_negbin"])
def test_conformal_methods_keep_the_interface_and_read_no_future(base, variant, history):
    if base in ("glm_negbin",):
        pytest.importorskip("sklearn")
    taus = (0.7, 0.9, 0.95)
    forecaster = build_forecaster(f"{base}_conformal_{variant}")
    quantiles = forecaster(history, 250, HORIZON, taus)

    assert quantiles.shape == (len(taus), 70, 10)
    assert np.isfinite(quantiles).all() and (quantiles >= 0).all()
    assert (np.diff(quantiles, axis=0) >= -1e-9).all()  # higher level, higher quantile
    assert quantiles[-1].sum() > 0
    assert_no_lookahead(forecaster, history, 250, HORIZON, taus)


def test_conformal_methods_are_named_after_their_base_method(history):
    assert len(CONFORMAL_METHODS) == len(FACTORIES) * len(VARIANTS)
    assert CONFORMAL_METHODS["tsb_negbin_conformal_item"] == ("tsb_negbin", "item")
    assert CONFORMAL_METHODS["lgbm_quantile_conformal_adaptive"] == ("lgbm_quantile", "adaptive")
    assert not set(CONFORMAL_METHODS) & set(FACTORIES)
    with pytest.raises(ValueError, match="followed by _conformal_"):
        build_forecaster("tsb_negbin_conformal_weekly")

    # The window comes from the config, and a shorter one gives other shifts.
    taus = (0.7, 0.9)
    name = "ma_poisson_conformal_item"
    usual = build_forecaster(name)(history, 250, HORIZON, taus)
    stated = build_forecaster(name, {"conformal_window_days": 91})(history, 250, HORIZON, taus)
    short = build_forecaster(name, {"conformal_window_days": 28})(history, 250, HORIZON, taus)
    np.testing.assert_array_equal(usual, stated)
    assert not np.array_equal(usual, short)
    direct = conformal(build_forecaster("ma_poisson"), "item", window=28)
    np.testing.assert_array_equal(short, direct(history, 250, HORIZON, taus))


def test_conformal_rejects_bad_settings(history):
    with pytest.raises(ValueError, match="variant"):
        conformal(constant(), "weekly")
    with pytest.raises(ValueError, match="window"):
        conformal(constant(), window=1)
    with pytest.raises(ValueError, match="gamma"):
        conformal(constant(), "adaptive", gamma=1.0)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        conformal(constant())(history, 250, HORIZON, (0.5, 1.0))
    with pytest.raises(ValueError, match="at least `horizon` days"):
        conformal(constant())(history, 2, HORIZON, (0.5,))


def test_a_memoized_forecaster_is_called_once_per_question(history, monkeypatch):
    monkeypatch.setattr(base_module, "_MEMO", type(base_module._MEMO)())
    calls = []

    def counted(past, test_start, horizon, taus):
        calls.append(test_start)
        return constant(float(test_start))(past, test_start, horizon, taus)

    kept = memoized(counted, key="counted")
    first = kept(history, 250, HORIZON, (0.5, 0.9))
    again = kept(history, 250, HORIZON, [0.5, 0.9])
    np.testing.assert_array_equal(first, again)
    assert calls == [250]
    first[:] = -1.0  # what a caller does to its result does not reach the kept one
    np.testing.assert_array_equal(kept(history, 250, HORIZON, (0.5, 0.9)), 250.0)

    # Another day, level, horizon, key, or other data is another question.
    kept(history, 260, HORIZON, (0.5, 0.9))
    kept(history, 250, HORIZON, (0.5,))
    kept(history, 250, 2, (0.5, 0.9))
    memoized(counted, key="other")(history, 250, HORIZON, (0.5, 0.9))
    changed = history.demand.copy()
    changed[-1, 0] += 1.0
    other = History(changed, history.prices, history.dates, history.calendar, history.items)
    kept(other, 250, HORIZON, (0.5, 0.9))
    assert calls == [250, 260, 250, 250, 250, 250]
    assert len(base_module._MEMO) == 6

    # Over the size limit the results used longest ago are dropped, the latest is kept.
    monkeypatch.setattr(base_module, "MEMO_BYTES", 1)
    kept(history, 270, HORIZON, (0.5, 0.9))
    assert len(base_module._MEMO) == 1
    kept(history, 270, HORIZON, (0.5, 0.9))
    assert calls[-2:] == [250, 270]

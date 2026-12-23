import numpy as np
import pytest

from invopt import bootstrap, compare
from invopt.backtest import CellSums

TAUS = (0.8, 0.9, 0.95)
HOLDING, MARGIN = 0.1, 1.0


def make_cells(n_blocks: int = 12, n_items: int = 30, seed: int = 0) -> CellSums:
    """Three methods with known relations.

    ``glm_negbin`` is a copy of ``tsb_negbin``. ``lgbm_quantile`` has 0.9 times its pinball
    loss in every cell and loses half as much. The cost of all three is lowest at 0.9.
    """
    rng = np.random.default_rng(seed)
    shape = (n_blocks, n_items)
    level = rng.gamma(2.0, 1.0, n_items)[None, :] * rng.uniform(0.7, 1.3, n_blocks)[:, None]
    shared = {"scored": np.full(shape, 7.0), "measured": np.full(shape, 7.0), "demand": 7 * level}
    stock = level * rng.uniform(0.5, 1.5, shape)
    lost = level * rng.uniform(0.0, 1.0, shape)
    base = {
        "pinball": np.stack([level * rng.uniform(0.5, 1.5, shape) for _ in TAUS]),
        "covered": np.stack([np.full(shape, 7.0 * tau) for tau in TAUS]),
        "holding_value": np.stack([10 * stock, 20 * stock, 40 * stock]),
        "lost_value": np.stack([8 * lost, 2 * lost, 1 * lost]),
        "sales": np.stack([7 * level - share * lost for share in (0.8, 0.2, 0.1)]),
        "on_hand": np.stack([stock, 2 * stock, 4 * stock]),
        "stockout_days": np.stack([np.full(shape, 7.0 * share) for share in (0.3, 0.1, 0.05)]),
    }
    better = {**base, "pinball": 0.9 * base["pinball"], "lost_value": 0.5 * base["lost_value"]}
    methods = {
        "tsb_negbin": base,
        "glm_negbin": {name: values.copy() for name, values in base.items()},
        "lgbm_quantile": better,
    }
    return CellSums(TAUS, 7, shared, methods)


@pytest.fixture(scope="module")
def replicates() -> compare.Replicates:
    return compare.resample(make_cells(), HOLDING, MARGIN, n_boot=400, seed=0)


def test_resample_scores_every_method_on_the_same_replicates(replicates):
    assert replicates.taus == TAUS and replicates.confidence == 0.95
    assert (
        set(replicates.point)
        == set(replicates.draws)
        == {
            "tsb_negbin",
            "glm_negbin",
            "lgbm_quantile",
        }
    )
    cells = make_cells()
    point = bootstrap.point_metrics(cells.shared, cells.methods["tsb_negbin"], HOLDING, MARGIN)
    np.testing.assert_allclose(replicates.point["tsb_negbin"]["total_cost"], point["total_cost"])
    assert replicates.draws["tsb_negbin"]["total_cost"].shape == (400, 3)
    # The copy gets the same number in every replicate, which only shared draws can give.
    np.testing.assert_array_equal(
        replicates.draws["glm_negbin"]["pinball_loss"],
        replicates.draws["tsb_negbin"]["pinball_loss"],
    )
    again = compare.resample(make_cells(), HOLDING, MARGIN, n_boot=400, seed=0)
    np.testing.assert_array_equal(
        again.draws["lgbm_quantile"]["fill_rate"], replicates.draws["lgbm_quantile"]["fill_rate"]
    )


def test_summarize_reports_the_cheapest_level_with_intervals(replicates):
    table = compare.summarize(replicates, reference="tsb_negbin")
    cells = make_cells()

    assert table.index.tolist() == ["lgbm_quantile", "tsb_negbin", "glm_negbin"]  # by cost
    assert table["group"].tolist() == ["quantile", "classical", "negbin"]
    assert (table["cost_level"] == 0.9).all()
    for method, row in table.iterrows():
        sums = cells.methods[method]
        cost = HOLDING * sums["holding_value"].sum(axis=(1, 2)) + MARGIN * sums["lost_value"].sum(
            axis=(1, 2)
        )
        assert row["cost"] == pytest.approx(cost.min()) and cost.argmin() == 1
        pinball = sums["pinball"].sum(axis=(1, 2)) / cells.shared["scored"].sum()
        assert row["pinball"] == pytest.approx(pinball.mean())
        fill = sums["sales"][1].sum() / cells.shared["demand"].sum()
        assert row["fill_rate"] == pytest.approx(fill)
        for name in ("pinball", "cost", "fill_rate"):
            assert row[f"{name}_lower"] < row[name] < row[f"{name}_upper"]


def test_paired_differences_are_sharper_than_separate_intervals(replicates):
    table = compare.summarize(replicates, reference="tsb_negbin")
    better, copy = table.loc["lgbm_quantile"], table.loc["glm_negbin"]

    # 10% lower in every cell: the paired difference has no spread at all,
    for column in (
        "pinball_vs_reference",
        "pinball_vs_reference_lower",
        "pinball_vs_reference_upper",
    ):
        assert better[column] == pytest.approx(-10.0)
    # while the two separate intervals overlap and could not tell the methods apart.
    assert better["pinball_upper"] > table.loc["tsb_negbin", "pinball_lower"]

    # A method compared with its copy, and the reference with itself, differ by zero.
    for method in ("glm_negbin", "tsb_negbin"):
        for name in ("pinball", "cost"):
            row = table.loc[method]
            values = [row[f"{name}_vs_reference{end}"] for end in ("", "_lower", "_upper")]
            assert values == pytest.approx([0.0, 0.0, 0.0])

    # The best method is its own base; the others lie above it, interval included.
    assert better["cost_vs_best"] == 0.0 and better["pinball_vs_best"] == 0.0
    assert copy["cost_vs_best_lower"] > 0 and copy["pinball_vs_best"] == pytest.approx(100 / 9)
    assert better["cost_vs_reference_upper"] < 0
    width = better["cost_vs_reference_upper"] - better["cost_vs_reference_lower"]
    separate = 100.0 * (better["cost_upper"] - better["cost_lower"]) / better["cost"]
    assert width < separate

    assert compare.rank_agreement(table) == pytest.approx(1.0, abs=0.3)


def test_summarize_works_without_a_reference_and_rejects_an_unknown_one(replicates):
    table = compare.summarize(replicates)
    assert "cost_vs_best" in table and "cost_vs_reference" not in table
    with pytest.raises(ValueError, match="not among the methods"):
        compare.summarize(replicates, reference="croston_negbin")
    with pytest.raises(ValueError, match="not among the methods"):
        compare.interval_table(replicates, reference="croston_negbin")


def test_interval_table_has_every_metric_at_every_level(replicates):
    table = compare.interval_table(replicates, reference="tsb_negbin")

    per_level = table[table["metric"] != "mean_pinball"]
    assert len(per_level) == 3 * len(bootstrap.LEVEL_METRICS) * len(TAUS)
    assert set(per_level["level"]) == set(TAUS)
    overall = table[table["metric"] == "mean_pinball"]
    assert len(overall) == 3 and overall["level"].isna().all()
    assert (table["lower"] <= table["estimate"]).all() and (
        table["estimate"] <= table["upper"]
    ).all()

    coverage = table[(table["metric"] == "coverage") & (table["method"] == "tsb_negbin")]
    np.testing.assert_allclose(coverage["estimate"], TAUS)
    np.testing.assert_allclose(coverage["lower"], TAUS)  # the same share in every cell
    reference = table[table["method"] == "tsb_negbin"]
    np.testing.assert_allclose(reference[["diff", "diff_lower", "diff_upper"]], 0.0, atol=1e-12)
    fewer_lost = table[(table["method"] == "lgbm_quantile") & (table["metric"] == "stockout_cost")]
    assert (fewer_lost["diff_upper"] < 0).all()

    plain = compare.interval_table(replicates)
    assert "diff" not in plain and len(plain) == len(table)


def wider_cells() -> CellSums:
    """The three methods and two more: one with 0.8 times the stock, one that sells too little."""
    cells = make_cells()
    base = cells.methods["tsb_negbin"]
    cells.methods["xgb_negbin"] = {**base, "holding_value": 0.8 * base["holding_value"]}
    cells.methods["ma_poisson"] = {**base, "sales": 0.9 * base["sales"]}
    return cells


@pytest.fixture(scope="module")
def wider() -> compare.Replicates:
    return compare.resample(wider_cells(), HOLDING, MARGIN, n_boot=400, seed=0)


def test_methods_are_compared_at_the_same_fill_rate(wider):
    cells = wider_cells()
    table = compare.matched(wider, 0.97, reference="tsb_negbin")

    # Fill rates of the four are about 0.94, 0.99 and 0.99: 0.97 lies between two levels.
    base = cells.methods["tsb_negbin"]
    fill = base["sales"].sum(axis=(1, 2)) / cells.shared["demand"].sum()
    assert fill[0] < 0.97 < fill[1]
    weight = (0.97 - fill[0]) / (fill[1] - fill[0])
    holding = HOLDING * base["holding_value"].sum(axis=(1, 2))
    lost = MARGIN * base["lost_value"].sum(axis=(1, 2))
    row = table.loc["tsb_negbin"]
    assert row["level"] == pytest.approx(0.8 + 0.1 * weight)
    assert row["holding_cost"] == pytest.approx(holding[0] + weight * (holding[1] - holding[0]))
    total = holding + lost
    assert row["total_cost"] == pytest.approx(total[0] + weight * (total[1] - total[0]))
    assert row["holding_cost_lower"] < row["holding_cost"] < row["holding_cost_upper"]
    assert row["target"] == 0.97 and row["reached"] == 1.0 and row["group"] == "classical"

    # Sorted by the stock needed, the method without a value last.
    assert table.index[0] == "xgb_negbin" and table.index[-1] == "ma_poisson"
    assert table["holding_cost"].iloc[:-1].is_monotonic_increasing

    # 0.8 times the stock at the same sales: 20% less in every replicate, so no spread.
    less = table.loc["xgb_negbin"]
    for end in ("", "_lower", "_upper"):
        assert less[f"holding_cost_vs_reference{end}"] == pytest.approx(-20.0)
        assert less[f"holding_cost_vs_best{end}"] == 0.0
        assert row[f"holding_cost_vs_best{end}"] == pytest.approx(25.0)
    assert less["level"] == pytest.approx(row["level"])
    assert -20.0 < less["total_cost_vs_reference"] < 0.0
    # A copy of the reference, and a method with the same stock, differ from it by zero.
    for method in ("glm_negbin", "lgbm_quantile", "tsb_negbin"):
        values = [table.loc[method, f"holding_cost_vs_reference{e}"] for e in ("", "_lower")]
        assert values == pytest.approx([0.0, 0.0])
    # Half the lost sales at the same fill rate show in the total cost only.
    assert table.loc["lgbm_quantile", "total_cost_vs_reference_upper"] < 0

    # A method that never sells 97% of demand has no value, and nothing is extrapolated.
    short = table.loc["ma_poisson"]
    assert short["reached"] == 0.0 and short["group"] == "classical"
    assert short.drop(["group", "target", "reached"]).isna().all()


def test_a_fill_rate_outside_the_sweep_gives_no_values(wider):
    for target in (0.90, 0.999):  # below the lowest level of every method, and above the top
        table = compare.matched(wider, target, reference="tsb_negbin")
        assert table["holding_cost"].isna().all() and (table["reached"] == 0.0).all()
        assert table["total_cost_vs_best"].isna().all()

    # A reference without a value leaves its column empty and the rest in place.
    table = compare.matched(wider, 0.97, reference="ma_poisson")
    assert table["holding_cost_vs_reference"].isna().all()
    assert table["holding_cost_vs_best"].notna().sum() == 4
    plain = compare.matched(wider, 0.97)
    assert "holding_cost_vs_reference" not in plain and "holding_cost_vs_best" in plain
    with pytest.raises(ValueError, match="not among the methods"):
        compare.matched(wider, 0.97, reference="croston_negbin")

    # A method that reaches the fill rate in too few replicates is left out as well.
    strict = compare.matched(wider, 0.97, reference="tsb_negbin", min_reached=1.0)
    assert strict["holding_cost"].notna().sum() == 4
    cells = wider_cells()
    fill = cells.methods["tsb_negbin"]["sales"].sum(axis=(1, 2)) / cells.shared["demand"].sum()
    edge = float(fill[0]) + 1e-4  # just above the lowest level: some replicates start above it
    loose = compare.matched(wider, edge, reference="tsb_negbin", min_reached=0.0)
    share = loose.loc["tsb_negbin", "reached"]
    assert 0.0 < share < 1.0 and np.isfinite(loose.loc["tsb_negbin", "holding_cost"])
    tight = compare.matched(wider, edge, reference="tsb_negbin", min_reached=min(1.0, share + 0.01))
    assert np.isnan(tight.loc["tsb_negbin", "holding_cost"])
    assert tight.loc["tsb_negbin", "reached"] == share


def test_rank_agreement_at_a_matched_fill_rate_uses_the_methods_that_reach_it():
    import pandas as pd

    names = ["a", "b", "c", "d"]
    table = pd.DataFrame({"pinball": [1.0, 2.0, 0.5, 4.0], "cost": [9.0, 7.0, 8.0, 1.0]}, names)
    at = pd.DataFrame({"holding_cost": [10.0, 20.0, np.nan, 30.0]}, names).sort_values(
        "holding_cost", ascending=False
    )
    count, with_stock, with_cost = compare.matched_agreement(table, at)
    # Without `c`: stock rises with the pinball loss, the cost falls with it.
    assert count == 3 and with_stock == pytest.approx(1.0) and with_cost == pytest.approx(-1.0)


def test_only_a_method_far_beyond_all_others_is_taken_off_the_scale():
    lower = np.array([-20.0, -5.0, 3.0, 100.0])
    upper = np.array([-10.0, 5.0, 50.0, 147.0])
    assert compare.off_scale(lower, upper) == 3
    assert compare.off_scale(lower[:3], upper[:3]) is None  # its interval reaches into the next
    assert compare.off_scale(np.array([-20.0, -5.0, 3.0]), np.array([-10.0, 5.0, 9.0])) is None
    # Its interval overlaps another method's: it stays on the axis.
    assert compare.off_scale(np.array([-20.0, 3.0, 40.0]), np.array([-10.0, 50.0, 147.0])) is None
    assert compare.off_scale(lower[:2], upper[:2]) is None  # too few methods to judge
    # All methods better than the reference: nothing to cut.
    assert compare.off_scale(np.array([-30.0, -20.0, -9.0]), np.array([-25.0, -15.0, -1.0])) is None


def test_report_and_figure_are_written(tmp_path, replicates):
    pytest.importorskip("matplotlib")
    table = compare.summarize(replicates, reference="tsb_negbin")
    intervals = compare.interval_table(replicates, reference="tsb_negbin")
    figure = tmp_path / "figures" / "model_comparison.png"
    report = tmp_path / "model_comparison.md"
    compare.plot(table, figure, "2016-02-29 to 2016-05-22", "tsb_negbin", 0.95)
    compare.write_report(
        report,
        {"validation": table, "test": table},
        {"validation": intervals, "test": intervals},
        {"train": "days 1 to 9.", "validation": "days 10 to 19.", "test": "days 20 to 29."},
        {
            "reference": "tsb_negbin",
            "n_boot": 400,
            "confidence": 0.95,
            "block_days": 7,
            "holding_rate_per_day": HOLDING,
            "stockout_margin": MARGIN,
            "resampled": {"test": (12, 30)},
        },
        tuned={"lgbm_quantile": {"num_leaves": 31}},
        figure=figure,
    )

    assert figure.stat().st_size > 10_000
    text = report.read_text(encoding="utf-8")
    assert "## Validation part" in text and "## Test period" in text
    assert "95% confidence intervals from 400 bootstrap replicates" in text
    assert "blocks of 7 days" in text and "(figures/model_comparison.png)" in text
    assert text.count("Resampled from 30 items and 12 blocks of days.") == 1  # the test part only
    assert "`num_leaves` 31" in text and "- **Train**: days 1 to 9." in text
    rows: dict[str, str] = {}  # the first table a method appears in is the summary
    for line in text.splitlines():
        if line.startswith("| "):
            rows.setdefault(line.split(" | ")[0], line)
    best = rows["| LightGBM, pinball loss"].split(" | ")
    low, high = table.loc["lgbm_quantile", ["pinball_lower", "pinball_upper"]]
    pinball = table.loc["lgbm_quantile", "pinball"]
    assert best[1] == f"**{pinball:.4f} ({low:.4f} to {high:.4f})**"  # the best value is in bold
    assert best[2] == "-10.0% (-10.0 to -10.0)" and best[3] == "–"
    assert best[5] == "0.9"
    # A copy of the reference is not told apart from it: its difference is in italics.
    copy = rows["| Poisson regression, negative binomial"].split(" | ")
    assert copy[2] == "*+0.0% (+0.0 to +0.0)*" and copy[3] == "+11.1% (+11.1 to +11.1)"
    assert rows["| TSB, negative binomial"].split(" | ")[2] == "–"
    for heading in ("fill rate by service level", "total cost by service level", "coverage by"):
        assert f"### Test period: {heading}" in text
    assert "| LightGBM, pinball loss | 80.0% | 90.0% | 95.0% |" in text

    assert "At a matched fill rate" not in text and "at a matched fill rate" not in text

    # Without a reference there are no such columns, and no figure is asked for.
    plain = compare.summarize(replicates)
    compare.write_report(
        report,
        {"test": plain},
        {"test": compare.interval_table(replicates)},
        {"test": "days 20 to 29."},
        {
            "reference": None,
            "n_boot": 400,
            "confidence": 0.95,
            "block_days": 7,
            "holding_rate_per_day": HOLDING,
            "stockout_margin": MARGIN,
        },
    )
    text = report.read_text(encoding="utf-8")
    assert "vs TSB" not in text and "vs best" in text and "## Chosen hyperparameters" not in text


def test_report_and_figure_show_the_matched_fill_rate(tmp_path, wider):
    pytest.importorskip("matplotlib")
    table = compare.summarize(wider, reference="tsb_negbin")
    intervals = compare.interval_table(wider, reference="tsb_negbin")
    at = {target: compare.matched(wider, target, "tsb_negbin") for target in (0.97, 0.999)}
    settings = {
        "reference": "tsb_negbin",
        "n_boot": 400,
        "confidence": 0.95,
        "block_days": 7,
        "holding_rate_per_day": HOLDING,
        "stockout_margin": MARGIN,
    }
    report = tmp_path / "model_comparison.md"
    compare.write_report(
        report,
        {"test": table},
        {"test": intervals},
        {"test": "days 20 to 29."},
        settings,
        matched={"test": at},
    )
    text = report.read_text(encoding="utf-8")

    assert "- **At a matched fill rate**" in text
    first = text.index("### Test period: at a matched fill rate of 97%")
    second = text.index("### Test period: at a matched fill rate of 99.9%")
    assert first < second < text.index("### Test period: fill rate by service level")
    rows = {
        line.split(" | ")[0]: line.split(" | ")
        for line in text[first:second].splitlines()
        if line.startswith("| ")
    }
    row = at[0.97].loc["xgb_negbin"]
    less = rows["| XGBoost, negative binomial"]
    low, high = row["holding_cost_lower"], row["holding_cost_upper"]
    assert less[1] == f"{row['level']:.3f}"
    assert less[2] == f"**{row['holding_cost']:,.0f} ({low:,.0f} to {high:,.0f})**"
    assert less[3] == "-20.0% (-20.0 to -20.0)" and less[4] == "–"
    reference = rows["| TSB, negative binomial"]
    assert reference[3] == "–" and reference[4] == "+25.0% (+25.0 to +25.0)"
    assert reference[6].rstrip(" |") == "–"
    assert rows["| Poisson regression, negative binomial"][3] == "*+0.0% (+0.0 to +0.0)*"
    short = rows["| Moving average, Poisson"]
    assert short[1] == "" and short[2] == "outside the sweep (inside it in 0% of replicates)"
    count, with_stock, with_cost = compare.matched_agreement(table, at[0.97])
    assert count == 4
    assert (
        "holding cost at this fill rate, across the 4 methods that reach it:"
        f" {with_stock:.2f}." in text[first:second]
    )
    assert f"across the same methods: {with_cost:.2f}." in text[first:second]
    assert "methods that reach it" not in text[second:]
    # No method reaches 99.9%: every row says so.
    assert text[second:].count("outside the sweep (inside it in 0% of replicates)") == 5

    # The figure gets a third panel, with or without values in it.
    two = tmp_path / "two.png"
    three = tmp_path / "three.png"
    empty = tmp_path / "empty.png"
    compare.plot(table, two, "days 20 to 29", "tsb_negbin", 0.95)
    compare.plot(table, three, "days 20 to 29", "tsb_negbin", 0.95, matched=at[0.97])
    compare.plot(table, empty, "days 20 to 29", "tsb_negbin", 0.95, matched=at[0.999])
    assert three.stat().st_size > 10_000 and empty.stat().st_size > 10_000
    from matplotlib import image

    assert image.imread(three).shape[1] > 1.3 * image.imread(two).shape[1]


def calibrated_cells() -> CellSums:
    """The three methods and a conformal method on TSB: other coverage, 5% less pinball loss,
    10% less stock. A conformal method whose base is not in the run comes along."""
    cells = make_cells()
    base = cells.methods["tsb_negbin"]
    moved = np.stack([np.full(base["covered"].shape[1:], 7.0 * (tau + 0.02)) for tau in TAUS])
    cells.methods["tsb_negbin_conformal_item"] = {
        **base,
        "covered": moved,
        "pinball": 0.95 * base["pinball"],
        "holding_value": 0.9 * base["holding_value"],
    }
    cells.methods["croston_negbin_conformal_pooled"] = {k: v.copy() for k, v in base.items()}
    cells.methods["glm_negbin_conformal_pooled"] = {k: v.copy() for k, v in base.items()}
    return cells


def test_conformal_methods_are_compared_with_the_method_they_calibrate(tmp_path):
    pytest.importorskip("matplotlib")
    replicates = compare.resample(calibrated_cells(), HOLDING, MARGIN, n_boot=300, seed=0)
    table = compare.calibration(replicates, (0.97, 0.999))

    # One has no base in the run. Another is a copy of its base.
    assert table.index.tolist() == ["tsb_negbin_conformal_item", "glm_negbin_conformal_pooled"]
    copy = table.loc["glm_negbin_conformal_pooled"].drop(["base", "variant", "gap", "gap_base"])
    assert (copy.drop(["gap_lower", "gap_upper"]).dropna() == 0.0).all()
    row = table.iloc[0]
    assert row["base"] == "tsb_negbin" and row["variant"] == "item"
    # The base covers exactly its levels in every cell, the conformal method 2 points more.
    assert row["gap_base"] == pytest.approx(0.0, abs=1e-9)
    for name in ("gap", "gap_lower", "gap_upper", "gap_diff", "gap_diff_lower", "gap_diff_upper"):
        assert row[name] == pytest.approx(2.0)
    for end in ("", "_lower", "_upper"):
        assert row[f"pinball_vs_base{end}"] == pytest.approx(-5.0)
        assert row[f"holding_at_97_vs_base{end}"] == pytest.approx(-10.0)
        assert -10.0 < row[f"cost_vs_base{end}"] < 0.0  # less stock, the same lost sales
    assert np.isnan(row["holding_at_99.9_vs_base"])  # neither of the two reaches it

    assert "holding_at_97_vs_base" not in compare.calibration(replicates)
    plain = compare.resample(make_cells(), HOLDING, MARGIN, n_boot=50, seed=0)
    assert compare.calibration(plain, (0.97,)).empty

    # Names, groups and the report.
    assert compare.group_of("tsb_negbin_conformal_item") == "conformal"
    label = "TSB, negative binomial + conformal, per item"
    assert compare.label_of("tsb_negbin_conformal_item") == label
    assert compare.label_of("lgbm_quantile_conformal_adaptive") == (
        "LightGBM, pinball loss + conformal, adaptive"
    )
    summary = compare.summarize(replicates, reference="tsb_negbin")
    assert summary.loc["tsb_negbin_conformal_item", "group"] == "conformal"
    settings = {
        "reference": "tsb_negbin",
        "n_boot": 300,
        "confidence": 0.95,
        "block_days": 7,
        "holding_rate_per_day": HOLDING,
        "stockout_margin": MARGIN,
    }
    report = tmp_path / "model_comparison.md"
    compare.write_report(
        report,
        {"validation": summary},
        {"validation": compare.interval_table(replicates, reference="tsb_negbin")},
        {"validation": "days 10 to 19."},
        settings,
        calibration={"validation": table, "test": compare.calibration(plain)},
    )
    text = report.read_text(encoding="utf-8")
    assert "- **Conformal** methods" in text
    start = text.index("### Validation part: conformal calibration against the base method")
    rows = [
        line.split(" | ") for line in text[start:].splitlines() if line.startswith(f"| {label}")
    ]
    assert rows[0][1:5] == ["0.00", "2.00", "+2.00 (+2.00 to +2.00)", "-5.0% (-5.0 to -5.0)"]
    assert rows[0][6] == "-10.0% (-10.0 to -10.0)"
    assert rows[0][7].rstrip(" |") == "outside the sweep"
    copied = [line for line in text[start:].splitlines() if line.startswith("| Poisson reg")][0]
    assert copied.split(" | ")[3:7] == ["no change"] * 4
    assert "### Test period: conformal calibration" not in text

    figure = tmp_path / "four_groups.png"
    compare.plot(summary, figure, "days 10 to 19", "tsb_negbin", 0.95)
    assert figure.stat().st_size > 10_000

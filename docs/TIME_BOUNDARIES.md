# What was available at forecast time?

The December 14, 2026 audit checked whether changing future sales, prices or simulated stockout indicators altered earlier predictions. The tested forecasts passed those checks. Six additional tests in [test_time_boundaries.py](../tests/test_time_boundaries.py) cover label construction, calibration, tuning and other boundaries.

The audit concerns information flow in the code. The full-history exploratory analysis, weekly price aggregation and an event date remain important qualifications for interpreting the results. The audit itself required no new model fit or test evaluation.

## 1. What was already tested

The test helper `assert_no_lookahead` changes the record from day `t` onward. Predictions through day `t` must stay unchanged. The tests cover

- every name of `FACTORIES`, 18 methods, the nine machine learning methods among them, each
  fitted for real (`tests/test_forecast_classical.py`);
- the five conformal variants on three base methods (`tests/test_forecast_conformal.py`);
- fixed days of cover (`tests/test_policy_rules.py`), the arms of the closed loop
  (`tests/test_forecast_censored.py`), and the daily models of the side evaluation, which
  have their own tests of the same kind.

The check rewrites the first test day too. A model trained on a window that reaches the
first test day would move its forecast for that day, so the check covers the training
labels as well. What it does not state is where exactly each boundary lies. The tests of
section 2 do.

## 2. The boundaries checked

| Boundary | What the code does | Test |
|---|---|---|
| Training labels | A label is demand over the protection interval. On the pinball-loss route the latest window used ends on the day before the first test day. On the negative binomial route the fit stops earlier still: the 91 days whose errors set the first spread, and the 2 days their windows need, are held back, so those errors are out of sample | `test_a_model_is_trained_on_windows_that_end_before_the_forecast_day`: the training set does not move when the period is rewritten, and it does move when the rewriting starts one day earlier. Before the audit only the number of rows was tested |
| Conformal scores | On day `t` the latest score belongs to day `t - 3`, whose window ended on `t - 1`. The set is the 91 days up to it. Before the period that is 93 days, 91 plus the lead time, forecast by a call that is given no row of the period | `test_a_conformal_shift_reads_only_scores_whose_whole_window_is_known`, with the settings of the default config |
| Features of the day | See below. The price of the forecast window is not read at all | `test_features_of_a_day_do_not_read_that_day_or_later` (earlier), and the leakage check, which rewrites prices |
| Tuning | A search is scored on windows that end before the test period, and the forecaster is handed no later row | `test_a_search_over_settings_reads_nothing_of_the_test_period`: rewriting the test period leaves every score of every trial as it was |
| Demand classes | Taken from rows before the fold starts | `test_the_demand_class_of_a_fold_is_fixed_before_it` |
| Flagged zero runs | Judged on the whole record, so a flag knows how a run ends. It labels outcomes (the `unflagged` segment) and nothing under `forecast/` or `policy/` can read it | `test_the_flag_judged_on_the_whole_record_stays_out_of_forecasters_and_policies` |
| The advisor | With the test period locked, tools read rows before it | `test_a_profile_reads_no_row_of_the_test_period`, `test_the_test_period_is_locked_in_code` (earlier) |

**Price features.** On day `d` the forecaster uses the recorded price for `d − 1` and a historical mean. The capacity rules use the latest price available before the evaluation period. The simulator values outcomes using the evaluation period's prices. Weekly source data complicate the interpretation of a one-day lag, as discussed below.

**Calendar.** Weekdays, SNAP days and events are read for the window and for the week after
it: 10 days ahead by default, up to 16 in the scenarios. They are scheduled, so they are
known. One event is an exception, noted in section 3.

**What was chosen where.** Checked on the stored files, not by a test:

- `configs/ml_tuned.yaml` is the best row per method of `reports/ml_tuning.csv` (69 trials,
  all scored on the validation part).
- `reports/conformal_study/`, from which the conformal variant was chosen, holds results of
  the validation part only.
- The cost ratio, the service level for each ratio, the limit of the constrained runs and
  the settings of the program were fixed on validation before the test period was read.

## 3. Limits of the design

1. **Exploratory analysis.** The exploratory notebooks used all days, including the last 84, and examined the two additional stores. Those findings influenced the feature design and choice of negative binomial distributions. This limits how independently the final period and additional stores can confirm the findings.
2. **Weekly prices.** M5 assigns one price to the entire Saturday–Friday week. For six days out of seven, yesterday's price and today's price refer to the same weekly aggregate. A test that changes future rows cannot rule out future information embedded in an earlier aggregate. In validation, 465 of 62,985 item-weeks (0.74%) had a different price from the preceding week. That statistic measures weekly changes and cannot quantify within-week movements.
3. **Event calendar.** The date of `NBAFinalsEnd` depends on the length of the series. The 2015 event entered roughly ten validation days through look-ahead calendar features. The 2016 date was outside the test window and its feature horizon.

Two more things to know when reading the reports:

- The `unflagged` segment of a validation fold depends on later rows through the flag. It
  describes outcomes. No setting was chosen on it: the search and the comparison use all
  cells.
- A price is missing only before an item's first sale (no cell on or after it, before the
  test period). Cells before the first sale are neither trained on nor forecast, so the
  week in which a price first appears tells a forecaster nothing.

## 4. The test period

Seven analyses had used the test period when this audit was written. Two more followed on December 20, 2026, covering closed-loop censoring and service targets set in advance. The [methodology](METHODOLOGY.md#disclosures) lists all nine. Validation determined the settings for each analysis. Repeated inspection still limits the strength of confirmatory claims.

The validation price count came from a separate diagnostic on pre-test data. It has no dedicated CLI command.

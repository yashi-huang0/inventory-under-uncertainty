# Reproducing the results

Start with the [synthetic quick start](../README.md#quick-start) to test the installation, or read the [results](RESULTS.md) without running any code. Reproducing the M5 analysis requires local data and additional computation.

The repository includes Markdown reports and figures. It excludes the raw M5 files, intermediate totals, forecast arrays and full evaluation logs. Report commands can replace tracked Markdown and figures. Run the experiments in a separate checkout if you want to compare outputs with the published versions.

| Goal | Required steps |
|---|---|
| Main forecasting and inventory tables | 1 and 2 |
| Lead-time and weekly review plots | 1–3, then rerun `invopt frontier` |
| Fine-grid policy comparison for the 95% target | 1, 2 and 4, then rerun `invopt frontier` |
| Cross-store comparison including capacity | 1, 2, 4 and 5 |
| Closed-loop experiment | 1 and 6, with the included tuned settings |
| View a saved advisor example | [Offline replay](ADVISOR.md#try-a-recorded-decision) only |

Times below are approximate measurements from 12- and 16-core desktops.

## 1. Data and libraries

From the repository root, activate a Python environment, accept the competition rules on [Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy) and configure Kaggle credentials.

```bash
pip install -e ".[dev,data,ml]"
invopt download          # writes data/raw; never touched by `invopt synthetic`
```

Credentials are read from `~/.kaggle/kaggle.json`, `KAGGLE_API_TOKEN`,
`~/.kaggle/access_token` or `kaggle auth login`. The data is not part of the repository.

## 2. The main comparison

```bash
invopt backtest --ml --conformal --validation
invopt backtest --ml --conformal --holdout
invopt compare      # reports/model_comparison.md: every configuration with intervals
invopt frontier     # reports/frontier.md and its figures
```

Each backtest fits all models: about 75 minutes with three such commands side by side.
`invopt compare` and `invopt frontier` take a few minutes. After a change of the costs
or of the fill rates only these two are needed again.

The tuned hyperparameters are in `configs/ml_tuned.yaml`, so `invopt tune` is not
needed. It reruns the random search: 69 settings, about 5 hours of fitting.

## 3. Lead time and review period (optional)

Each scenario is a full refit, so two more backtests per scenario (`lead_1`, `lead_3`,
`lead_7`, `weekly_review`). `invopt frontier` reads every scenario that has both parts.

```bash
invopt backtest --ml --conformal --validation --scenario lead_7
invopt backtest --ml --conformal --holdout --scenario lead_7
invopt frontier
```

## 4. Ordering under a shared limit (optional)

```bash
invopt constrained --program             # validation: the limits come from it
invopt constrained --program --holdout   # test period, writes reports/constrained.md
invopt frontier                          # add the fine-grid comparison
```

The first run of a part stores the forecasts it replays (6 to 14 minutes each on
validation, ten of them) and plans the program, one linear program per day (about 70
minutes with `capacity.program.workers: 10`). The test period is shorter: about 6
minutes of forecasts and 25 of plans. Later runs fit nothing and take about a minute.

The table of section 8 of `reports/frontier.md` in steps of 0.01 needs the forecasts
this step stores. Without them `invopt frontier` writes the rest of the report.

## 5. Two more stores (optional)

```bash
invopt backtest --ml --validation --store TX_1
invopt backtest --ml --holdout --store TX_1
invopt constrained --store TX_1
invopt constrained --store TX_1 --holdout
invopt backtest --ml --validation --store WI_1
invopt backtest --ml --holdout --store WI_1
invopt constrained --store WI_1
invopt constrained --store WI_1 --holdout
invopt stores
```

Allow about a minute per backtest and 5–17 minutes per `constrained` run. Check the final command for omitted stores or incompatible constraint settings. [Compare with the published tables.](../reports/stores.md)

## 6. The closed loop (optional)

```bash
invopt censored --ml             # validation: the service levels come from it
invopt censored --ml --holdout   # test period; writes reports/censored.md
```

It needs worker processes (`censored.workers`): about 4 hours with 12 workers for the
validation part and 90 minutes with 8 for the test period. A worker holds about 1.3 GB.

## 7. Advisor evaluation

Read the [benchmark report](../reports/agent_evaluation.md) before running the evaluator. Replaying the [three examples](../reports/agent_sessions/examples/README.md) works offline. Running the benchmark requires the M5 input files and stored validation results, including the constrained forecasts for allocation cases.

`invopt agent-eval` defaults to the development set. Use `invopt agent-eval --set frozen` for the 26 cases. Without `--max-usd` the evaluator checks cases and scores available local runs without calling an LLM. It can rewrite the report even when local logs are incomplete. The three example transcripts are insufficient to recover the published counts.

A new live run requires the `agent` extra, account credentials and a spending limit. The recorded second version cost an estimated $3.49 for 52 model sessions. Costs and answers can vary on reruns.

## What reproduces exactly

- **Report commands.** `invopt compare`, `invopt frontier`, `invopt constrained`,
  `invopt stores` and the report of `invopt censored` were run again from the stored
  totals and wrote every report, table and figure byte for byte.
- **Refits on the same machine.** A rerun reproduced every stored total to the last
  digit. Seeds are fixed.
- **Refits on another machine.** LightGBM is fitted the same way for any number of
  threads. XGBoost with row subsampling is not: its fit depends on the number of
  threads, and `forecast.ml_threads` is left to the library by default. On a machine
  with another core count the `xgb_*` rows can differ in late digits. Set
  `forecast.ml_threads` to a fixed number to make runs comparable across machines.
- **Stored totals are in single precision**, which is where "to the last digit" ends.
- **Dependencies** are given as lower bounds in `pyproject.toml`, not pinned. The later
  runs (the closed loop, the two other stores, service fixed in advance) were made with
  Python 3.11, numpy 2.4, pandas 3.1, LightGBM 4.7, XGBoost 3.2 and scikit-learn 1.9. On
  that machine the report commands reproduced the reports of the first machine byte for
  byte, and the full refits of the main comparison were not repeated there.

A run with fewer methods than the stored one (for example a backtest without `--ml`)
does not lose the earlier totals: they are kept next to the new file as
`*.previous.npz`.

## Other commands

| Command | What it does |
|---|---|
| `invopt run` | One baseline end to end: forecast, policy, simulation, metrics (seconds) |
| `invopt backtest` | The classical baselines on six rolling validation folds (about 80 seconds) |
| `invopt m5 --ml --all-stores` | The M5-style side evaluation: 28-day daily forecasts, WRMSSE and WSPL |
| `invopt agent`, `invopt app` | The advisor; see [ADVISOR.md](ADVISOR.md) |

Add `--synthetic` to any command that reads data to run it on the synthetic set of
`invopt synthetic` (`data/synthetic`), with its reports in `reports/synthetic/`. The
notebooks need the real data and `pip install -e ".[dev,notebooks]"`.

Settings live in `configs/default.yaml`, with a comment on every key.

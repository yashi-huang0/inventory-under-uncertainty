# Repository instructions

Inventory optimization under forecast uncertainty, on the public M5 data. Each
forecasting configuration is scored twice: as a forecast (pinball loss, coverage) and as
a decision (stock, cost, fill rate) after its quantiles drive the same ordering policy in
the same simulator. Start with `README.md`; the setup is in `docs/METHODOLOGY.md` and
the findings in `docs/RESULTS.md`.

## Hard rules

- **Public data and published, standard methods only.** The repository is independent
  of any other research of its author. Do not add data, code or figures from elsewhere.
- **Never commit data or credentials.** `data/` and `kaggle.json` are in `.gitignore`.
  The M5 data is downloaded by script.
- **Do not put results in the README or the docs that the code has not produced.**
  Numbers come from `reports/`. After a report is written again, check the README and
  `docs/RESULTS.md` against it.
- **Choose and tune on the validation part only.** The test period is for reported
  results. Nothing of a procedure whose test result has been read is changed afterwards.
- **A live run of the advisor costs money.** Ask before one, and never put a session
  into the repository that did not come from a real run.

## Environment

Windows is the development machine; there is no `make`. Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,data]"      # add ml for the reports' figures, agent for the advisor

invopt synthetic                  # small synthetic set in data/synthetic; never touches data/raw
invopt run --synthetic            # one baseline end to end on it; reports in reports/synthetic/
pytest -q                         # about 5 minutes
ruff check . ; ruff format .
```

`--synthetic` works on every command that reads data. `invopt synthetic --overwrite`
replaces an earlier synthetic set. The commands for the real results, with run times,
are in `docs/REPRODUCING.md`.

| Command | What it does |
|---|---|
| `invopt download` | The M5 data from Kaggle into `data/raw` |
| `invopt backtest [--ml] [--conformal] [--validation \| --holdout] [--scenario S] [--store S]` | Scores forecasters as forecasts and as decisions; keeps totals by week and item |
| `invopt tune` | Random search for the machine learning forecasters; writes `configs/ml_tuned.yaml` |
| `invopt compare` | `reports/model_comparison.md` from stored totals; fits nothing |
| `invopt frontier` | `reports/frontier.md` and figures from stored totals; fits nothing |
| `invopt constrained [--program] [--holdout] [--store S]` | Ordering under a shared limit; `reports/constrained.md` |
| `invopt stores` | The stores side by side; `reports/stores.md`; fits nothing |
| `invopt censored [--ml] [--holdout]` | The closed loop; `reports/censored.md` and its figure |
| `invopt m5 [--ml] [--all-stores]` | M5-style side evaluation (WRMSSE, WSPL) |
| `invopt agent --item ID \| --ask "..." \| --replay FILE` | The advisor: fixed rule, agent, replay |
| `invopt agent-eval [--set frozen] [--max-usd N]` | The advisor's benchmark; calls a model only with `--max-usd` |
| `invopt app` | The advisor as a Streamlit page |
| `invopt train \| predict \| replenish \| monitor` | The operations demonstration: a model kept on disk, orders from it with no fit, checks (`docs/OPERATIONS.md`) |

On a machine whose text encoding is not UTF-8, set `$env:PYTHONUTF8 = '1'` before
`jupyter execute`. The `invopt` commands and the tests do not need it.

## Layout

```
configs/            default.yaml (every key commented), ml_tuned.yaml, conformal_study.yaml
src/invopt/
  data.py           download, load and validate M5; the synthetic generator
  simulate.py       periodic-review simulator with lost sales
  forecast/         the forecaster interface, baselines, machine learning models, conformal
                    calibration, the arms of the closed loop, the M5 side evaluation
  policy/           order-up-to, rules without a forecast, rules under a shared limit,
                    the program over scenarios, the closed loop
  evaluate.py, backtest.py, bootstrap.py     metrics, the runner, intervals
  compare.py, frontier.py, constrained.py, censored.py, stores.py   analyses and reports
  agent/            the advisor: workspace, tools, loop, claims, benchmark, replay, page
  serving/          the operations demonstration: bundles, batch orders, monitoring
  eda/              exploratory analysis functions used by the notebooks
  cli.py            the `invopt` command
tests/              simulator invariants, leakage tests, end-to-end runs, the advisor with a
                    scripted client; agent_cases.yaml holds the benchmark cases
docs/               METHODOLOGY, RESULTS, SHARED_LIMIT, CLOSED_LOOP, ADVISOR, REPRODUCING,
                    OPERATIONS, TIME_BOUNDARIES
reports/            generated reports and tables; reports/figures for the README
notebooks/          presentation only; logic belongs in src/
```

Stored totals (`reports/*_cells.npz`), stored forecasts (`reports/forecasts/`), runs on
synthetic data (`reports/synthetic/`) and saved advisor sessions are not committed.

## Conventions

**Code**

- Arrays are `(days, items)`. Row `t` is day `t`.
- Simulator timing: receive, then order, then demand. An order placed on day `t` is first
  available for the demand of day `t + lead_time`. Read the docstring in `simulate.py`
  before changing anything there.
- A forecaster has the interface of `forecast/base.py`:
  `forecaster(history, test_start, horizon, taus)` returns quantiles of shape
  `(len(taus), test days, items)` of protection-interval demand, as floats. Rounding to
  whole units happens in `policy.base_stock.levels_from_quantiles`.
- A forecast for day `t` reads rows before `t` only. Every new forecaster gets a leakage
  test: one call to `assert_no_lookahead`. Register it in `forecast.FACTORIES`.
- A rule under a shared limit sees stock and stored quantiles, never demand, and returns
  whole units. It gets the tests of `tests/test_policy_allocate.py`.
- An arm of the closed loop is a name in `forecast.censored.ARMS`. Shown the demand, the
  closed loop must give the open-loop run to the last digit.
- A tool of the advisor reads through `Workspace` only, fits no model, gives every
  estimate with its interval, and raises `ToolError` with a message the model can act
  on. A tool that returns figures gets a builder in `claims.BUILDERS`.
- The serving layer calls the forecaster, the features, the allocation rules and the
  simulator of the repo and adds none of its own. A reloaded bundle must give the
  in-memory `fit_once` forecaster to the last digit. It runs on synthetic data or a
  replay: never describe it as deployed.
- No test calls the Anthropic API. The loop is tested with the scripted client of
  `tests/test_agent_loop.py`.
- Every forecaster, policy and tool gets tests. Type hints and short docstrings on public
  functions. Line length 100.

**Experiments**

- Report a difference between methods with its interval. When the interval of a paired
  difference includes zero, the two are not ranked, and "not told apart" is not "equal".
- Rank decisions by stock at a matched fill rate, or with each method at the level it
  takes on validation. Never by cost at one shared nominal level.
- A matched fill rate is read after the fact. Say so, and keep it apart from a service
  level fixed in advance (section 8 of `reports/frontier.md`).
- A limit is `theta` times the base of the validation part; report against `theta`,
  never at one value.
- Costs are applied to stored totals, so a new cost setting needs `invopt compare` and
  `invopt frontier` only. A change of costs, level or limit needs `invopt constrained`
  again.
- Stores other than `CA_1` are a check: nothing is tuned or chosen there, differences
  are paired inside a store, and no number is pooled over stores.
- The frozen set of the advisor's benchmark is run once per version of the prompt, the
  tools and the cases. Work on the prompt goes through the development set. A case that
  was run and read before carries `seen`; its later counts are a rerun, not a gain.

**Wording**

- Gains are simulated, under assumed costs, lead times and limits: never a saving of a
  retailer. Recorded sales are the replayed reference demand, not latent demand.
- The 21 "methods" are forecasting configurations: a model with a quantile rule.
- Fill rates are in units unless a table says value.
- Of the advisor, say whether a thing is built, tested, run live or evaluated. Its
  spending limit is a stopping control, not a cap. Its claim check is of claims, not of
  the prose of an answer. The benchmark does not show that the validator improves
  reliability.
- The test period has been read nine times; `docs/METHODOLOGY.md` lists them. Add to the
  list when it is read again.

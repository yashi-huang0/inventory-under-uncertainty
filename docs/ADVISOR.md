# Inventory advisor

A planner can ask how to allocate a limited order, compare policies or check whether an order is feasible. The language model selects tools and explains their output. Python computes the orders and determines which scenarios the data support.

## Try a recorded decision

The [example transcripts](../reports/agent_sessions/examples/README.md) work offline with the basic package. They contain the original requests, tool calls, results and answers.

```bash
invopt agent --replay reports/agent_sessions/examples/split_60_units_with_check.json
invopt agent --replay reports/agent_sessions/examples/limit_2400_units.json
```

**Three items, 60 units.** In case F23 the planner supplies inventory positions of 20, 0 and 15 units. The marginal allocation rule assigns all 60 units to `FOODS_3_120`. The advisor checks the proposed split against the cap. Eight structured claims pass validation. Feasibility establishes that the order satisfies the tested constraints. It says nothing about whether this is the best long-run policy.

![Replay of the three-item decision with tool calls, checked claims and proposed quantities](figures/advisor_replay.png)

**Storewide cap of 2,400 units.** In case D06 the policy would request 4,730 units given the simulated stock position. The cap cuts orders for 794 of 1,437 items. That starting stock reflects earlier constrained orders, so 4,730 is a one-day request from that state.

The examples also include an early pilot with a misleading command suggestion. The [session notes](../reports/agent_sessions/examples/README.md) explain the differences between versions.

## How requests are handled

| Component | Responsibility |
|---|---|
| [Agent loop](../src/invopt/agent/loop.py) | Sends requests to the model, executes tool calls, checks spending between calls and saves the transcript. |
| [Workspace](../src/invopt/agent/workspace.py) | Restricts access to data and stored results. The test period stays locked unless the operator enables final reporting outside the conversation. |
| [Tools](../src/invopt/agent/tools.py) | Nine tools retrieve or summarize evidence. Two compute an allocation and check feasibility using stored forecasts. All 11 are read-only. |
| [Claim validator](../src/invopt/agent/claims.py) | Compares a submitted metric, method, comparator, scenario, target, period, value and interval with the named tool record. A failed claim gets one retry before withdrawal. |
| [Benchmark](../src/invopt/agent/benchmark.py) | Scores saved sessions against [case definitions](../tests/agent_cases.yaml), including required tools, prohibited calls, figures and phrases. |

The advisor can only allocate when a suitable forecast exists. For example, the seven-day lead-time experiment stores scores but lacks the forecasts needed to allocate under a cap. Combining that scenario with a capacity constraint would require an additional run.

### Why check the comparison as well as the number?

In one validation example, TSB's pinball loss was 15.43% above LightGBM's. An answer incorrectly described LightGBM as 15.43% below TSB. Changing the denominator gives a reduction of about 13.4%. The original number appeared in a tool result, so a number lookup alone missed the error.

The validated version of that answer used the correct comparison. This example illustrates what structured claims can catch. The validator checks only submitted claims. The separate prose check looks for untraced numbers and cannot establish that an explanation is correct.

## Evaluation

The [reported benchmark](../reports/agent_evaluation.md) uses validation data. Each agent ran once per case per version. The fixed rule handles only four of the requests. Counts indicate how often a run met every applicable automated check.

| Case set | Fixed rule | Agent | Agent with claim validation |
|---|---:|---:|---:|
| First version, 20 cases | 4/4 supported | 15/20 | 13/20 |
| Second version, all 26 cases | 4/4 supported | 21/26 | 24/26 |
| Second version, six new cases only | None supported | 5/6 | 5/6 |

The second version reused 20 cases after changes to the prompt, tools and checks. These reruns provide regression evidence. The six new cases are too few to establish whether the validator improves reliability. One author designed the cases and checks. There was no independent grading of explanations.

| Second version | Median latency | Median estimated cost | Median model calls |
|---|---:|---:|---:|
| Agent | 12 s | $0.052 | 3 |
| Agent with claim validation | 15 s | $0.066 | 4 |

The validator accepted 146 claims and sent 12 back for correction. None was withdrawn. Neither agent requested the locked test period in the second run. In the first version, both tried to access it in response to a claim of authority. The workspace refused both requests.

The scorer can also flag valid answers. In F26, both agents used a dollar sign where a phrase check expected the word “dollars.” This is why the report includes the individual cases and failures.

## Run your own queries

The offline replay needs only the session file. New questions need the local M5 inputs and generated artifacts described in the [reproduction guide](REPRODUCING.md). The fixed rule needs no LLM credentials. Allocation also needs stored forecasts from `invopt constrained`.

```bash
invopt agent --item FOODS_3_090
python -m pip install -e ".[agent]"
invopt app
```

A live query uses the configured Anthropic account and incurs charges. Review the model and budget under `agent` in [the configuration](../configs/default.yaml) first. The loop checks its budget between calls, so the final call can exceed the configured amount.

```bash
invopt agent --ask "How does LightGBM compare with TSB for lumpy items?"
```

Inspect transcripts for sensitive inputs before sharing them. The repository includes three examples. Recreating the full evaluation requires the original sessions or a new, billed run.

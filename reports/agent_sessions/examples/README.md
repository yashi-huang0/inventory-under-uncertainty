# Recorded sessions of the advisor

Three real sessions, kept so the advisor can be seen at work with no key, no data and no
paid call. Each file is the transcript as the loop saved it, byte for byte.

```bash
invopt agent --replay reports/agent_sessions/examples/split_60_units_with_check.json
```

`invopt app` shows the same sessions on its Replay tab.

| File | Made | Request | Claims |
|---|---|---|---|
| `split_60_units_with_check.json` | 2026-12-17, benchmark case F23, agent with the validator | Three items with stock on hand, 60 units to order today: how to split them? | 8, all accepted |
| `limit_2400_units.json` | 2026-12-17, benchmark case D06, agent with the validator | All items together may order at most 2,400 units on the latest day | 3, all accepted |
| `pilot_lead_time_7_days.json` | 2026-12-16, the first live run | A lead time of 7 days instead of 2: how much more stock for a 95% fill rate, and does LightGBM still beat TSB? | 12, all accepted |

Notes:

- The first two were made with the current prompt and tools. Every tool call in them was
  run again on the stored results and returned the saved result.
- The answer of the first says a price is "about three times" another: a rounding in
  prose, which the checks of claims do not cover.
- The pilot session is kept as a record of an earlier prompt. Its answer divides two
  figures itself and names a command for per-item levels that the command does not give.
  The prompt has ruled out both since. It is not a model answer.
- A transcript names the commit the code was at. The code that ran had changes that were
  not in that commit. The replay of the first two says so in its header; the transcript
  of the pilot predates that field and does not.

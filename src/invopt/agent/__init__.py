"""An advisor on top of the repo: tools over stored results, and a model that chooses them.

Three layers, each usable without the one above it:

* ``workspace`` and ``tools``: plain functions over the data, the stored backtest totals
  and the stored forecasts. No language model, no model fit.
* ``tools.advise``: the same functions in a fixed order, as a rule that needs no key.
* ``loop``: the functions offered to Claude as tools, on the Messages API.

Nothing here fits a forecaster or reads the test period unless it is asked to in so many
words (``Workspace.allow_test``).
"""

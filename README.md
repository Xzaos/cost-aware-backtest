# cost-aware-backtest

A backtesting study with an honest punchline: it finds the transaction-cost level
at which a real signal stops being profitable.

## What it does
Implements a 12-1 month cross-sectional momentum signal, then applies a realistic
cost stack — commission, half-spread, and Almgren-style square-root market impact
— and sweeps the cost level to locate the breakeven: the multiplier (and approximate
round-trip bps) at which net Sharpe hits zero.

## Headline result
Gross Sharpe: +0.036 (a real but modest edge). Net Sharpe at realistic daily-rebalance
costs: -0.078 — the edge is fully consumed by transaction costs. Breakeven occurs at
just 0.32x current cost assumptions (~2bps round-trip), meaning the strategy only
works in an unrealistically cheap trading environment. Rebalancing every 10 days
instead of daily cuts turnover roughly in half and rescues the strategy to a net
Sharpe of +0.104 — slower trading wins once costs are accounted for.

## Why this matters
A gross equity curve is marketing. Net-of-impact survival is the research question.
This study is built to fail honestly, and it does — then shows the lever (holding
period) that actually fixes it.

## Run
```bash
pip install -e .
python examples/run.py
```

## Failure modes & assumptions
- The square-root impact law is a standard approximation; true impact is venue- and
  regime-dependent. eta is a tunable assumption, stated explicitly.
- ADV and volatility are synthetic (GBM-based); the interface is swappable for a
  real data loader behind the same contract.
- Signals are lagged one day to avoid lookahead; no intraday fills are modeled.
- breakeven_bps is an approximation since impact cost is non-linear in trade size;
  it is a useful intuition number, not an exact threshold.

## Method note
Market impact follows Almgren-Chriss square-root scaling in traded notional relative
to ADV, separating temporary cost paid from the conceptual permanent component.

# ProjectR

A regime-adaptive long/short ETF strategy I designed under 00Capital. It sorts the market into six regimes, picks and sizes ETFs cross-sectionally, and rebalances itself every week on Alpaca paper trading.

The most useful thing this project produced is a bug report about itself. Walk-forward testing caught a same-day lookahead in my backtest engine that had inflated the Sharpe from about 1.4 to a real 0.69. This repo reports the honest number.

| | |
|---|---|
| Status | Paper trading on Alpaca, rebalanced every Friday with no manual steps. No real capital |
| Causal out-of-sample Sharpe | **0.69** (metric of record) |
| Estimated Sharpe net of costs | about 0.5 |
| Max drawdown | about -12% |
| Public page | [00cap.com/strategy](https://00cap.com/strategy) |

## How it works

1. **Regime.** Each week the market is classified into one of six states: {bullish, bearish, sideways} x {low vol, high vol}. Transitions are smoothed so the book doesn't whipsaw at a boundary.
2. **Signal.** Multi-horizon momentum (21 to 252 trading days), with the lookback mix set by regime. A soft direction gate penalises names trending the wrong way instead of excluding them outright.
3. **Selection.** An XGBoost + LightGBM ensemble scores names cross-sectionally on features chosen to be orthogonal to momentum: regime duration, regime transition probability, Bollinger z-score, volatility acceleration, cross-sectional rank, distance from the 52-week high, and correlation to the leader.
4. **Portfolio.** Long the top composite scores, short the bottom, with gross exposure set by regime and positions capped at 5% of average daily volume.
5. **Risk.** A VIX-based tail-hedge overlay scales exposure down under stress.

Exact thresholds, weights and the ticker list stay private.

## Validation

- Walk-forward out-of-sample testing
- Purged k-fold cross-validation with a 21-day embargo for the ML layer, because overlapping labels leak across ordinary folds
- 1,000-path block-bootstrap Monte Carlo
- Factor decomposition and crisis-period analysis (2008, 2020, 2022)
- A shuffled-data control: run the whole strategy on randomised prices, where a correct engine should score about zero

## The lookahead bug

Friday's target weights were computed from Friday's close and then credited with Friday's own return. Live trading can't do that. Under causal timing the out-of-sample Sharpe fell from roughly 1.25–1.42 to 0.69. The shuffled-data control confirmed it: the buggy engine scored about 1.44 Sharpe on pure noise.

I kept both numbers on record and judge every change against the causal one. Every figure this repo published before December 2026 came from the buggy engine and has been removed.

## What didn't work

- **Cross-asset expansion.** Adding bonds, gold, commodities, credit and the dollar (TLT, IEF, GLD, DBC, HYG, LQD, UUP and others) didn't survive causal out-of-sample testing. The momentum layer can't go long duration in a falling-rate market, so those sleeves added drag instead of diversification.
- **The first ML layer.** Built on features that overlapped with momentum, it made results worse. Rebuilt on orthogonal features it became a small risk-quality improvement and changed returns very little.
- **2019.** Underperformance traced back to regime misclassification.

What held up: the strategy did meaningfully better than SPY through the 2008, 2020 and 2022 drawdowns.

## Infrastructure

| Part | Detail |
|---|---|
| Execution | Alpaca paper trading API |
| Scheduling | Railway cron: rebalance Fridays about 3:50 pm ET, performance snapshot Sundays |
| Backend | Python + FastAPI on Railway, serving positions and the equity curve |
| ML and data | XGBoost, LightGBM, pandas, NumPy |
| Development | Implemented with Claude Code under my direction. Strategy design, research and validation calls were mine |

## Repo contents

| Path | What's there |
|---|---|
| [RESULTS.md](RESULTS.md) | The causal results and how to read them |
| [METHODOLOGY.md](METHODOLOGY.md) | Design and validation in more detail |
| [CHANGELOG.md](CHANGELOG.md) | How the system got here, starting from its predecessor ProjectV |
| [sample-code/](sample-code/) | Excerpts: performance metrics, block-bootstrap Monte Carlo, crisis analysis, factor decomposition, universe checks, ML features, weekly snapshot |

## Next

A rebuild of the quantitative core: an HMM regime model using filtered (not smoothed) state probabilities so it stays causal, GARCH volatility, and a proper risk model, while keeping the crisis behaviour.

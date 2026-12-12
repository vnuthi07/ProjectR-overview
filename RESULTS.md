# Results

All numbers here use causal timing: weights computed from Friday's close earn returns starting the next session.

| Metric | Value | Note |
|---|---|---|
| Out-of-sample Sharpe (walk-forward) | 0.69 | Metric of record |
| Sharpe net of transaction costs | about 0.5 | Estimate |
| Max drawdown | about -12% | |

Causal CAGR, causal Sortino and the paper-trading return since inception aren't published yet. I'd rather leave them out than estimate them.

## How to read it

- 0.69 is a modest Sharpe, and about 0.5 after costs is lower again. The strategy is worth running on paper to see whether that holds; it isn't a claim of an edge worth capital.
- The ML layer is a small risk-quality improvement, not a return engine.
- Crisis periods (2008, 2020, 2022) are where the strategy compared best with SPY.

## Removed numbers

Earlier versions of this repo showed a 1.25 Sharpe, 9.8% CAGR, 1.43 Sortino, 0.91 Calmar, 8.3% alpha and -10.8% max drawdown. All of them came from a backtest with a same-day lookahead (see the README). They are not results of this strategy.

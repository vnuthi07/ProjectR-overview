# Methodology

How ProjectR is built and tested. Parameter values, weights and the ticker list are private; the structure and the tests are here.

## 1. Universe

Liquid, mostly equity ETFs that Alpaca can trade long and short. Each run checks the universe for overlap and missing data before anything else happens.

## 2. Regime classification

Six states from two axes: trend direction ({bullish, bearish, sideways}) measured as return relative to same-horizon volatility, and volatility level ({low, high}). Allocation, lookbacks and gross exposure all depend on the state.

A transition smoother blends weights across a regime change so one noisy week doesn't flip the whole book. In a volatility spike the bearish posture applies immediately.

## 3. Signal

- Volatility-normalised momentum over 21, 63, 126 and 252 trading days.
- The weighting of those horizons depends on the regime: short windows matter more in sideways markets, long windows in trending ones.
- A soft direction gate adds a penalty for names trending against the regime. An earlier hard gate excluded too much of the universe.
- A composite cross-sectional score ranks names for the long and short books.

## 4. ML selection layer

- XGBoost and LightGBM, averaged, predicting each name's cross-sectional excess-return rank.
- Features chosen to carry information momentum doesn't: regime duration, regime transition probability, Bollinger z-score, volatility acceleration, cross-sectional rank, distance from the 52-week high, correlation to the leader.
- Trained with purged k-fold cross-validation and a 21-day embargo.
- It is blended into the momentum score as a quality filter. It earned its place only after the features were made orthogonal.

## 5. Portfolio and risk

- Long the top of the composite ranking, short the bottom; gross exposure and the size of the short book depend on the regime.
- Position size capped at 5% of average daily volume so fills are realistic.
- A VIX-based tail-hedge overlay scales exposure down when volatility signals stress. In backtests it reduced drawdown by about 2.8 percentage points.

## 6. Execution timing

Target weights are computed from Friday's close and filled at the next session. This is the rule the original engine broke (see below).

## 7. Validation

| Test | What it guards against |
|---|---|
| Walk-forward out-of-sample | Fitting to the whole history |
| Purged k-fold + 21-day embargo | Label leakage between ML folds |
| Block-bootstrap Monte Carlo (1,000 paths) | Reading too much into one historical path |
| Factor decomposition | Returns that are just market beta |
| Crisis-period analysis (2008, 2020, 2022) | Behaviour in the drawdowns that matter |
| Shuffled-data control | An engine that finds "edge" in noise |

### What the shuffled-data control caught

On randomised prices a correct engine scores a Sharpe near zero. The original engine scored about 1.44. The cause was same-day execution: Friday's weights were credited with Friday's return. With causal timing the out-of-sample Sharpe is 0.69. Both numbers stay on record, and the causal one is the only one used for decisions.

## 8. Rejected ideas

- **Cross-asset sleeves** (Treasuries, TIPS, gold, commodities, credit, the dollar, managed futures): none survived causal out-of-sample testing. Momentum can't hold long duration while rates fall, so the sleeves dragged.
- **Non-orthogonal ML features:** made results worse before the rebuild.

## 9. Limitations

- One backtest history, with crisis behaviour driven by a handful of episodes.
- Transaction costs are modelled, not measured; the net Sharpe of about 0.5 is an estimate.
- Regime detection lags turning points, which is what went wrong in 2019.

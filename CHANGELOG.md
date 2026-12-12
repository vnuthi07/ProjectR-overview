# Changelog

## Dec 2026: lookahead bug found and the repo rewritten
- Walk-forward testing and a shuffled-data control showed the backtest engine credited Friday's weights with Friday's own return. Causal out-of-sample Sharpe is 0.69 (about 0.5 net of costs), against roughly 1.25–1.42 as originally run.
- Removed every performance figure that came from the buggy engine, plus parameter values and sample code that exposed private thresholds.
- Tested cross-asset sleeves (bonds, gold, commodities, credit, dollar). None survived causal out-of-sample testing, so none were added.

## 2026: live paper trading
- Automated on Railway: Friday rebalance through the Alpaca paper API, Sunday performance snapshot.
- FastAPI service serving positions and the equity curve to the public page at 00cap.com/strategy.

## 2026: ProjectR built from scratch
- Rebuilt as a modular system specced across 16 phases.
- Added the six-state regime classifier, regime-adaptive momentum lookbacks, the soft direction gate, the XGBoost/LightGBM selection layer, the VIX tail hedge and regime transition smoothing.
- The short book was the largest single improvement during development.
- Rebuilt the ML layer on orthogonal features after the first version hurt results.

## Before: ProjectV (deprecated)
The first version. Its regime classifier was never wired in, its universes overlapped and its ML layer was never implemented, which is why ProjectR started over.

# Quant v2

Three isolated daily-rebalancing momentum/regime strategies, each running against its own Alpaca paper account. One strategy cannot see or liquidate another strategy's positions.

## Strategies

- **macro_regime_taa** (Strategy 1): SPY/QQQ/IWM/TLT/GLD/SHY. Switches between risk-on and risk-off assets based on SPY trend (200-day MA) and realized volatility. Weights by inverse volatility within the active regime.
- **volatility_managed_multi_asset** (Strategy 2): SPY/TLT/GLD/DBC/SHY. Inverse-volatility allocation, with assets excluded when their vol-of-vol exceeds its historical median (volatility regime filter).
- **cross_asset_momentum_v3** (Strategy 3): SPY/TLT/GLD/DBC/SHY. Monthly 12-month momentum with cross-asset confirmation signals (e.g., SPY momentum is reinforced by DBC, dampened by TLT).

All strategies fall back to SHY when no risk assets qualify. All are long-only.

## Credential Setup

Each strategy requires credentials for a **separate** Alpaca paper account. Three keys on the same account do not isolate positions. Backtests do not need Alpaca credentials; live scheduling and rebalancing do.

```powershell
$env:MODEL_1_ALPACA_API_KEY    = "..."
$env:MODEL_1_ALPACA_SECRET_KEY = "..."
$env:MODEL_2_ALPACA_API_KEY    = "..."
$env:MODEL_2_ALPACA_SECRET_KEY = "..."
$env:MODEL_3_ALPACA_API_KEY    = "..."
$env:MODEL_3_ALPACA_SECRET_KEY = "..."
```

Fallback names `STRATEGY_1_ALPACA_API_KEY` / `STRATEGY_1_ALPACA_SECRET_KEY` (and equivalents for 2 and 3) are also accepted.

## Commands

Install runtime dependencies:

```powershell
pip install -r requirements.txt
```

Run backtests and save gate results (required before live trading):

```powershell
python -m models.backtest_runner
```

Exits with code 2 if any strategy fails its gate: OOS Sharpe < 0.35, OOS drawdown worse than -20%, fewer than 2 profitable walk-forward windows, fewer than 126 out-of-sample trading days, or Sharpe above 2.5 (treated as an overfit/data-quality flag).

Backtests require network access to Yahoo Finance through `yfinance`. The bot stores yfinance cache files under `.yfinance_cache/` in this repo.

Start the live scheduler (rebalances at 15:50 ET Mon-Fri):

```powershell
python -m models.scheduler
```

The scheduler reads `reports/backtest_results.json` at each rebalance and skips all live trading if the gate file is missing, stale, incomplete, or failed. The weekday schedule is not exchange-calendar aware; holidays and early closes should be handled before using this beyond paper trading.

## Risk Controls

- Daily account stop: flattens all account positions if intraday P&L drops 5%.
- Peak drawdown stop: flattens all account positions and pauses for 7 days if equity falls 12% from peak.
- Max gross exposure: 90%. Max single-symbol weight: 40% (SHY exempt).
- Minimum order notional: $25.

This is paper-trading software only, not financial advice.

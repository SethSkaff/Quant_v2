from __future__ import annotations

from datetime import timedelta

import pandas as pd
import numpy as np

from .shared import StrategyConfig, build_result, download_close, normalize_long_only, now_et, rebalance_to_weights


CONFIG = StrategyConfig(2, "volatility_managed_multi_asset", ["SPY", "TLT", "GLD", "DBC", "SHY"])
RISK_ASSETS = ["SPY", "TLT", "GLD", "DBC"]
_MIN_LIVE_ROWS = 21 + 63 + 252 + 1


def signal_weights(close: pd.DataFrame) -> pd.DataFrame:
    missing = [symbol for symbol in CONFIG.universe if symbol not in close.columns]
    if missing:
        raise RuntimeError(f"{CONFIG.name}: missing close data for {', '.join(missing)}")
    close = close[CONFIG.universe].ffill().dropna()
    if len(close) < _MIN_LIVE_ROWS:
        raise RuntimeError(f"{CONFIG.name}: insufficient close history ({len(close)} rows)")
    ret = close[RISK_ASSETS].pct_change()
    realized_vol = ret.rolling(21, min_periods=15).std() * (252 ** 0.5)
    vol_of_vol = realized_vol.rolling(63, min_periods=42).std()
    threshold = vol_of_vol.rolling(252, min_periods=126).median().clip(lower=1e-9)
    allowed = vol_of_vol.shift(1) <= threshold.shift(1)
    safe_vol = realized_vol.shift(1).replace(0, np.nan)
    inv_vol = (1.0 / safe_vol).where(allowed)
    row_sum = inv_vol.sum(axis=1).replace(0, np.nan)
    weights = inv_vol.div(row_sum, axis=0).reindex(columns=CONFIG.universe, fill_value=0.0).fillna(0.0).astype(float)
    all_zero = weights.sum(axis=1) == 0
    weights.loc[all_zero, "SHY"] = 0.90
    return normalize_long_only(weights)


def latest_target_weights() -> pd.Series:
    close = download_close(CONFIG.universe, start=(now_et().date() - timedelta(days=700)).isoformat())
    return signal_weights(close).iloc[-1]


def run_backtest():
    close = download_close(CONFIG.universe)
    return build_result(CONFIG, close, signal_weights(close))


def rebalance_live() -> None:
    rebalance_to_weights(CONFIG, latest_target_weights())

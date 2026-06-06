from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from .shared import StrategyConfig, build_result, download_close, normalize_long_only, now_et, rebalance_to_weights


CONFIG = StrategyConfig(3, "cross_asset_momentum_v3", ["SPY", "TLT", "GLD", "DBC", "SHY"])
RISK_ASSETS = ["SPY", "TLT", "GLD", "DBC"]
_MIN_MONTHLY_ROWS = 14
CROSS_SIGNS = {
    "SPY": {"TLT": -1, "DBC": 1},
    "TLT": {"SPY": -1, "GLD": 1, "DBC": -1},
    "GLD": {"SPY": -1, "TLT": 1},
    "DBC": {"SPY": 1, "TLT": -1},
}

_MOM_MONTHS = 12          # lookback for 12-month momentum
_OWN_SIGNAL_WEIGHT = 0.6  # weight given to an asset's own momentum signal
_CROSS_SIGNAL_WEIGHT = 0.4  # weight given to the cross-asset confirmation signals


def _monthly_signal(close: pd.DataFrame) -> pd.DataFrame:
    monthly = close[RISK_ASSETS].resample("ME").last()
    if len(monthly.dropna()) < _MIN_MONTHLY_ROWS:
        raise RuntimeError(f"{CONFIG.name}: insufficient monthly close history ({len(monthly.dropna())} rows)")
    denom = monthly.shift(_MOM_MONTHS + 1).replace(0, pd.NA)
    momentum = monthly.shift(1) / denom - 1.0
    signal = pd.DataFrame(index=momentum.index, columns=RISK_ASSETS, dtype=float)
    for asset in RISK_ASSETS:
        own = np.sign(momentum[asset])
        cross = [
            direction * np.sign(momentum[other])
            for other, direction in CROSS_SIGNS[asset].items()
            if other in momentum.columns
        ]
        cross_avg = pd.concat(cross, axis=1).mean(axis=1) if cross else pd.Series(0.0, index=momentum.index)
        signal[asset] = _OWN_SIGNAL_WEIGHT * own + _CROSS_SIGNAL_WEIGHT * cross_avg
    return signal


def signal_weights(close: pd.DataFrame) -> pd.DataFrame:
    missing = [symbol for symbol in CONFIG.universe if symbol not in close.columns]
    if missing:
        raise RuntimeError(f"{CONFIG.name}: missing close data for {', '.join(missing)}")
    close = close[CONFIG.universe].ffill().dropna()
    monthly = _monthly_signal(close)
    daily_signal = monthly.reindex(close.index).ffill()

    positive = daily_signal.reindex(columns=RISK_ASSETS).gt(0).astype(float)
    weights = normalize_long_only(positive.reindex(columns=CONFIG.universe, fill_value=0.0))
    flat = positive.sum(axis=1) == 0
    weights.loc[flat] = 0.0
    weights.loc[flat, "SHY"] = 0.90
    return weights


def latest_target_weights() -> pd.Series:
    close = download_close(CONFIG.universe, start=(now_et().date() - timedelta(days=1000)).isoformat())
    return signal_weights(close).iloc[-1]


def run_backtest():
    close = download_close(CONFIG.universe, start="2017-01-01")
    return build_result(CONFIG, close, signal_weights(close))


def rebalance_live() -> None:
    rebalance_to_weights(CONFIG, latest_target_weights())

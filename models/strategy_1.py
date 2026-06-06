from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from .shared import StrategyConfig, build_result, download_close, normalize_long_only, now_et, rebalance_to_weights


CONFIG = StrategyConfig(1, "macro_regime_taa", ["SPY", "QQQ", "IWM", "TLT", "GLD", "SHY"])
RISK_ON = ["SPY", "QQQ", "IWM"]
RISK_OFF = ["TLT", "GLD", "SHY"]

_VOL_FLOOR = 0.005  # annualized; prevents inv_vol blow-up from near-zero realized vol
_VOL_RISK_OFF_THRESHOLD = 0.28
_MA_WINDOW = 200
_VOL_WINDOW = 21
_MOM_WINDOW = 126
_INV_VOL_WINDOW = 42
_MIN_LIVE_ROWS = max(_MA_WINDOW, _MOM_WINDOW, _INV_VOL_WINDOW) + 1
# 500 calendar days ≈ 357 trading days.  We need 200 (MA) + 42 (inv_vol) + 1 (shift) = 243 minimum.
# latest_target_weights() fetches 560 calendar days ≈ 400 trading days, which comfortably covers all windows.


def signal_weights(close: pd.DataFrame) -> pd.DataFrame:
    missing = [symbol for symbol in CONFIG.universe if symbol not in close.columns]
    if missing:
        raise RuntimeError(f"{CONFIG.name}: missing close data for {', '.join(missing)}")
    close = close[CONFIG.universe].ffill().dropna()
    if len(close) < _MIN_LIVE_ROWS:
        raise RuntimeError(f"{CONFIG.name}: insufficient close history ({len(close)} rows)")
    ret = close.pct_change()

    spy_trend = close["SPY"].shift(1) / close["SPY"].rolling(_MA_WINDOW, min_periods=_MA_WINDOW).mean().shift(1) - 1.0
    spy_vol = ret["SPY"].rolling(_VOL_WINDOW, min_periods=15).std().shift(1) * (252 ** 0.5)
    risk_off = (spy_trend < 0) | (spy_vol > _VOL_RISK_OFF_THRESHOLD)

    momentum = close.pct_change(_MOM_WINDOW).shift(1)

    raw_vol = ret.rolling(_INV_VOL_WINDOW, min_periods=30).std().shift(1) * (252 ** 0.5)
    raw_vol = raw_vol.where(raw_vol >= _VOL_FLOOR, _VOL_FLOOR)  # floor prevents extreme inv_vol spikes
    inv_vol = 1.0 / raw_vol.replace(0, pd.NA)

    score_full = (momentum.clip(lower=0.0) * inv_vol).reindex(columns=close.columns).fillna(0.0)

    score_off = score_full.copy()
    score_off[[c for c in close.columns if c not in RISK_OFF]] = 0.0
    score_on = score_full.copy()
    score_on[[c for c in close.columns if c not in RISK_ON]] = 0.0

    combined = pd.DataFrame(
        np.where(risk_off.values.reshape(-1, 1), score_off.values, score_on.values),
        index=close.index,
        columns=close.columns,
    )

    weights = normalize_long_only(combined)

    flat = weights.sum(axis=1) <= 0
    weights.loc[flat, "SHY"] = 0.90

    return weights.fillna(0.0)


def latest_target_weights() -> pd.Series:
    # 560 calendar days ≈ 400 trading days; covers MA-200 + inv_vol-42 + momentum-126 + shift buffer
    close = download_close(CONFIG.universe, start=(now_et().date() - timedelta(days=560)).isoformat())
    return signal_weights(close).iloc[-1]


def run_backtest():
    close = download_close(CONFIG.universe)
    return build_result(CONFIG, close, signal_weights(close))


def rebalance_live() -> None:
    rebalance_to_weights(CONFIG, latest_target_weights())

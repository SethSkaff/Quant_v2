"""Strategy A — Internal Bar Strength (IBS) Mean-Reversion Backtest.

Reference: Pagonidis (2013). "The Internal Bar Strength Indicator."
Universe  : SPY, QQQ, TLT, GLD  (daily OHLC via yfinance)
Signal    : IBS = (Close - Low) / (High - Low)
            Long at close when IBS < 0.20 (oversold).
            Flat (cash) otherwise — no shorting.
Exit      : Hold one day; re-evaluate IBS at next close.
Sizing    : Equal-weight across all tickers with active long signals.
Costs     : Round-trip slippage 0.10 % of notional per trade;
            commission ≈ $0.005/share (negligible vs slippage for ETFs,
            folded into TC rate below).
"""
from __future__ import annotations

import logging
import sys
import warnings
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# Allow running standalone:  python backtests/strategy_a_ibs.py
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from models.shared import (
    YFINANCE_CACHE_DIR,
    ensure_dirs,
    metrics,
    now_et,
    sharpe,
    annual_return,
    max_drawdown,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
STRATEGY_NAME = "ibs_mean_reversion"
UNIVERSE: list[str] = ["SPY", "QQQ", "TLT", "GLD"]
START_DATE = "2020-01-01"

IBS_LONG_ENTRY: float = 0.20   # enter long when IBS < this
IBS_EXIT: float = 0.80         # fully flat when IBS > this (IBS between 0.20-0.80 → stay flat)

# Transaction costs
COMMISSION_PER_SHARE: float = 0.005   # $ per share per side
SLIPPAGE_PCT: float = 0.0005          # 0.05 % one-way
# Round-trip cost applied per unit of portfolio turnover.
# Slippage dominates for liquid ETFs; commission ≈ $0.005/$300 ≈ 0.0017 % per side.
BACKTEST_TC: float = SLIPPAGE_PCT * 2 + 0.000017 * 2   # ≈ 0.1034 %

MIN_ORDER_NOTIONAL: float = 25.0

# Gate thresholds — must match shared.py's build_result() logic exactly
GATE_OOS_SHARPE_MIN: float = 0.35
GATE_OOS_MAXDD_FLOOR: float = -0.20   # drawdown must be *better* than this
GATE_WF_PROFITABLE_MIN: int = 2        # min walk-forward windows with positive ann. return
GATE_SHARPE_OVERFIT_MAX: float = 2.5

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _download_ohlc(start: str = START_DATE) -> dict[str, pd.DataFrame]:
    """Download OHLCV for all universe tickers.  Returns {col: DataFrame}."""
    ensure_dirs()
    yf.set_tz_cache_location(str(YFINANCE_CACHE_DIR))
    end = (now_et().date() + timedelta(days=1)).isoformat()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(
            UNIVERSE, start=start, end=end,
            auto_adjust=True, progress=False, threads=False,
        )
    if raw.empty:
        raise RuntimeError(f"{STRATEGY_NAME}: yfinance returned no data")

    result: dict[str, pd.DataFrame] = {}
    for col in ("Open", "High", "Low", "Close"):
        data = raw[col]
        if isinstance(data, pd.Series):
            data = data.to_frame(UNIVERSE[0])
        present = [t for t in UNIVERSE if t in data.columns]
        missing = [t for t in UNIVERSE if t not in data.columns]
        if missing:
            warnings.warn(f"{STRATEGY_NAME}: missing {col} data for {missing}", stacklevel=2)
        result[col] = data[present].ffill().dropna(how="all")

    return result


# ---------------------------------------------------------------------------
# Signal computation
# ---------------------------------------------------------------------------
def _compute_ibs(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
) -> pd.DataFrame:
    """IBS = (Close − Low) / (High − Low), clipped to [0, 1].  NaN on zero-range bars."""
    rng = (high - low).replace(0.0, np.nan)
    return ((close - low) / rng).clip(0.0, 1.0)


def _ibs_to_weights(ibs: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight long on tickers with IBS < entry threshold; flat otherwise."""
    long_mask = (ibs < IBS_LONG_ENTRY).astype(float)
    n_long = long_mask.sum(axis=1).replace(0.0, np.nan)
    return long_mask.div(n_long, axis=0).fillna(0.0)


# ---------------------------------------------------------------------------
# Backtest engine
# ---------------------------------------------------------------------------
def _returns_with_costs(close: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """
    Daily portfolio returns net of transaction costs.
    Signal fires at today's close → position effective from tomorrow's open
    (implemented as weights.shift(1) so return is the next calendar day's close-to-close).
    """
    w = weights.reindex(close.index).ffill().fillna(0.0)
    w_lag = w.shift(1).fillna(0.0)
    daily_ret = close.pct_change().fillna(0.0)
    gross = (w_lag * daily_ret).sum(axis=1)
    # Turnover: sum of absolute weight changes (captures both buys and sells)
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    costs = turnover * BACKTEST_TC
    return (gross - costs).rename(STRATEGY_NAME)


# ---------------------------------------------------------------------------
# Walk-forward & metrics
# ---------------------------------------------------------------------------
def _walk_forward_windows(returns: pd.Series, n: int = 3) -> list[dict[str, Any]]:
    """Split returns into n equal calendar-day windows; compute metrics per window."""
    idx = returns.index
    start, end = idx.min(), idx.max()
    total_days = (end - start).days
    chunk = total_days // n

    windows: list[dict[str, Any]] = []
    for i in range(n):
        ws = start + timedelta(days=i * chunk)
        we = (start + timedelta(days=(i + 1) * chunk)) if i < n - 1 else end
        chunk_ret = returns.loc[ws:we]
        m: dict[str, Any] = metrics(chunk_ret)
        label = str(ws.year) if ws.year == we.year else f"{ws.year}-{we.year}"
        m["window"] = label
        # n_trades = days where the portfolio was not fully in cash
        m["n_trades"] = int((chunk_ret.abs() > 1e-8).sum())
        windows.append(m)
    return windows


def _in_out_split(returns: pd.Series) -> tuple[pd.Series, pd.Series]:
    """OOS = last complete calendar year (skip current partial year)."""
    all_years = sorted(returns.index.year.unique())
    if len(all_years) >= 2:
        oos_year = all_years[-1]
        if oos_year == now_et().year:
            oos_year = all_years[-2]
        in_s = returns.loc[: f"{oos_year - 1}-12-31"]
        oos = returns.loc[f"{oos_year}-01-01":]
    else:
        split = int(len(returns) * 0.75)
        in_s = returns.iloc[:split]
        oos = returns.iloc[split:]
    return in_s, oos


def _gate_check(
    in_m: dict, oos_m: dict, wf: list[dict]
) -> tuple[bool, list[str]]:
    """Apply gate conditions identical to shared.py's build_result()."""
    reasons: list[str] = []
    if oos_m["n_days"] < 126:
        reasons.append(f"only {oos_m['n_days']} OOS trading days (need ≥ 126)")
    if oos_m["sharpe"] < GATE_OOS_SHARPE_MIN:
        reasons.append(
            f"OOS Sharpe {oos_m['sharpe']:.2f} < {GATE_OOS_SHARPE_MIN}"
        )
    if oos_m["max_drawdown"] < GATE_OOS_MAXDD_FLOOR:
        reasons.append(
            f"OOS max drawdown {oos_m['max_drawdown']:.1%} worse than "
            f"{GATE_OOS_MAXDD_FLOOR:.0%}"
        )
    n_profitable = sum(1 for w in wf if w.get("annual_return", 0) > 0)
    if n_profitable < GATE_WF_PROFITABLE_MIN:
        reasons.append(
            f"only {n_profitable}/3 WF windows profitable "
            f"(need ≥ {GATE_WF_PROFITABLE_MIN})"
        )
    for label, m in [("in-sample", in_m), ("OOS", oos_m)]:
        if m["sharpe"] > GATE_SHARPE_OVERFIT_MAX:
            reasons.append(
                f"{label} Sharpe {m['sharpe']:.2f} > {GATE_SHARPE_OVERFIT_MAX} "
                "(overfit flag)"
            )
    return not reasons, reasons


# ---------------------------------------------------------------------------
# Latest signal
# ---------------------------------------------------------------------------
def _latest_signal_str(ibs: pd.DataFrame) -> str:
    last = ibs.iloc[-1]
    date_str = ibs.index[-1].strftime("%Y-%m-%d")
    long_tickers = [t for t in ibs.columns if pd.notna(last.get(t)) and last[t] < IBS_LONG_ENTRY]
    flat_tickers = [t for t in ibs.columns if t not in long_tickers]

    parts = [f"[{STRATEGY_NAME}] IBS signals as of {date_str}:"]
    if long_tickers:
        parts.append(
            "LONG → "
            + ", ".join(f"{t} (IBS={last[t]:.3f})" for t in long_tickers)
        )
    if flat_tickers:
        parts.append(
            "FLAT → "
            + ", ".join(
                f"{t} (IBS={last[t]:.3f})" if pd.notna(last.get(t)) else f"{t} (IBS=n/a)"
                for t in flat_tickers
            )
        )
    if long_tickers:
        w_each = 1.0 / len(long_tickers)
        parts.append(
            f"Action: equal-weight long in {', '.join(long_tickers)} "
            f"({w_each:.0%} each) — enter at today's close."
        )
    else:
        parts.append("Action: fully in cash — no long signals today.")
    return "  |  ".join(parts)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_backtest() -> dict[str, Any]:
    """Run the IBS mean-reversion backtest.  Returns a results dict."""
    logger.info("%s: downloading OHLC data from %s …", STRATEGY_NAME, START_DATE)
    ohlc = _download_ohlc()
    high, low, close = ohlc["High"], ohlc["Low"], ohlc["Close"]

    ibs = _compute_ibs(high, low, close)
    weights = _ibs_to_weights(ibs)
    returns = _returns_with_costs(close, weights)

    in_s, oos = _in_out_split(returns)
    in_m = metrics(in_s)
    oos_m = metrics(oos)
    wf = _walk_forward_windows(returns)
    gate_passed, gate_reasons = _gate_check(in_m, oos_m, wf)

    # Count active-signal days as proxy for "trades" (portfolio changes)
    trade_days = int((returns.abs() > 1e-8).sum())

    return {
        "strategy_name": STRATEGY_NAME,
        "gate_passed": gate_passed,
        "gate_reasons": gate_reasons,
        "in_sample": in_m,
        "out_of_sample": oos_m,
        "walk_forward": wf,
        "latest_signal": _latest_signal_str(ibs),
        "n_total_trades": trade_days,
        "data_note": "yfinance daily OHLC (SPY, QQQ, TLT, GLD)",
    }


# ---------------------------------------------------------------------------
# Standalone
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    r = run_backtest()
    sep = "=" * 65
    print(f"\n{sep}")
    print(f"Strategy : {r['strategy_name']}")
    print(f"Gate     : {'PASS ✓' if r['gate_passed'] else 'FAIL ✗'}")
    if r["gate_reasons"]:
        for reason in r["gate_reasons"]:
            print(f"           — {reason}")
    print()
    for label, m in [("In-sample ", r["in_sample"]), ("OOS       ", r["out_of_sample"])]:
        print(
            f"{label}: Sharpe={m['sharpe']:+.2f}  AnnRet={m['annual_return']:+.1%}  "
            f"MaxDD={m['max_drawdown']:.1%}  WinRate={m['win_rate']:.0%}  Days={m['n_days']}"
        )
    print("\nWalk-forward windows:")
    for w in r["walk_forward"]:
        print(
            f"  {w['window']:12s} Sharpe={w['sharpe']:+.2f}  "
            f"AnnRet={w['annual_return']:+.1%}  MaxDD={w['max_drawdown']:.1%}  "
            f"Trades={w['n_trades']}"
        )
    print(f"\nLatest signal:\n  {r['latest_signal']}")
    print(sep)

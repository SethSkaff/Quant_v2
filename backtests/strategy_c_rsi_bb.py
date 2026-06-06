"""Strategy C — Volatility-Filtered RSI / Bollinger-Band Mean-Reversion Backtest.

Universe  : SPY, QQQ
Timeframe : 5-minute bars via Alpaca (primary).
            Daily OHLC via yfinance (fallback — annotated in output).
Signal    : Entry long  — RSI(3) < 10  AND  close < lower BB(20, 2σ).
            Exit        — RSI(3) > 90  (first bar after entry where RSI recovers).
Sizing    : Capital split equally between SPY and QQQ sub-books ($50 000 each).
            Only one position open per symbol at a time (no pyramiding).
Costs     : $0.005/share commission (entry + exit) + 0.05 % slippage each side.
            Min order notional: $25.
Capital   : $100 000 total ($50 000 per symbol).
"""
from __future__ import annotations

import logging
import os
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# Allow running standalone
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from models.shared import (
    YFINANCE_CACHE_DIR,
    ensure_dirs,
    metrics,
    now_et,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
STRATEGY_NAME = "rsi_bb_mean_reversion"
UNIVERSE: list[str] = ["SPY", "QQQ"]
START_DATE = "2020-01-01"

RSI_PERIOD = 3
RSI_OVERSOLD = 10.0     # entry threshold
RSI_EXIT = 90.0         # exit threshold

BB_PERIOD = 20
BB_STD = 2.0

CAPITAL_TOTAL: float = 100_000.0
CAPITAL_PER_SYMBOL: float = CAPITAL_TOTAL / len(UNIVERSE)   # $50 000

COMMISSION_PER_SHARE: float = 0.005
SLIPPAGE_PCT: float = 0.0005
MIN_ORDER_NOTIONAL: float = 25.0

GATE_OOS_SHARPE_MIN: float = 0.35
GATE_OOS_MAXDD_FLOOR: float = -0.20
GATE_WF_PROFITABLE_MIN: int = 2
GATE_SHARPE_OVERFIT_MAX: float = 2.5

ET_ZONE = "America/New_York"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------
def _get_alpaca_credentials() -> tuple[str, str] | None:
    pairs = [
        ("MODEL_1_ALPACA_API_KEY", "MODEL_1_ALPACA_SECRET_KEY"),
        ("STRATEGY_1_ALPACA_API_KEY", "STRATEGY_1_ALPACA_SECRET_KEY"),
    ]
    for key_env, secret_env in pairs:
        key = os.environ.get(key_env, "").strip()
        secret = os.environ.get(secret_env, "").strip()
        if key and secret:
            return key, secret
    return None


# ---------------------------------------------------------------------------
# Technical indicators
# ---------------------------------------------------------------------------
def _rsi(series: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder-smoothed RSI (equivalent to EWM com = period−1)."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).rename("rsi")


def _bollinger_bands(
    series: pd.Series, period: int = BB_PERIOD, n_std: float = BB_STD
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (upper, mid, lower) Bollinger Bands."""
    mid = series.rolling(period, min_periods=period).mean()
    std = series.rolling(period, min_periods=period).std()
    return mid + n_std * std, mid, mid - n_std * std


# ---------------------------------------------------------------------------
# Alpaca 5-min fetch
# ---------------------------------------------------------------------------
def _fetch_alpaca_5min(
    key: str, secret: str, symbols: list[str], start: str, end: str
) -> dict[str, pd.DataFrame]:
    """
    Fetch 5-min bars from Alpaca in annual chunks per symbol.
    Returns {symbol: DataFrame} or {} on failure.
    """
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    except ImportError:
        logger.warning("alpaca-py not installed; will use yfinance daily fallback.")
        return {}

    client = StockHistoricalDataClient(key, secret)
    result: dict[str, pd.DataFrame] = {}

    for sym in symbols:
        chunks: list[pd.DataFrame] = []
        start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        end_dt = datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        cursor = start_dt

        while cursor < end_dt:
            chunk_end = min(cursor + timedelta(days=365), end_dt)
            logger.info(
                "Fetching Alpaca 5-min %s: %s → %s",
                sym, cursor.date(), chunk_end.date(),
            )
            try:
                req = StockBarsRequest(
                    symbol_or_symbols=sym,
                    timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                    start=cursor,
                    end=chunk_end,
                    adjustment="split",
                )
                bars = client.get_stock_bars(req)
                df = bars.df
                if not df.empty:
                    if isinstance(df.index, pd.MultiIndex):
                        df = df.reset_index(level=0, drop=True)
                    chunks.append(df)
            except Exception as exc:
                logger.warning("Alpaca 5-min %s chunk %s failed: %s", sym, cursor.date(), exc)
            cursor = chunk_end

        if chunks:
            combined = pd.concat(chunks).sort_index()
            if combined.index.tz is None:
                combined.index = pd.DatetimeIndex(combined.index, tz="UTC").tz_convert(ET_ZONE)
            else:
                combined.index = combined.index.tz_convert(ET_ZONE)
            result[sym] = combined

    return result


# ---------------------------------------------------------------------------
# Trade extraction — 5-min Alpaca path
# ---------------------------------------------------------------------------
def _trades_from_5min(bars_dict: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """
    Scan 5-min bars bar-by-bar for each symbol.
    Entry: RSI(3) < 10 AND close < lower BB(20, 2σ) — go LONG.
    Exit:  RSI(3) > 90 — close long.
    Only one open position per symbol at a time.
    """
    all_trades: list[dict[str, Any]] = []

    for sym, df in bars_dict.items():
        df = df.sort_index()
        rsi_series = _rsi(df["close"])
        _, _, bb_lower = _bollinger_bands(df["close"])

        in_position = False
        entry_price_adj = 0.0
        entry_shares = 0
        entry_date: datetime | None = None

        for i in range(len(df)):
            ts = df.index[i]
            close = float(df["close"].iloc[i])
            rsi_val = float(rsi_series.iloc[i]) if not np.isnan(rsi_series.iloc[i]) else None
            bb_lo = float(bb_lower.iloc[i]) if not np.isnan(bb_lower.iloc[i]) else None

            if not in_position:
                if (
                    rsi_val is not None
                    and bb_lo is not None
                    and rsi_val < RSI_OVERSOLD
                    and close < bb_lo
                ):
                    # Apply slippage to entry (buy higher)
                    entry_slip = close * (1.0 + SLIPPAGE_PCT)
                    shares = max(0, int(CAPITAL_PER_SYMBOL / entry_slip))
                    if shares * entry_slip < MIN_ORDER_NOTIONAL:
                        continue
                    in_position = True
                    entry_price_adj = entry_slip
                    entry_shares = shares
                    entry_date = ts
            else:
                if rsi_val is not None and rsi_val > RSI_EXIT:
                    # Apply slippage to exit (sell lower)
                    exit_slip = close * (1.0 - SLIPPAGE_PCT)
                    commission = COMMISSION_PER_SHARE * entry_shares * 2
                    gross_pnl = (exit_slip - entry_price_adj) * entry_shares
                    net_pnl = gross_pnl - commission
                    trade_return = net_pnl / CAPITAL_TOTAL   # fraction of total capital

                    all_trades.append({
                        "symbol": sym,
                        "entry_ts": entry_date,
                        "exit_ts": ts,
                        "date": pd.Timestamp(ts.date()),
                        "entry_price": round(entry_price_adj / (1.0 + SLIPPAGE_PCT), 4),
                        "exit_price": round(exit_slip / (1.0 - SLIPPAGE_PCT), 4),
                        "shares": entry_shares,
                        "net_pnl": round(net_pnl, 4),
                        "trade_return": round(trade_return, 8),
                    })
                    in_position = False

        # Close any still-open position at end of data
        if in_position:
            last_close = float(df["close"].iloc[-1])
            exit_slip = last_close * (1.0 - SLIPPAGE_PCT)
            commission = COMMISSION_PER_SHARE * entry_shares * 2
            gross_pnl = (exit_slip - entry_price_adj) * entry_shares
            net_pnl = gross_pnl - commission
            trade_return = net_pnl / CAPITAL_TOTAL
            all_trades.append({
                "symbol": sym,
                "entry_ts": entry_date,
                "exit_ts": df.index[-1],
                "date": pd.Timestamp(df.index[-1].date()),
                "entry_price": round(entry_price_adj / (1.0 + SLIPPAGE_PCT), 4),
                "exit_price": round(exit_slip / (1.0 - SLIPPAGE_PCT), 4),
                "shares": entry_shares,
                "net_pnl": round(net_pnl, 4),
                "trade_return": round(trade_return, 8),
            })

    return all_trades


# ---------------------------------------------------------------------------
# Trade extraction — daily yfinance fallback
# ---------------------------------------------------------------------------
def _trades_from_daily(start: str = START_DATE) -> list[dict[str, Any]]:
    """
    Fallback: daily OHLC RSI(3) + BB(20, 2σ).
    Entry at close when RSI(3) < 10 AND close < lower BB.
    Exit at close when RSI(3) > 90.
    """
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

    all_trades: list[dict[str, Any]] = []

    for sym in UNIVERSE:
        if len(UNIVERSE) == 1:
            close_s = raw["Close"]
        else:
            if sym not in raw["Close"].columns:
                logger.warning("%s: no daily data for %s — skipping", STRATEGY_NAME, sym)
                continue
            close_s = raw["Close"][sym]

        close_s = close_s.ffill().dropna()
        rsi_series = _rsi(close_s)
        _, _, bb_lower = _bollinger_bands(close_s)

        in_position = False
        entry_price_adj = 0.0
        entry_shares = 0
        entry_date: Any = None

        for i in range(len(close_s)):
            ts = close_s.index[i]
            close = float(close_s.iloc[i])
            rsi_val = float(rsi_series.iloc[i]) if not np.isnan(rsi_series.iloc[i]) else None
            bb_lo = float(bb_lower.iloc[i]) if not np.isnan(bb_lower.iloc[i]) else None

            if not in_position:
                if (
                    rsi_val is not None
                    and bb_lo is not None
                    and rsi_val < RSI_OVERSOLD
                    and close < bb_lo
                ):
                    entry_slip = close * (1.0 + SLIPPAGE_PCT)
                    shares = max(0, int(CAPITAL_PER_SYMBOL / entry_slip))
                    if shares * entry_slip < MIN_ORDER_NOTIONAL:
                        continue
                    in_position = True
                    entry_price_adj = entry_slip
                    entry_shares = shares
                    entry_date = ts
            else:
                if rsi_val is not None and rsi_val > RSI_EXIT:
                    exit_slip = close * (1.0 - SLIPPAGE_PCT)
                    commission = COMMISSION_PER_SHARE * entry_shares * 2
                    gross_pnl = (exit_slip - entry_price_adj) * entry_shares
                    net_pnl = gross_pnl - commission
                    trade_return = net_pnl / CAPITAL_TOTAL

                    d = pd.Timestamp(ts.date()) if hasattr(ts, "date") else pd.Timestamp(ts)
                    all_trades.append({
                        "symbol": sym,
                        "entry_ts": entry_date,
                        "exit_ts": ts,
                        "date": d,
                        "entry_price": round(close, 4),
                        "exit_price": round(close, 4),
                        "shares": entry_shares,
                        "net_pnl": round(net_pnl, 4),
                        "trade_return": round(trade_return, 8),
                    })
                    in_position = False

        if in_position:
            last_ts = close_s.index[-1]
            last_close = float(close_s.iloc[-1])
            exit_slip = last_close * (1.0 - SLIPPAGE_PCT)
            commission = COMMISSION_PER_SHARE * entry_shares * 2
            gross_pnl = (exit_slip - entry_price_adj) * entry_shares
            net_pnl = gross_pnl - commission
            trade_return = net_pnl / CAPITAL_TOTAL
            d = pd.Timestamp(last_ts.date()) if hasattr(last_ts, "date") else pd.Timestamp(last_ts)
            all_trades.append({
                "symbol": sym,
                "entry_ts": entry_date,
                "exit_ts": last_ts,
                "date": d,
                "entry_price": round(last_close, 4),
                "exit_price": round(last_close, 4),
                "shares": entry_shares,
                "net_pnl": round(net_pnl, 4),
                "trade_return": round(trade_return, 8),
            })

    return all_trades


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _trades_to_daily_returns(
    trades: list[dict[str, Any]], start: str = START_DATE
) -> pd.Series:
    """Map trade returns (attributed to exit date) to a full trading-day series."""
    ensure_dirs()
    yf.set_tz_cache_location(str(YFINANCE_CACHE_DIR))
    end = (now_et().date() + timedelta(days=1)).isoformat()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spy_close = yf.download(
            "SPY", start=start, end=end,
            auto_adjust=True, progress=False, threads=False,
        )["Close"]
    if isinstance(spy_close, pd.DataFrame):
        spy_close = spy_close.iloc[:, 0]
    trading_days = pd.DatetimeIndex(spy_close.index).normalize()

    daily_ret = pd.Series(0.0, index=trading_days)
    for t in trades:
        d = pd.Timestamp(t["date"]).normalize()
        if d in daily_ret.index:
            daily_ret.loc[d] += t["trade_return"]

    return daily_ret.rename(STRATEGY_NAME)


def _walk_forward_windows(returns: pd.Series, n: int = 3) -> list[dict[str, Any]]:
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
        m["n_trades"] = int((chunk_ret.abs() > 1e-10).sum())
        windows.append(m)
    return windows


def _in_out_split(returns: pd.Series) -> tuple[pd.Series, pd.Series]:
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


def _gate_check(in_m: dict, oos_m: dict, wf: list[dict]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if oos_m["n_days"] < 126:
        reasons.append(f"only {oos_m['n_days']} OOS trading days (need ≥ 126)")
    if oos_m["sharpe"] < GATE_OOS_SHARPE_MIN:
        reasons.append(f"OOS Sharpe {oos_m['sharpe']:.2f} < {GATE_OOS_SHARPE_MIN}")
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


def _latest_signal_str(
    trades: list[dict[str, Any]], data_note: str
) -> str:
    """Describe current RSI/BB state from most recent data available."""
    ensure_dirs()
    yf.set_tz_cache_location(str(YFINANCE_CACHE_DIR))
    end = (now_et().date() + timedelta(days=1)).isoformat()
    parts = [f"[{STRATEGY_NAME}] Latest (daily data):"]
    for sym in UNIVERSE:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                raw = yf.download(
                    sym, start=(now_et().date() - timedelta(days=90)).isoformat(),
                    end=end, auto_adjust=True, progress=False, threads=False,
                )
            cl = raw["Close"]
            if isinstance(cl, pd.DataFrame):
                cl = cl.iloc[:, 0]
            cl = cl.ffill().dropna()
            rsi_now = float(_rsi(cl).iloc[-1])
            _, _, bb_lo = _bollinger_bands(cl)
            bb_lo_now = float(bb_lo.iloc[-1])
            close_now = float(cl.iloc[-1])
            date_str = cl.index[-1].strftime("%Y-%m-%d")
            below = close_now < bb_lo_now
            signal = (
                "ENTRY SIGNAL (RSI<10 & below lower BB)"
                if rsi_now < RSI_OVERSOLD and below
                else "EXIT SIGNAL (RSI>90)"
                if rsi_now > RSI_EXIT
                else "no signal"
            )
            parts.append(
                f"{sym} [{date_str}]: RSI(3)={rsi_now:.1f}, "
                f"price=${close_now:.2f} vs BB_lower=${bb_lo_now:.2f} → {signal}"
            )
        except Exception:
            parts.append(f"{sym}: could not compute live signal")
    parts.append(f"Data source: {data_note}")
    return "  |  ".join(parts)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_backtest() -> dict[str, Any]:
    """Run the RSI/BB mean-reversion backtest.  Returns a results dict."""
    creds = _get_alpaca_credentials()
    trades: list[dict[str, Any]]
    data_note: str

    if creds is not None:
        logger.info("%s: fetching Alpaca 5-min bars …", STRATEGY_NAME)
        end_str = (now_et().date() + timedelta(days=1)).isoformat()
        bars_dict = _fetch_alpaca_5min(*creds, symbols=UNIVERSE, start=START_DATE, end=end_str)
        if bars_dict and all(sym in bars_dict for sym in UNIVERSE):
            trades = _trades_from_5min(bars_dict)
            data_note = "Alpaca 5-min bars (RSI(3) + BB(20,2σ))"
        else:
            logger.warning(
                "%s: Alpaca data incomplete for %s; falling back to yfinance daily.",
                STRATEGY_NAME, UNIVERSE,
            )
            trades = _trades_from_daily()
            data_note = (
                "yfinance daily OHLC [APPROXIMATION — daily bars used "
                "instead of 5-min; fewer signals expected]"
            )
    else:
        logger.info(
            "%s: no Alpaca credentials — using yfinance daily fallback.", STRATEGY_NAME
        )
        trades = _trades_from_daily()
        data_note = (
            "yfinance daily OHLC [APPROXIMATION — daily bars used "
            "instead of 5-min; fewer signals expected]"
        )

    if not trades:
        # Return a zeroed-out result with gate failure rather than raising
        logger.warning("%s: no trades generated — check signal thresholds.", STRATEGY_NAME)
        empty_m: dict[str, Any] = {
            "sharpe": 0.0, "annual_return": 0.0, "max_drawdown": 0.0,
            "win_rate": 0.0, "n_days": 0,
        }
        return {
            "strategy_name": STRATEGY_NAME,
            "gate_passed": False,
            "gate_reasons": ["no trades generated"],
            "in_sample": empty_m,
            "out_of_sample": empty_m,
            "walk_forward": [],
            "latest_signal": _latest_signal_str([], data_note),
            "n_total_trades": 0,
            "data_note": data_note,
        }

    returns = _trades_to_daily_returns(trades)

    in_s, oos = _in_out_split(returns)
    in_m = metrics(in_s)
    oos_m = metrics(oos)
    wf = _walk_forward_windows(returns)
    gate_passed, gate_reasons = _gate_check(in_m, oos_m, wf)

    return {
        "strategy_name": STRATEGY_NAME,
        "gate_passed": gate_passed,
        "gate_reasons": gate_reasons,
        "in_sample": in_m,
        "out_of_sample": oos_m,
        "walk_forward": wf,
        "latest_signal": _latest_signal_str(trades, data_note),
        "n_total_trades": len(trades),
        "data_note": data_note,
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
    print(f"Data     : {r['data_note']}")
    print(f"Trades   : {r['n_total_trades']}")
    print(f"Gate     : {'PASS ✓' if r['gate_passed'] else 'FAIL ✗'}")
    if r["gate_reasons"]:
        for reason in r["gate_reasons"]:
            print(f"           — {reason}")
    print()
    for label, m in [("In-sample ", r["in_sample"]), ("OOS       ", r["out_of_sample"])]:
        print(
            f"{label}: Sharpe={m['sharpe']:+.2f}  AnnRet={m['annual_return']:+.1%}  "
            f"MaxDD={m['max_drawdown']:.1%}  WinRate={m['win_rate']:.0%}"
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

"""Strategy B — Overnight-Intraday Gap Reversal Backtest.

Reference: Della Corte & Kosowski — overnight / intraday return decomposition.
Universe  : SPY only
Signal    : If SPY gaps UP overnight (prev close → today open > +0.20 %) → SHORT.
            If SPY gaps DOWN overnight (< −0.20 %) → LONG.
Hold      : 9:30 AM open → 10:00 AM (≈ 30 minutes).
Data      : Alpaca 1-min historical bars (primary).
Fallback  : yfinance daily OHLC — gap uses (Open − prev Close); 30-min window
            approximated as Open-to-Close intraday return.  Results annotated.
Costs     : $0.005/share commission (both legs) + 0.05 % slippage one-way.
            Min order notional: $25.
Capital   : $100 000 single position (full allocation while in trade).
"""
from __future__ import annotations

import logging
import os
import sys
import warnings
from datetime import date, datetime, timedelta, timezone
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
STRATEGY_NAME = "overnight_gap_reversal"
SYMBOL = "SPY"
START_DATE = "2020-01-01"
GAP_THRESHOLD: float = 0.002   # 0.20 % — trigger gap fade
CAPITAL: float = 100_000.0    # starting notional

COMMISSION_PER_SHARE: float = 0.005
SLIPPAGE_PCT: float = 0.0005   # 0.05 % one-way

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
    """Try primary then fallback env-var pairs for Alpaca credentials."""
    pairs = [
        ("MODEL_1_ALPACA_API_KEY", "MODEL_1_ALPACA_SECRET_KEY"),
        ("STRATEGY_1_ALPACA_API_KEY", "STRATEGY_1_ALPACA_SECRET_KEY"),
    ]
    for key_env, secret_env in pairs:
        key = os.environ.get(key_env, "").strip()
        secret = os.environ.get(secret_env, "").strip()
        if key and secret:
            logger.debug("Using credentials from %s / %s", key_env, secret_env)
            return key, secret
    return None


# ---------------------------------------------------------------------------
# Alpaca 1-min data
# ---------------------------------------------------------------------------
def _fetch_alpaca_1min(key: str, secret: str, start: str, end: str) -> pd.DataFrame | None:
    """
    Fetch SPY 1-minute bars from Alpaca in annual chunks to stay within
    SDK pagination limits.  Returns a DataFrame indexed by ET timestamps,
    columns: open, high, low, close, volume.  Returns None on failure.
    """
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame
    except ImportError:
        logger.warning("alpaca-py not installed; falling back to yfinance daily data.")
        return None

    client = StockHistoricalDataClient(key, secret)
    start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt = datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc)

    chunks: list[pd.DataFrame] = []
    cursor = start_dt
    while cursor < end_dt:
        chunk_end = min(cursor + timedelta(days=365), end_dt)
        logger.info(
            "Fetching Alpaca 1-min SPY: %s → %s",
            cursor.date(), chunk_end.date(),
        )
        try:
            req = StockBarsRequest(
                symbol_or_symbols=SYMBOL,
                timeframe=TimeFrame.Minute,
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
            logger.warning("Alpaca chunk %s failed: %s", cursor.date(), exc)
        cursor = chunk_end

    if not chunks:
        return None

    combined = pd.concat(chunks).sort_index()
    # Ensure ET timezone
    if combined.index.tz is None:
        combined.index = pd.DatetimeIndex(combined.index, tz="UTC").tz_convert(ET_ZONE)
    else:
        combined.index = combined.index.tz_convert(ET_ZONE)
    return combined


# ---------------------------------------------------------------------------
# Trade extraction — Alpaca path (1-min bars)
# ---------------------------------------------------------------------------
def _trades_from_1min(bars_1m: pd.DataFrame) -> list[dict[str, Any]]:
    """
    For each trading day:
      • gap  = (9:30 open) / (prev day's last close) − 1
      • If |gap| > GAP_THRESHOLD: enter a fade position at the 9:30 open.
      • Exit at the first bar at or after 10:00 AM (use that bar's open).
    Returns list of trade dicts.
    """
    bars_1m = bars_1m.copy()
    bars_1m["_date"] = bars_1m.index.date

    daily_last_close = bars_1m.groupby("_date")["close"].last()
    dates = sorted(bars_1m["_date"].unique())
    trades: list[dict[str, Any]] = []
    prev_close: float | None = None

    for d in dates:
        day_bars = bars_1m[bars_1m["_date"] == d]

        # --- Entry bar: first bar of the session (ideally 9:30) ---
        open_bars = day_bars[
            (day_bars.index.hour == 9) & (day_bars.index.minute == 30)
        ]
        if open_bars.empty:
            open_bars = day_bars.head(1)
        if open_bars.empty or prev_close is None:
            prev_close = float(daily_last_close.get(d, prev_close or np.nan))
            continue

        entry_bar = open_bars.iloc[0]
        entry_raw = float(entry_bar["open"])

        gap = (entry_raw - prev_close) / prev_close
        prev_close = float(daily_last_close.get(d, entry_raw))

        if abs(gap) <= GAP_THRESHOLD:
            continue  # no signal today

        direction = -1 if gap > 0 else 1   # fade: short if gap up, long if gap down

        # --- Exit bar: first bar at or after 10:00 AM ---
        exit_bars = day_bars[
            (day_bars.index.hour > 10)
            | ((day_bars.index.hour == 10) & (day_bars.index.minute >= 0))
        ]
        if exit_bars.empty:
            exit_bars = day_bars.tail(1)
        exit_bar = exit_bars.iloc[0]
        exit_raw = float(exit_bar["open"])

        # --- Apply costs ---
        entry_price = entry_raw * (1 + direction * SLIPPAGE_PCT)   # worse for us
        exit_price = exit_raw * (1 - direction * SLIPPAGE_PCT)      # worse for us
        shares = max(0, int(CAPITAL / abs(entry_price)))
        if shares * abs(entry_price) < 25.0:
            continue

        commission = COMMISSION_PER_SHARE * shares * 2
        gross_pnl = direction * (exit_price - entry_price) * shares
        net_pnl = gross_pnl - commission
        trade_return = net_pnl / CAPITAL

        trades.append({
            "date": pd.Timestamp(d),
            "gap": round(gap, 6),
            "direction": direction,
            "entry_price": round(entry_raw, 4),
            "exit_price": round(exit_raw, 4),
            "shares": shares,
            "net_pnl": round(net_pnl, 4),
            "trade_return": round(trade_return, 8),
        })

    return trades


# ---------------------------------------------------------------------------
# Trade extraction — yfinance daily fallback
# ---------------------------------------------------------------------------
def _trades_from_daily(start: str = START_DATE) -> list[dict[str, Any]]:
    """
    Fallback: gap = (Open_t − Close_{t-1}) / Close_{t-1}.
    Trade: enter at Open, exit at Close of the same day.
    Note: this approximates the 30-min window with the full intraday session.
    """
    ensure_dirs()
    yf.set_tz_cache_location(str(YFINANCE_CACHE_DIR))
    end = (now_et().date() + timedelta(days=1)).isoformat()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(
            SYMBOL, start=start, end=end,
            auto_adjust=True, progress=False, threads=False,
        )
    if raw.empty:
        raise RuntimeError(f"{STRATEGY_NAME}: yfinance returned no data")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[["Open", "High", "Low", "Close"]].copy()
    df.index = pd.DatetimeIndex(df.index)
    df["prev_close"] = df["Close"].shift(1)
    df["gap"] = (df["Open"] - df["prev_close"]) / df["prev_close"]
    df = df.dropna()

    trades: list[dict[str, Any]] = []
    for ts, row in df.iterrows():
        gap = float(row["gap"])
        if abs(gap) <= GAP_THRESHOLD:
            continue
        direction = -1 if gap > 0 else 1
        entry_raw = float(row["Open"])
        exit_raw = float(row["Close"])

        entry_price = entry_raw * (1 + direction * SLIPPAGE_PCT)
        exit_price = exit_raw * (1 - direction * SLIPPAGE_PCT)
        shares = max(0, int(CAPITAL / abs(entry_price)))
        if shares * abs(entry_price) < 25.0:
            continue

        commission = COMMISSION_PER_SHARE * shares * 2
        gross_pnl = direction * (exit_price - entry_price) * shares
        net_pnl = gross_pnl - commission
        trade_return = net_pnl / CAPITAL

        trades.append({
            "date": pd.Timestamp(ts.date()) if hasattr(ts, "date") else pd.Timestamp(ts),
            "gap": round(gap, 6),
            "direction": direction,
            "entry_price": round(entry_raw, 4),
            "exit_price": round(exit_raw, 4),
            "shares": shares,
            "net_pnl": round(net_pnl, 4),
            "trade_return": round(trade_return, 8),
        })

    return trades


# ---------------------------------------------------------------------------
# Helpers shared by both paths
# ---------------------------------------------------------------------------
def _trades_to_daily_returns(
    trades: list[dict[str, Any]], start: str = START_DATE
) -> pd.Series:
    """
    Map trade returns to a full daily returns series (0.0 on non-trade days).
    Uses SPY trading calendar from yfinance as the date spine.
    """
    ensure_dirs()
    yf.set_tz_cache_location(str(YFINANCE_CACHE_DIR))
    end = (now_et().date() + timedelta(days=1)).isoformat()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spy_close = yf.download(
            SYMBOL, start=start, end=end,
            auto_adjust=True, progress=False, threads=False,
        )["Close"]
    if isinstance(spy_close, pd.DataFrame):
        spy_close = spy_close.iloc[:, 0]
    trading_days = pd.DatetimeIndex(spy_close.index).normalize()

    trade_ret = pd.Series(0.0, index=trading_days)
    for t in trades:
        d = pd.Timestamp(t["date"]).normalize()
        if d in trade_ret.index:
            trade_ret.loc[d] += t["trade_return"]

    return trade_ret.rename(STRATEGY_NAME)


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


def _latest_signal_str(trades: list[dict[str, Any]], data_note: str) -> str:
    """Describe what the strategy would do at tomorrow's open based on latest gap."""
    if not trades:
        return f"[{STRATEGY_NAME}] No historical trades found."
    last = max(trades, key=lambda t: t["date"])
    d = last["date"].strftime("%Y-%m-%d")
    gap_pct = last["gap"] * 100
    action = "SHORT (fade gap-up)" if last["direction"] == -1 else "LONG (fade gap-down)"
    return (
        f"[{STRATEGY_NAME}] Last signal ({d}): gap={gap_pct:+.2f}% → {action}  "
        f"entry=${last['entry_price']:.2f}  exit=${last['exit_price']:.2f}  "
        f"net P&L=${last['net_pnl']:.2f}  |  Data: {data_note}"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_backtest() -> dict[str, Any]:
    """Run the overnight gap-reversal backtest.  Returns a results dict."""
    creds = _get_alpaca_credentials()
    trades: list[dict[str, Any]]
    data_note: str

    if creds is not None:
        logger.info("%s: fetching Alpaca 1-min bars …", STRATEGY_NAME)
        end_str = (now_et().date() + timedelta(days=1)).isoformat()
        bars = _fetch_alpaca_1min(*creds, start=START_DATE, end=end_str)
        if bars is not None and len(bars) > 500:
            trades = _trades_from_1min(bars)
            data_note = "Alpaca 1-min bars (9:30 open → 10:00 AM exit)"
        else:
            logger.warning(
                "%s: Alpaca returned insufficient data; falling back to yfinance daily.",
                STRATEGY_NAME,
            )
            trades = _trades_from_daily()
            data_note = (
                "yfinance daily OHLC [APPROXIMATION — 30-min window "
                "replaced by full Open-to-Close intraday return]"
            )
    else:
        logger.info(
            "%s: no Alpaca credentials — using yfinance daily fallback.", STRATEGY_NAME
        )
        trades = _trades_from_daily()
        data_note = (
            "yfinance daily OHLC [APPROXIMATION — 30-min window "
            "replaced by full Open-to-Close intraday return]"
        )

    if not trades:
        raise RuntimeError(f"{STRATEGY_NAME}: no trades generated — check data source.")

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

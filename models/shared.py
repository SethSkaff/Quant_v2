"""Shared infrastructure for the Quant_v2 algorithmic trading system."""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

try:
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockLatestQuoteRequest
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest
except Exception:  # pragma: no cover
    StockHistoricalDataClient = None
    StockLatestQuoteRequest = None
    TradingClient = None
    OrderSide = None
    TimeInForce = None
    MarketOrderRequest = None


ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "runtime_state"
REPORT_DIR = ROOT / "reports"
LOG_DIR = ROOT / "trade_logs"
YFINANCE_CACHE_DIR = ROOT / ".yfinance_cache"

MAX_GROSS_EXPOSURE = 0.90
MAX_SYMBOL_WEIGHT = 0.40
MIN_ORDER_NOTIONAL = 25.0
TURNOVER_COST = 0.0007
DAILY_STOP_PCT = 0.05
PEAK_DRAWDOWN_STOP_PCT = 0.12

logger = logging.getLogger(__name__)

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class StrategyConfig:
    slot: int
    name: str
    universe: list[str]

    def __post_init__(self) -> None:
        if not _SAFE_NAME_RE.match(self.name):
            raise ValueError(
                f"StrategyConfig name {self.name!r} contains invalid characters; "
                "use only letters, digits, underscores, and hyphens."
            )

    @property
    def key_env(self) -> str:
        return f"MODEL_{self.slot}_ALPACA_API_KEY"

    @property
    def secret_env(self) -> str:
        return f"MODEL_{self.slot}_ALPACA_SECRET_KEY"

    @property
    def fallback_key_env(self) -> str:
        return f"STRATEGY_{self.slot}_ALPACA_API_KEY"

    @property
    def fallback_secret_env(self) -> str:
        return f"STRATEGY_{self.slot}_ALPACA_SECRET_KEY"


@dataclass
class BacktestResult:
    strategy: str
    start: str
    end: str
    in_sample: dict
    out_of_sample: dict
    walk_forward: list[dict]
    latest_weights: dict[str, float]
    gate_passed: bool
    gate_reasons: list[str]


def now_et() -> datetime:
    return datetime.now(ET)


def _safe_float(value: object, label: str) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Cannot convert {label} to float: {value!r}") from exc


def ensure_dirs() -> None:
    for path in (STATE_DIR, REPORT_DIR, LOG_DIR, YFINANCE_CACHE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def state_path(config: StrategyConfig) -> Path:
    ensure_dirs()
    return STATE_DIR / f"{config.name}.json"


def log_path(config: StrategyConfig) -> Path:
    ensure_dirs()
    return LOG_DIR / f"{config.name}.csv"


def read_state(config: StrategyConfig) -> dict:
    path = state_path(config)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Corrupt state file for {config.name}: {path}") from exc


def write_state(config: StrategyConfig, state: dict) -> None:
    path = state_path(config)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def log_trade(
    config: StrategyConfig,
    symbol: str,
    side: str,
    qty: float,
    price: float,
    order_id: str,
    status: str,
    note: str,
) -> None:
    path = log_path(config)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if not exists:
            writer.writerow([
                "timestamp", "strategy", "symbol", "side",
                "qty", "price", "order_id", "status", "note",
            ])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(), config.name,
            symbol, side, qty, price, order_id, status, note,
        ])


def credentials(config: StrategyConfig) -> tuple[str, str]:
    primary_key = (os.environ.get(config.key_env) or "").strip()
    primary_secret = (os.environ.get(config.secret_env) or "").strip()
    fallback_key = (os.environ.get(config.fallback_key_env) or "").strip()
    fallback_secret = (os.environ.get(config.fallback_secret_env) or "").strip()
    if primary_key or primary_secret:
        if not primary_key or not primary_secret:
            raise RuntimeError(
                f"Partial credential pair for {config.name}: set both {config.key_env} and {config.secret_env}."
            )
        return primary_key, primary_secret
    if fallback_key or fallback_secret:
        if not fallback_key or not fallback_secret:
            raise RuntimeError(
                f"Partial credential pair for {config.name}: set both "
                f"{config.fallback_key_env} and {config.fallback_secret_env}."
            )
        return fallback_key, fallback_secret
    raise RuntimeError(
        f"Missing credentials for {config.name}. Set {config.key_env}/{config.secret_env} "
        f"or {config.fallback_key_env}/{config.fallback_secret_env}."
    )


def trading_client(config: StrategyConfig):
    if TradingClient is None:
        raise RuntimeError("alpaca-py is not installed")
    key, secret = credentials(config)
    return TradingClient(key, secret, paper=True)


def data_client(config: StrategyConfig):
    if StockHistoricalDataClient is None:
        raise RuntimeError("alpaca-py is not installed")
    key, secret = credentials(config)
    return StockHistoricalDataClient(key, secret)


def validate_distinct_accounts(configs: list[StrategyConfig]) -> None:
    seen: dict[str, str] = {}
    for config in configs:
        account = trading_client(config).get_account()
        account_id = str(getattr(account, "id", "") or getattr(account, "account_number", ""))
        if not account_id:
            raise RuntimeError(f"Could not determine Alpaca account id for {config.name}")
        if account_id in seen:
            raise RuntimeError(
                f"{config.name} and {seen[account_id]} resolve to the same Alpaca account. "
                "Use separate paper accounts to prevent cross-strategy liquidation."
            )
        seen[account_id] = config.name


def download_close(tickers: list[str], start: str = "2018-01-01", end: str | None = None) -> pd.DataFrame:
    ensure_dirs()
    yf.set_tz_cache_location(str(YFINANCE_CACHE_DIR))
    end = end or (now_et().date() + timedelta(days=1)).isoformat()
    # Do not pass group_by; yfinance >= 0.2.38 returns a clean MultiIndex or
    # single-level DataFrame without it.
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=False)
    if raw.empty:
        raise RuntimeError("yfinance returned no price data")

    if len(tickers) == 1:
        close = pd.DataFrame({tickers[0]: raw["Close"]})
    else:
        close_raw = raw["Close"]
        if isinstance(close_raw, pd.Series):
            close_raw = close_raw.to_frame(name=tickers[0])
        present = [t for t in tickers if t in close_raw.columns]
        missing_download = [t for t in tickers if t not in close_raw.columns]
        if missing_download:
            warnings.warn(
                f"yfinance did not return data for: {', '.join(missing_download)}. "
                "Those tickers will be excluded.",
                stacklevel=2,
            )
        close = close_raw[present].copy()

    close = close.sort_index().ffill().dropna(how="all")
    still_missing = [t for t in tickers if t not in close.columns]
    if still_missing:
        raise RuntimeError(f"Missing close data for: {', '.join(still_missing)}")
    return close.dropna()


def normalize_long_only(weights: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    clipped = weights.clip(lower=0.0).fillna(0.0)
    if isinstance(clipped, pd.Series):
        gross = float(clipped.sum())
        if gross <= 0:
            return clipped
        out = clipped / gross * MAX_GROSS_EXPOSURE
        caps = pd.Series(MAX_SYMBOL_WEIGHT, index=out.index)
        if "SHY" in caps.index:
            caps.loc["SHY"] = MAX_GROSS_EXPOSURE
        return out.clip(upper=caps)
    gross = clipped.sum(axis=1).replace(0.0, np.nan)
    out = clipped.div(gross, axis=0).fillna(0.0) * MAX_GROSS_EXPOSURE
    # Align caps to the exact columns present so clip does not silently skip
    # any column whose name is absent from the caps index.
    caps = pd.Series(MAX_SYMBOL_WEIGHT, index=out.columns)
    if "SHY" in caps.index:
        caps.loc["SHY"] = MAX_GROSS_EXPOSURE
    return out.clip(upper=caps, axis=1)


def backtest_from_weights(close: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    close = close.loc[weights.index, weights.columns].ffill()
    weights = weights.shift(1).reindex(close.index).ffill().fillna(0.0)
    returns = close.pct_change().fillna(0.0)
    gross = (weights * returns).sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1).fillna(weights.abs().sum(axis=1))
    return gross - turnover * TURNOVER_COST


def max_drawdown(returns: pd.Series) -> float:
    equity = (1 + returns.fillna(0.0)).cumprod()
    return float((equity / equity.cummax() - 1.0).min())


def annual_return(returns: pd.Series) -> float:
    returns = returns.dropna()
    if returns.empty:
        return 0.0
    years = len(returns) / 252.0
    return float((1.0 + returns).prod() ** (1.0 / years) - 1.0) if years > 0 else 0.0


def sharpe(returns: pd.Series) -> float:
    returns = returns.dropna()
    std = returns.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return float(math.sqrt(252) * returns.mean() / std)


def metrics(returns: pd.Series) -> dict:
    returns = returns.dropna()
    return {
        "sharpe": round(sharpe(returns), 3),
        "annual_return": round(annual_return(returns), 4),
        "max_drawdown": round(max_drawdown(returns), 4),
        "win_rate": round(float((returns > 0).mean()), 3) if len(returns) else 0.0,
        "n_days": int(len(returns)),
    }


def _walk_forward_windows(index: pd.DatetimeIndex) -> list[tuple[str, str, str]]:
    """Derive three equal walk-forward windows from a returns index."""
    if index.empty:
        return []
    start = index.min()
    end = index.max()
    total_days = (end - start).days
    chunk = total_days // 3
    boundaries = [
        start,
        start + timedelta(days=chunk),
        start + timedelta(days=chunk * 2),
        end,
    ]
    windows = []
    for i in range(3):
        w_start = boundaries[i]
        w_end = boundaries[i + 1]
        label = (
            f"{w_start.year}"
            if w_start.year == w_end.year
            else f"{w_start.year}-{w_end.year}"
        )
        windows.append((label, w_start.isoformat()[:10], w_end.isoformat()[:10]))
    return windows


def build_result(config: StrategyConfig, close: pd.DataFrame, weights: pd.DataFrame) -> BacktestResult:
    returns = backtest_from_weights(close, weights)

    # OOS = last complete calendar year. If the most recent year in the data is
    # the current (partial) calendar year, step back one so OOS is always full.
    all_years = sorted(returns.index.year.unique())
    if len(all_years) >= 2:
        oos_year = all_years[-1]
        if oos_year == now_et().year and len(all_years) >= 2:
            oos_year = all_years[-2]
        in_sample_end = f"{oos_year - 1}-12-31"
        out_sample_start = f"{oos_year}-01-01"
    else:
        # Fewer than two years of data; use a 75/25 split by row count.
        split = int(len(returns) * 0.75)
        in_sample_end = returns.index[split - 1].strftime("%Y-%m-%d")
        out_sample_start = returns.index[split].strftime("%Y-%m-%d")

    in_sample_returns = returns.loc[:in_sample_end]
    out_sample_returns = returns.loc[out_sample_start:]

    in_sample = metrics(in_sample_returns)
    out_sample = metrics(out_sample_returns)

    # Build three equal walk-forward windows from the in-sample period.
    wf_windows = _walk_forward_windows(in_sample_returns.index)
    walk = [
        {"window": label, **metrics(returns.loc[ws:we])}
        for label, ws, we in wf_windows
    ]

    reasons: list[str] = []
    if out_sample["n_days"] < 126:
        reasons.append("less than 126 out-of-sample days")
    if out_sample["sharpe"] < 0.35:
        reasons.append(f"out-of-sample Sharpe {out_sample['sharpe']:.2f} < 0.35")
    if out_sample["max_drawdown"] < -0.20:
        reasons.append(f"out-of-sample drawdown {out_sample['max_drawdown']:.1%} worse than -20%")
    if walk and sum(1 for row in walk if row["annual_return"] > 0) < 2:
        reasons.append("fewer than 2 of 3 walk-forward windows were profitable")
    if in_sample["sharpe"] > 2.5 or out_sample["sharpe"] > 2.5:
        reasons.append("Sharpe above 2.5 is treated as an overfit/data-quality flag")

    latest = weights.iloc[-1].fillna(0.0)
    return BacktestResult(
        strategy=config.name,
        start=str(close.index.min().date()),
        end=str(close.index.max().date()),
        in_sample=in_sample,
        out_of_sample=out_sample,
        walk_forward=walk,
        latest_weights={k: round(float(v), 6) for k, v in latest.items() if abs(float(v)) > 1e-6},
        gate_passed=not reasons,
        gate_reasons=reasons,
    )


def current_positions(client, universe: list[str]) -> dict[str, float]:
    positions: dict[str, float] = {}
    for position in client.get_all_positions():
        if position.symbol in universe:
            positions[position.symbol] = _safe_float(position.qty, f"position.qty[{position.symbol}]")
    return positions


def all_positions(client) -> dict[str, float]:
    return {
        p.symbol: _safe_float(p.qty, f"position.qty[{p.symbol}]")
        for p in client.get_all_positions()
    }


def quote_mid(dc, symbol: str) -> float | None:
    if StockLatestQuoteRequest is None:
        return None
    try:
        quotes = dc.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=[symbol]))
        quote = quotes.get(symbol)
        if not quote:
            return None
        bid = float(quote.bid_price or 0.0)
        ask = float(quote.ask_price or 0.0)
        if bid > 0 and ask >= bid:
            return (bid + ask) / 2.0
    except Exception:
        return None
    return None


def submit_order(
    config: StrategyConfig,
    client,
    dc,
    symbol: str,
    side: str,
    qty: float,
    note: str,
) -> None:
    if qty <= 0:
        return
    if side not in {"buy", "sell"}:
        raise ValueError(f"Invalid order side for {config.name}/{symbol}: {side!r}")
    order_side = OrderSide.BUY if side == "buy" else OrderSide.SELL
    order = None
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            order = client.submit_order(
                MarketOrderRequest(symbol=symbol, qty=qty, side=order_side, time_in_force=TimeInForce.DAY)
            )
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                continue
    if last_exc is not None:
        # Fetch mid only for the error log; avoids wasting an API call on success path before the order.
        mid = quote_mid(dc, symbol)
        log_trade(
            config, symbol, side, qty, mid or 0.0, "",
            f"error:{type(last_exc).__name__}", str(last_exc),
        )
        raise last_exc
    # Fetch mid after a successful order for log accuracy without blocking the order path.
    mid = quote_mid(dc, symbol)
    log_trade(config, symbol, side, qty, mid or 0.0, str(order.id), "submitted_market", note)


def flatten_account(config: StrategyConfig, client, dc, note: str) -> None:
    for symbol, qty_signed in all_positions(client).items():
        qty = abs(qty_signed)
        if qty:
            submit_order(
                config,
                client,
                dc,
                symbol,
                "sell" if qty_signed > 0 else "buy",
                qty,
                note,
            )


def risk_stop(config: StrategyConfig, client) -> tuple[bool, str]:
    account = client.get_account()
    equity = _safe_float(account.equity, "account.equity")
    last_equity = _safe_float(account.last_equity, "account.last_equity")
    if last_equity > 0 and (equity - last_equity) / last_equity <= -DAILY_STOP_PCT:
        return True, "daily account stop"
    state = read_state(config)
    peak = max(float(state.get("peak_equity", equity)), equity)
    state["peak_equity"] = peak
    write_state(config, state)
    if peak > 0 and (equity - peak) / peak <= -PEAK_DRAWDOWN_STOP_PCT:
        return True, "peak drawdown stop"
    return False, ""


def rebalance_to_weights(config: StrategyConfig, target_weights: pd.Series) -> None:
    client = trading_client(config)
    dc = data_client(config)
    account = client.get_account()
    if getattr(account, "trading_blocked", False):
        raise RuntimeError(f"{config.name}: Alpaca account is trading blocked")

    stopped, reason = risk_stop(config, client)
    if stopped:
        flatten_account(config, client, dc, reason)
        state = read_state(config)
        state["paused_until"] = (now_et().date() + timedelta(days=7)).isoformat()
        state["pause_reason"] = reason
        write_state(config, state)
        return

    state = read_state(config)
    paused_until = state.get("paused_until")
    if paused_until and pd.Timestamp(paused_until).date() > now_et().date():
        return
    if paused_until:
        state.pop("paused_until", None)
        state.pop("pause_reason", None)
        write_state(config, state)

    weights = normalize_long_only(target_weights.reindex(config.universe).fillna(0.0))
    equity = _safe_float(account.equity, "account.equity")
    target_notional = {symbol: equity * float(weight) for symbol, weight in weights.items() if weight > 0}

    positions = current_positions(client, config.universe)
    orders: list[tuple[str, str, int, float]] = []
    for symbol in config.universe:
        mid = quote_mid(dc, symbol)
        if not mid or mid <= 0:
            logger.warning("%s: no mid price for %s — skipping", config.name, symbol)
            continue
        current_qty = int(positions.get(symbol, 0.0))
        target_qty = int(target_notional.get(symbol, 0.0) / mid)
        delta = target_qty - current_qty
        if abs(delta) * mid < MIN_ORDER_NOTIONAL:
            continue
        orders.append((symbol, "buy" if delta > 0 else "sell", abs(delta), mid))

    for symbol, side, qty, _mid in orders:
        if side == "sell":
            submit_order(config, client, dc, symbol, side, qty, "target_delta")

    # Re-fetch the account after sells so that sell proceeds are reflected in
    # buying_power before we size the buys.  Using the pre-sell snapshot would
    # underestimate available budget and prevent sell proceeds from funding buys
    # in the same rebalance cycle.
    buy_budget = max(_safe_float(client.get_account().buying_power, "buying_power"), 0.0)
    for symbol, side, qty, mid in orders:
        if side != "buy":
            continue
        affordable_qty = min(qty, int(buy_budget / mid))
        if affordable_qty * mid < MIN_ORDER_NOTIONAL:
            continue
        submit_order(config, client, dc, symbol, side, affordable_qty, "target_delta")
        buy_budget -= affordable_qty * mid

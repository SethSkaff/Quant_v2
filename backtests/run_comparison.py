"""run_comparison.py — Candidate Strategy-4 Evaluation Runner.

Calls run_backtest() on all three candidate strategies, prints a formatted
comparison table, declares a winner (highest OOS Sharpe among gate-passing
strategies), and emits a recommendation paragraph for integrating the winner
into the existing Quant_v2 system as strategy_4.

Usage (from the Quant_v2 root directory):
    python backtests/run_comparison.py
"""
from __future__ import annotations

import logging
import sys
import textwrap
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Path setup: make both `models` and sibling backtest modules importable
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent        # Quant_v2/
_BACKTESTS = Path(__file__).resolve().parent          # Quant_v2/backtests/
for _p in (str(_ROOT), str(_BACKTESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Import the three candidate strategies
# ---------------------------------------------------------------------------
import strategy_a_ibs       as _strat_a
import strategy_b_overnight  as _strat_b
import strategy_c_rsi_bb    as _strat_c

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_COL_WIDTHS = {
    "strategy": 28,
    "oos_sharpe": 10,
    "oos_maxdd": 10,
    "oos_annret": 10,
    "wf_profitable": 14,
    "n_trades": 9,
    "gate": 8,
}

_HDR = (
    f"{'Strategy':<28} {'OOS Sharpe':>10} {'OOS MaxDD':>10} "
    f"{'OOS AnnRet':>10} {'WF Pass(n/3)':>14} {'Trades':>9} {'Gate':>8}"
)
_SEP = "-" * len(_HDR)


def _wf_profitable_count(wf: list[dict]) -> int:
    return sum(1 for w in wf if w.get("annual_return", 0) > 0)


def _format_row(r: dict[str, Any]) -> str:
    name = r["strategy_name"][:28]
    oos = r["out_of_sample"]
    wf_n = _wf_profitable_count(r.get("walk_forward", []))
    n_trades = r.get("n_total_trades", oos.get("n_days", 0))
    gate = "PASS ✓" if r["gate_passed"] else "FAIL ✗"
    return (
        f"{name:<28} {oos['sharpe']:>+10.3f} {oos['max_drawdown']:>+9.1%} "
        f"{oos['annual_return']:>+9.1%} {wf_n:>14d} {n_trades:>9d} {gate:>8}"
    )


def _print_walk_forward(r: dict[str, Any]) -> None:
    name = r["strategy_name"]
    print(f"\n  Walk-forward detail — {name}:")
    for w in r.get("walk_forward", []):
        label = w.get("window", "?")
        profitable = "✓" if w.get("annual_return", 0) > 0 else "✗"
        print(
            f"    {label:12s}  Sharpe={w['sharpe']:+.2f}  "
            f"AnnRet={w['annual_return']:+.1%}  "
            f"MaxDD={w['max_drawdown']:.1%}  "
            f"Trades={w.get('n_trades', '—')}  {profitable}"
        )


def _recommend(
    results: list[dict[str, Any]],
    winner: dict[str, Any] | None,
    closest_miss: dict[str, Any] | None,
) -> str:
    """Build the recommendation paragraph for integration into Quant_v2."""
    if winner is None:
        closest_name = closest_miss["strategy_name"] if closest_miss else "none"
        closest_reasons = (
            "; ".join(closest_miss["gate_reasons"])
            if closest_miss
            else "all strategies failed the gate"
        )
        body = f"""
        No candidate strategy passed all gate conditions.  The closest miss was
        '{closest_name}' which failed because: {closest_reasons}.

        Recommendation — do NOT add any of these strategies as strategy_4 at this
        time.  Suggested next steps:
          1. Extend the lookback window and re-test with at least 8 years of data.
          2. For Strategy A (IBS), experiment with asymmetric thresholds (e.g.
             IBS < 0.15) or add a trend filter (SPY above/below 200-day MA) to
             reduce drawdowns during trending markets.
          3. For Strategy B (overnight gap), try a wider gap threshold (0.30 %)
             or a post-Fed announcement exclusion to remove macro noise.
          4. For Strategy C (RSI/BB), use 15-min or 30-min bars instead of 5-min
             to reduce noise in the RSI(3) signal and allow wider BB confirmation.
          5. After parameter adjustments, re-run this comparison before any
             live-trading deployment.
        """
        return textwrap.dedent(body).strip()

    w = winner
    oos = w["out_of_sample"]
    body = f"""
    Recommendation — add '{w['strategy_name']}' as strategy_4 in Quant_v2.

    This strategy produced the highest OOS Sharpe ({oos['sharpe']:.2f}) among all
    gate-passing candidates, with an OOS annualised return of {oos['annual_return']:+.1%},
    OOS max drawdown of {oos['max_drawdown']:.1%}, and {_wf_profitable_count(w.get('walk_forward', []))}/3
    profitable walk-forward windows.  It satisfies all gate conditions:
    OOS Sharpe ≥ 0.35, OOS MaxDD > −20 %, at least 2/3 WF windows profitable,
    and in-sample Sharpe < 2.5 (no overfit flag).

    Integration steps for Quant_v2:
      1. Create  models/strategy_4.py  mirroring the logic in
         backtests/{w['strategy_name'].replace('_', '_')}.py  with a
         StrategyConfig(slot=4, name='{w['strategy_name']}', ...) entry.
      2. Add the new module to STRATEGIES list in  models/scheduler.py.
      3. Provision a dedicated Alpaca paper-trading account (separate from
         strategies 1–3) and set MODEL_4_ALPACA_API_KEY / MODEL_4_ALPACA_SECRET_KEY.
      4. Re-run backtest_runner to refresh the gate file before enabling live trading.
      5. Monitor daily P&L for the first 30 live trading days; pause if the
         peak-drawdown stop (−12 % from equity peak) triggers prematurely.

    Caution: the backtest used {'Alpaca intraday' if 'Alpaca' in w.get('data_note','') else 'yfinance daily'} data.
    {'Verify with Alpaca live data before deploying.' if 'APPROXIMATION' in w.get('data_note','') else 'Data quality is good — standard pre-deployment checks apply.'}
    """
    return textwrap.dedent(body).strip()


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("\n" + "=" * 70)
    print("  Quant_v2 — Candidate Strategy-4 Evaluation")
    print("=" * 70)

    strategies = [
        ("A — IBS Mean-Reversion",          _strat_a.run_backtest),
        ("B — Overnight Gap Reversal",       _strat_b.run_backtest),
        ("C — RSI/BB Mean-Reversion",        _strat_c.run_backtest),
    ]

    results: list[dict[str, Any]] = []
    for label, fn in strategies:
        print(f"\n[Running {label} …]")
        try:
            r = fn()
            results.append(r)
            print(f"  → Done.  Gate: {'PASS' if r['gate_passed'] else 'FAIL'}  |  "
                  f"OOS Sharpe: {r['out_of_sample']['sharpe']:+.3f}")
        except Exception as exc:
            logger.error("Strategy %s raised an exception: %s", label, exc, exc_info=True)
            # Insert a failed placeholder so the table still renders
            placeholder: dict[str, Any] = {
                "strategy_name": label,
                "gate_passed": False,
                "gate_reasons": [f"exception: {exc}"],
                "in_sample": {
                    "sharpe": 0.0, "annual_return": 0.0, "max_drawdown": 0.0,
                    "win_rate": 0.0, "n_days": 0,
                },
                "out_of_sample": {
                    "sharpe": 0.0, "annual_return": 0.0, "max_drawdown": 0.0,
                    "win_rate": 0.0, "n_days": 0,
                },
                "walk_forward": [],
                "latest_signal": "N/A — exception during backtest",
                "n_total_trades": 0,
                "data_note": "N/A",
            }
            results.append(placeholder)

    # -----------------------------------------------------------------------
    # Comparison table
    # -----------------------------------------------------------------------
    print("\n\n" + "=" * 70)
    print("  COMPARISON TABLE")
    print("=" * 70)
    print(_HDR)
    print(_SEP)
    for r in results:
        print(_format_row(r))
    print(_SEP)

    # -----------------------------------------------------------------------
    # In-sample vs OOS detail per strategy
    # -----------------------------------------------------------------------
    print("\n\n" + "=" * 70)
    print("  PER-STRATEGY DETAIL")
    print("=" * 70)
    for r in results:
        name = r["strategy_name"]
        in_m = r["in_sample"]
        oos_m = r["out_of_sample"]
        print(f"\n  ── {name} {'─'*(50-len(name))}")
        print(
            f"     In-sample : Sharpe={in_m['sharpe']:+.2f}  "
            f"AnnRet={in_m['annual_return']:+.1%}  "
            f"MaxDD={in_m['max_drawdown']:.1%}  "
            f"WinRate={in_m['win_rate']:.0%}  Days={in_m['n_days']}"
        )
        print(
            f"     OOS       : Sharpe={oos_m['sharpe']:+.2f}  "
            f"AnnRet={oos_m['annual_return']:+.1%}  "
            f"MaxDD={oos_m['max_drawdown']:.1%}  "
            f"WinRate={oos_m['win_rate']:.0%}  Days={oos_m['n_days']}"
        )
        _print_walk_forward(r)
        if r["gate_reasons"]:
            print(f"     Gate FAIL reasons:")
            for reason in r["gate_reasons"]:
                print(f"       — {reason}")
        print(f"     Data: {r.get('data_note', 'N/A')}")

    # -----------------------------------------------------------------------
    # Latest signals
    # -----------------------------------------------------------------------
    print("\n\n" + "=" * 70)
    print("  LATEST SIGNALS (what each strategy would do today)")
    print("=" * 70)
    for r in results:
        print(f"\n  {r['strategy_name']}:")
        sig = r.get("latest_signal", "N/A")
        for part in sig.split("  |  "):
            print(f"    {part.strip()}")

    # -----------------------------------------------------------------------
    # Winner declaration
    # -----------------------------------------------------------------------
    print("\n\n" + "=" * 70)
    print("  VERDICT")
    print("=" * 70)

    passing = [r for r in results if r["gate_passed"]]
    failing = [r for r in results if not r["gate_passed"]]

    winner: dict[str, Any] | None = None
    closest_miss: dict[str, Any] | None = None

    if passing:
        winner = max(passing, key=lambda r: r["out_of_sample"]["sharpe"])
        print(f"\n  ✅ WINNER: {winner['strategy_name']}")
        print(
            f"     OOS Sharpe={winner['out_of_sample']['sharpe']:+.3f}  "
            f"OOS AnnRet={winner['out_of_sample']['annual_return']:+.1%}  "
            f"OOS MaxDD={winner['out_of_sample']['max_drawdown']:.1%}"
        )
        if len(passing) > 1:
            runners_up = [r for r in passing if r is not winner]
            print(
                "     Runners-up (also passed gate): "
                + ", ".join(r["strategy_name"] for r in runners_up)
            )
    else:
        print("\n  ❌ No strategy passed the gate — recommend further research.")
        if failing:
            # Closest miss = highest OOS Sharpe among failures
            closest_miss = max(failing, key=lambda r: r["out_of_sample"]["sharpe"])
            print(f"\n  Closest miss: {closest_miss['strategy_name']}")
            print(f"  Failure reasons:")
            for reason in closest_miss["gate_reasons"]:
                print(f"    — {reason}")

    # -----------------------------------------------------------------------
    # Recommendation paragraph
    # -----------------------------------------------------------------------
    print("\n\n" + "=" * 70)
    print("  RECOMMENDATION")
    print("=" * 70)
    rec = _recommend(results, winner, closest_miss)
    for line in rec.splitlines():
        print(f"  {line}")

    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()

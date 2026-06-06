from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging

from . import strategy_1, strategy_2, strategy_3
from .shared import REPORT_DIR, ensure_dirs


STRATEGIES = [strategy_1, strategy_2, strategy_3]
logger = logging.getLogger(__name__)


def _log_summary(row: dict) -> None:
    oos = row["out_of_sample"]
    wf = row["walk_forward"]
    status = "PASS" if row["gate_passed"] else "FAIL"
    logger.info("  [%s] %s", status, row["strategy"])
    logger.info(
        "    OOS Sharpe: %.3f  |  OOS Max Drawdown: %.1f%%",
        oos["sharpe"], oos["max_drawdown"] * 100,
    )
    logger.info("    Walk-forward windows: %d", len(wf))
    for w in wf:
        logger.info(
            "      %s: Sharpe %.3f, Ann. Return %.1f%%",
            w["window"], w["sharpe"], w["annual_return"] * 100,
        )
    if not row["gate_passed"]:
        for reason in row["gate_reasons"]:
            logger.warning("    GATE FAIL: %s", reason)


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
    )
    ensure_dirs()
    results = {}
    errored = False
    for module in STRATEGIES:
        try:
            result = module.run_backtest()
            results[result.strategy] = asdict(result)
        except Exception as exc:
            logger.error("[ERROR] %s: %s: %s", module.CONFIG.name, type(exc).__name__, exc)
            results[module.CONFIG.name] = {
                "strategy": module.CONFIG.name,
                "gate_passed": False,
                "gate_reasons": [f"backtest error: {type(exc).__name__}: {exc}"],
                "out_of_sample": {"sharpe": 0.0, "max_drawdown": 0.0, "n_days": 0},
                "walk_forward": [],
                "latest_weights": {},
            }
            errored = True

    path = REPORT_DIR / "backtest_results.json"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "strategies": [module.CONFIG.name for module in STRATEGIES],
        "results": results,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
    logger.info("Results saved to %s", path)
    for row in results.values():
        _log_summary(row)

    if errored or not all(row["gate_passed"] for row in results.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

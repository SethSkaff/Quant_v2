from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from . import strategy_1, strategy_2, strategy_3
from .shared import ET, REPORT_DIR, validate_distinct_accounts


STRATEGIES = [strategy_1, strategy_2, strategy_3]

_GATE_FILE = REPORT_DIR / "backtest_results.json"
_MAX_GATE_AGE = timedelta(days=7)
logger = logging.getLogger(__name__)


def _gate_map() -> dict:
    if not _GATE_FILE.exists():
        logger.warning("No backtest gate file found at %s. Run backtest_runner before live trading.", _GATE_FILE)
        return {}
    try:
        payload = json.loads(_GATE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Could not read/parse %s (%s). Refusing live trading until backtests are rerun.", _GATE_FILE, exc)
        return {}
    if not isinstance(payload, dict):
        logger.error("Gate file %s has invalid shape. Refusing live trading.", _GATE_FILE)
        return {}
    if "results" not in payload:
        logger.error("Gate file %s is legacy/stale. Rerun backtests before live trading.", _GATE_FILE)
        return {}
    generated_at = payload.get("generated_at")
    try:
        generated = datetime.fromisoformat(generated_at)
        if generated.tzinfo is None:
            generated = generated.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        logger.error("Gate file %s has invalid generated_at. Refusing live trading.", _GATE_FILE)
        return {}
    if datetime.now(timezone.utc) - generated.astimezone(timezone.utc) > _MAX_GATE_AGE:
        logger.error("Gate file %s is older than %s. Rerun backtests before live trading.", _GATE_FILE, _MAX_GATE_AGE)
        return {}
    expected = {module.CONFIG.name for module in STRATEGIES}
    if set(payload.get("strategies", [])) != expected:
        logger.error("Gate file %s does not match configured strategies. Rerun backtests.", _GATE_FILE)
        return {}
    results = payload.get("results")
    if not isinstance(results, dict) or set(results) != expected:
        logger.error("Gate file %s has incomplete strategy results. Rerun backtests.", _GATE_FILE)
        return {}
    return results


def rebalance_all() -> None:
    try:
        validate_distinct_accounts([module.CONFIG for module in STRATEGIES])
    except Exception as exc:
        logger.error("Account isolation check failed: %s", exc)
        return
    gates = _gate_map()
    for module in STRATEGIES:
        gate = gates.get(module.CONFIG.name)
        if not gate or gate.get("gate_passed") is not True:
            logger.info("%s: skipped — latest backtest gate is missing or failed", module.CONFIG.name)
            continue
        try:
            module.rebalance_live()
        except Exception as exc:
            logger.error("%s: rebalance failed: %s", module.CONFIG.name, exc)


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
    )
    try:
        validate_distinct_accounts([module.CONFIG for module in STRATEGIES])
    except Exception as exc:
        logger.warning(
            "Startup account isolation check failed (%s). "
            "Scheduler will still start; the gate check inside rebalance_all() will block trading.",
            exc,
        )

    scheduler = BlockingScheduler(timezone=ET)
    trigger = CronTrigger(day_of_week="mon-fri", hour=15, minute=50, timezone=ET)
    scheduler.add_job(
        rebalance_all,
        trigger,
        id="rebalance_all",
        misfire_grace_time=300,
    )
    next_run = trigger.get_next_fire_time(None, datetime.now(ET))
    logger.info("Scheduler started. Next rebalance: %s (15:50 ET on weekdays).", next_run)
    try:
        scheduler.start()
    except KeyboardInterrupt:
        logger.info("Scheduler stopped.")


if __name__ == "__main__":
    main()

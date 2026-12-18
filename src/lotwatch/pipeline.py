"""One monitoring cycle: fetch -> score -> store -> alert -> triage -> notify -> verify."""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from .alerts import Notifier, OutboxNotifier, ingest, notify_open
from .config import LineConfig
from .engine import run
from .simulate import SyntheticSource
from .source import DataSource
from .store import Store
from .triage import triage_alert
from .verify import verify_alerts

log = logging.getLogger("lotwatch")
TRIAGED_KINDS = ("spc", "high_risk")  # alerts about one metric of one lot


def store_for(cfg: LineConfig, folder: str | Path) -> Store:
    return Store(Path(folder) / f"{cfg.code}.sqlite")


def run_cycle(cfg: LineConfig, source: DataSource, store: Store, notifier: Notifier,
              dry_run: bool = True) -> dict:
    data = source.fetch()
    result = run(cfg, data)
    store.save_series(result.series, datetime.now(UTC).isoformat(timespec="seconds"))
    opened, touched = ingest(cfg, store, result.events)
    # Re-triage whenever an alert gains lots: slow drifts only show their cause over time.
    for alert_id in touched:
        alert = store.alerts(alert_id)[0]
        if alert["kind"] in TRIAGED_KINDS:
            found = triage_alert(cfg, data, result.series, alert["lots"],
                                 alert["subject"])
            with store.connect() as db:
                db.execute("UPDATE alerts SET findings=? WHERE alert_id=?",
                           (json.dumps(found), alert_id))
    return {"line": cfg.code, "lots": len(data.lots), "opened": len(opened),
            "notified": notify_open(store, notifier, dry_run),
            "verified": verify_alerts(store, data)}


def run_all(lines: dict[str, LineConfig], folder: str | Path, dry_run: bool = True) -> list[dict]:
    """Lines run one after another. A failure on one never stops the next."""
    reports = []
    for cfg in lines.values():
        try:
            reports.append(run_cycle(cfg, SyntheticSource(cfg), store_for(cfg, folder),
                                     OutboxNotifier(Path(folder) / "outbox.jsonl"), dry_run))
        except Exception as exc:
            log.exception("cycle failed for %s", cfg.code)
            reports.append({"line": cfg.code, "error": str(exc)})
    return reports

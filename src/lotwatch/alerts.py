"""Alert lifecycle: open -> notified (or dry_run) -> verified."""

import json
from pathlib import Path
from typing import Protocol

import pandas as pd

from .config import LineConfig
from .store import Store

TRANSITIONS = {"open": {"notified", "dry_run"}, "notified": {"verified"},
               "dry_run": {"verified"}, "verified": set()}


class Notifier(Protocol):
    def send(self, alert: dict) -> None: ...


class OutboxNotifier:
    """Appends messages to a JSONL file. Replace with SMTP, Slack, etc."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def send(self, alert: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(alert, ensure_ascii=False) + "\n")


def set_status(store: Store, alert_id: int, new: str) -> None:
    with store.connect() as db:
        row = db.execute("SELECT status FROM alerts WHERE alert_id=?", (alert_id,)).fetchone()
        if row is None:
            raise KeyError(alert_id)
        if new not in TRANSITIONS[row["status"]]:
            raise ValueError(f"illegal transition {row['status']} -> {new}")
        db.execute("UPDATE alerts SET status=? WHERE alert_id=?", (new, alert_id))


def ingest(cfg: LineConfig, store: Store, events: pd.DataFrame
           ) -> tuple[list[int], list[int]]:
    """Merge events into alerts and return (newly opened ids, all ids that gained a lot).

    Safe to repeat: each (kind, subject, lot) is stored once, so rerunning a cycle
    opens nothing new.
    """
    opened, touched = [], set()
    cooldown = pd.Timedelta(hours=cfg.cooldown_hours)
    with store.connect() as db:
        for e in events.itertuples():
            if db.execute("SELECT 1 FROM alert_lots WHERE kind=? AND subject=? AND lot_id=?",
                          (e.kind, e.subject, e.lot_id)).fetchone():
                continue
            latest = db.execute(
                "SELECT alert_id, last_seen_at FROM alerts WHERE kind=? AND part=? AND subject=?"
                " ORDER BY last_seen_at DESC LIMIT 1", (e.kind, e.part, e.subject)).fetchone()
            if latest and e.finished_at - pd.Timestamp(latest["last_seen_at"]) <= cooldown:
                alert_id = latest["alert_id"]
                db.execute("UPDATE alerts SET last_seen_at=MAX(last_seen_at, ?) WHERE alert_id=?",
                           (str(e.finished_at), alert_id))
            else:
                alert_id = db.execute(
                    "INSERT INTO alerts (kind, part, subject, status, opened_at, last_seen_at,"
                    " first_lot, reason) VALUES (?,?,?,'open',?,?,?,?)",
                    (e.kind, e.part, e.subject, str(e.finished_at), str(e.finished_at),
                     e.lot_id, e.reason)).lastrowid
                opened.append(alert_id)
            touched.add(alert_id)
            db.execute("INSERT INTO alert_lots VALUES (?,?,?,?,?)",
                       (alert_id, e.lot_id, e.kind, e.subject, float(e.z)))
    return opened, sorted(touched)


def notify_open(store: Store, notifier: Notifier, dry_run: bool) -> int:
    """Alerts stay `open` if sending fails, so the next cycle retries them."""
    sent = 0
    for alert in store.alerts():
        if alert["status"] != "open":
            continue
        if not dry_run:
            notifier.send(alert)
        set_status(store, alert["alert_id"], "dry_run" if dry_run else "notified")
        sent += 1
    return sent

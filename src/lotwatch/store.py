"""SQLite result store, one file per line. The API reads only from here."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
  alert_id INTEGER PRIMARY KEY, kind TEXT NOT NULL, part TEXT NOT NULL, subject TEXT NOT NULL,
  status TEXT NOT NULL, opened_at TEXT NOT NULL, last_seen_at TEXT NOT NULL,
  first_lot TEXT NOT NULL, reason TEXT NOT NULL, findings TEXT NOT NULL DEFAULT '[]',
  verification TEXT
);
CREATE TABLE IF NOT EXISTS alert_lots (
  alert_id INTEGER NOT NULL REFERENCES alerts(alert_id), lot_id TEXT NOT NULL,
  kind TEXT NOT NULL, subject TEXT NOT NULL, z REAL NOT NULL,
  UNIQUE (kind, subject, lot_id)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def save_series(self, series: pd.DataFrame, synced_at: str) -> None:
        with self.connect() as db:
            frame = series.assign(finished_at=series["finished_at"].astype(str))
            frame.to_sql("series", db, if_exists="replace", index=False)
            db.execute("INSERT OR REPLACE INTO meta VALUES ('synced_at', ?)", (synced_at,))

    def synced_at(self) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT value FROM meta WHERE key='synced_at'").fetchone()
        return row["value"] if row else None

    def series(self, part: str, metric: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT lot_id, machine, material_lot, finished_at, value, z, center, lower, upper,"
                " monitored, rules FROM series WHERE part=? AND metric=? ORDER BY finished_at",
                (part, metric)).fetchall()
        return [dict(r) for r in rows]

    def alerts(self, alert_id: int | None = None) -> list[dict]:
        where, args = ("WHERE alert_id=?", (alert_id,)) if alert_id is not None else ("", ())
        with self.connect() as db:
            rows = [dict(r) for r in db.execute(
                f"SELECT * FROM alerts {where} ORDER BY opened_at DESC, alert_id DESC", args)]
            for r in rows:
                r["findings"] = json.loads(r["findings"])
                r["verification"] = json.loads(r["verification"]) if r["verification"] else None
                r["lots"] = [x["lot_id"] for x in db.execute(
                    "SELECT lot_id FROM alert_lots WHERE alert_id=? ORDER BY rowid",
                    (r["alert_id"],))]
        return rows

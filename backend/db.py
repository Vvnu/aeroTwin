"""SQLite storage for the AeroTwin API (Python standard library only).

Two tables:
    readings  the cleaned sensor readings (x, y, z, t, temperature) with a sensor number
    runs      one row per result of a run: kind ("audit", "inverse", "sensor_study", "compare",
              "benchmark") and the result itself as JSON text

The database file is generated, never committed (it lives in outputs/, which is git-ignored).
Rebuild it any time with:  python -m backend.seed
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "outputs" / "aerotwin.db"

RUN_KINDS = ("audit", "inverse", "sensor_study", "compare", "benchmark")
# result file written by the ml scripts -> run kind
RESULT_FILES = {"audit.json": "audit", "inverse_result.json": "inverse",
                "sensor_study.json": "sensor_study", "compare_pinn.json": "compare",
                "benchmark.json": "benchmark"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    sensor      INTEGER NOT NULL,
    x REAL NOT NULL, y REAL NOT NULL, z REAL NOT NULL, t REAL NOT NULL,
    temperature REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_readings_sensor ON readings (sensor, t);
CREATE TABLE IF NOT EXISTS runs (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    kind    TEXT NOT NULL,
    created TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_kind ON runs (kind, id);
"""


def connect(path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    """Open (and create if needed) the database. Rows come back as sqlite3.Row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def count(conn: sqlite3.Connection, table: str) -> int:
    if table not in ("readings", "runs"):
        raise ValueError(f"unknown table {table!r}")
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def add_readings(conn: sqlite3.Connection, data) -> int:
    """Store a ml.sensors.SensorData. Returns the number of rows added."""
    rows = [(int(s), *map(float, xyzt), float(T[0])) for s, xyzt, T in zip(data.sensor, data.xyzt, data.T)]
    conn.executemany("INSERT INTO readings (sensor, x, y, z, t, temperature) VALUES (?,?,?,?,?,?)", rows)
    conn.commit()
    return len(rows)


def add_run(conn: sqlite3.Connection, kind: str, payload: dict) -> int:
    if kind not in RUN_KINDS:
        raise ValueError(f"kind must be one of {RUN_KINDS}, got {kind!r}")
    cur = conn.execute("INSERT INTO runs (kind, created, payload) VALUES (?,?,?)",
                       (kind, datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(payload)))
    conn.commit()
    return cur.lastrowid


def _run(row: sqlite3.Row) -> dict:
    return {"id": row["id"], "kind": row["kind"], "created": row["created"], "payload": json.loads(row["payload"])}


def latest_run(conn: sqlite3.Connection, kind: str) -> dict | None:
    row = conn.execute("SELECT * FROM runs WHERE kind = ? ORDER BY id DESC LIMIT 1", (kind,)).fetchone()
    return _run(row) if row else None


def list_runs(conn: sqlite3.Connection, kind: str | None = None, limit: int = 50) -> list[dict]:
    if kind:
        rows = conn.execute("SELECT * FROM runs WHERE kind = ? ORDER BY id DESC LIMIT ?", (kind, limit))
    else:
        rows = conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,))
    return [_run(r) for r in rows]


def seed(conn: sqlite3.Connection, outputs_dir: str | Path | None = None, sensor_csv: str | Path | None = None) -> dict:
    """Fill an empty database from the files on disk. Safe to call again: it never adds duplicates.

    Readings come from the cleaned sensor CSV. Each result file in outputs/ that exists and whose
    kind has no stored run yet is added as a run.
    """
    from ml.sensors import DEFAULT_PATH, load_sensors

    outputs_dir = Path(outputs_dir) if outputs_dir else ROOT / "outputs"
    added = {"readings": 0, "runs": []}
    if count(conn, "readings") == 0:
        added["readings"] = add_readings(conn, load_sensors(sensor_csv or DEFAULT_PATH))
    for name, kind in RESULT_FILES.items():
        f = outputs_dir / name
        if f.exists() and latest_run(conn, kind) is None:
            add_run(conn, kind, json.loads(f.read_text()))
            added["runs"].append(kind)
    return added

"""Fill (or refresh) the API database from the sensor CSV and the result files in outputs/.

    python -m backend.seed                 # create outputs/aerotwin.db if needed and add what is missing
    python -m backend.seed --reset         # delete the database first and rebuild it
"""
from __future__ import annotations

import argparse
from pathlib import Path

from backend import db


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--db", type=Path, default=db.DEFAULT_DB)
    p.add_argument("--outputs", type=Path, default=db.ROOT / "outputs")
    p.add_argument("--reset", action="store_true", help="delete the database file first")
    a = p.parse_args()
    if a.reset and a.db.exists():
        a.db.unlink()
    conn = db.connect(a.db)
    added = db.seed(conn, a.outputs)
    print(f"database {a.db}: {db.count(conn, 'readings')} readings, {db.count(conn, 'runs')} runs "
          f"(added {added['readings']} readings, runs {added['runs'] or 'none'})")


if __name__ == "__main__":
    main()

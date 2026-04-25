"""
SQLite logging layer for QF-IDS detection runs.

Each `/detect` invocation records one row with the result and the metrics
computed against ground truth. `get_stats` aggregates those rows for the
dashboard's "history" view.

Connections are managed via a context-manager helper so they always close,
commit on success, and roll back on exception -- writes can never be left
half-applied.
"""

import os
import sqlite3
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional


DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs.db")


@contextmanager
def get_connection(db_path: str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a sqlite3 connection with row-dict access; commit/rollback safely.

    Args:
        db_path: Path to the SQLite database file.

    Yields:
        Open `sqlite3.Connection` with `row_factory = sqlite3.Row`.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str = DB_PATH) -> None:
    """Create the `logs` table if it doesn't already exist.

    Schema is intentionally wider than the original boolean-only design so
    the dashboard can show per-run metrics without recomputing them.

    Args:
        db_path: Path to the SQLite database file.
    """
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS logs (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                attack_detected BOOLEAN NOT NULL,
                attack_points   INTEGER DEFAULT 0,
                signal_length   INTEGER DEFAULT 0,
                accuracy        REAL,
                precision_score REAL,
                recall          REAL,
                f1_score        REAL,
                timestamp       DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def insert_log(
    attack_detected: bool,
    attack_points: int = 0,
    signal_length: int = 0,
    metrics: Optional[Dict[str, Any]] = None,
    db_path: str = DB_PATH,
) -> None:
    """Insert one detection-run record.

    Args:
        attack_detected: True if any sample was flagged as attack.
        attack_points:   Count of samples flagged as attack.
        signal_length:   Total number of samples in the input signal.
        metrics:         Optional dict from `model.evaluate_model`. The
                         accuracy / precision / recall / f1 fields are
                         pulled out and stored as columns; other keys (like
                         the confusion matrix) are ignored here.
        db_path:         Path to the SQLite database file.
    """
    metrics = metrics or {}
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO logs (
                attack_detected, attack_points, signal_length,
                accuracy, precision_score, recall, f1_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bool(attack_detected),
                int(attack_points),
                int(signal_length),
                metrics.get("accuracy"),
                metrics.get("precision"),
                metrics.get("recall"),
                metrics.get("f1_score"),
            ),
        )


def get_logs(limit: int = 100, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Return the most recent log rows as a list of dicts.

    Args:
        limit:   Maximum number of rows to return.
        db_path: Path to the SQLite database file.

    Returns:
        List of dicts, newest first.
    """
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "SELECT * FROM logs ORDER BY timestamp DESC LIMIT ?",
            (int(limit),),
        )
        return [dict(row) for row in cursor.fetchall()]


def get_stats(db_path: str = DB_PATH) -> Dict[str, Any]:
    """Aggregate stats across all log rows for the dashboard summary.

    Returns:
        Dict with keys:
            total_runs        (int)
            attacks_detected  (int)
            avg_accuracy      (float or None)
            avg_f1            (float or None)
    """
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*)                          AS total_runs,
                SUM(CASE WHEN attack_detected THEN 1 ELSE 0 END)
                                                  AS attacks_detected,
                AVG(accuracy)                     AS avg_accuracy,
                AVG(f1_score)                     AS avg_f1
            FROM logs
            """
        ).fetchone()
    return {
        "total_runs": int(row["total_runs"] or 0),
        "attacks_detected": int(row["attacks_detected"] or 0),
        "avg_accuracy": row["avg_accuracy"],
        "avg_f1": row["avg_f1"],
    }

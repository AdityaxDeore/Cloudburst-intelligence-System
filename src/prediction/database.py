"""SQLite persistence for prediction history and the watchlist.

This module is the single store behind the dashboard's "Persistent Storage":
every prediction the dashboard logs and every location the user adds to the
watchlist lives in one local SQLite file, so both survive Streamlit reruns,
page refreshes and app restarts.

Design notes
------------
* Only the Python standard library (``sqlite3``) is used, so this module can
  be imported and tested without Streamlit, Folium, Matplotlib, Twilio,
  weather providers or any ML package.
* The database file defaults to ``data/prediction_history.sqlite3`` under the
  repository root (derived from this file's location, never from the working
  directory). ``PREDICTION_DB_PATH`` overrides it, and an explicit
  keyword-only ``db_path`` argument overrides both. The path is resolved at
  connection time, not at import time, so tests can point it at a temporary
  directory before importing the app.
* A new connection is opened per operation (Streamlit runs each session on
  its own thread, so no connection is shared) and always closed again.
  Writes run inside explicit transactions and use parameterized SQL.
* ``init_db()`` is idempotent: it only ever creates what is missing and
  never drops or recreates tables, so existing records survive a re-init.
  Helpers also ensure the schema lazily, so they work even if ``init_db()``
  was never called first.
* Helpers raise on failure. They never return an empty list or ``False`` to
  fake success when the database is actually broken — the caller (the
  dashboard) decides how to degrade, it does not get lied to.
"""

from __future__ import annotations

import math
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

__all__ = [
    "init_db",
    "save_prediction",
    "get_recent_logs",
    "clear_logs",
    "add_watchlist_location",
    "remove_watchlist_location",
    "get_watchlist",
]

PREDICTION_DB_PATH_ENV = "PREDICTION_DB_PATH"
DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "prediction_history.sqlite3"

# Coordinates must stay inside the ranges the dashboard can plot.
_LAT_MIN, _LAT_MAX = -90.0, 90.0
_LON_MIN, _LON_MAX = -180.0, 180.0


def _utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string, stored as TEXT."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resolve_db_path(db_path=None) -> Path:
    """Precedence: explicit ``db_path`` > ``PREDICTION_DB_PATH`` > default."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.environ.get(PREDICTION_DB_PATH_ENV)
    if env_path and env_path.strip():
        return Path(env_path)
    return DEFAULT_DB_PATH


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Creates the tables and index if they do not exist yet.

    Safe to call repeatedly; existing tables and records are untouched.
    """
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_history (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            "time"   TEXT NOT NULL,
            location TEXT,
            rainfall TEXT,
            risk     TEXT,
            status   TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS watchlist (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT NOT NULL COLLATE NOCASE UNIQUE,
            lat        REAL,
            lon        REAL,
            created_at TEXT,
            CHECK (lat BETWEEN -90 AND 90),
            CHECK (lon BETWEEN -180 AND 180)
        )
        """
    )
    conn.execute(
        'CREATE INDEX IF NOT EXISTS idx_prediction_history_time ON prediction_history ("time")'
    )


def _connect(db_path=None) -> sqlite3.Connection:
    """Opens a per-operation connection with the schema ensured.

    WAL mode lets a reader run while another session writes, and a busy
    timeout keeps short lock contention from failing a call outright.
    """
    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        _ensure_schema(conn)
    except Exception:
        conn.close()
        raise
    return conn


def init_db(*, db_path=None) -> Path:
    """Creates the database file and schema if missing; returns the path.

    Idempotent: calling it again on an existing database leaves every
    record in place.
    """
    path = _resolve_db_path(db_path)
    conn = _connect(db_path)
    try:
        with conn:
            _ensure_schema(conn)
    finally:
        conn.close()
    return path


def save_prediction(location, rainfall, risk, status, *, db_path=None) -> int:
    """Appends one prediction and returns its row id.

    The display strings are stored exactly as passed (for example
    ``"12.3 mm"`` and ``"risk index 87.1/100"``), so the dashboard renders
    stored rows identically to live ones. Raises on failure; a failed save
    is never reported as a success.
    """
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute(
                'INSERT INTO prediction_history ("time", location, rainfall, risk, status)'
                " VALUES (?, ?, ?, ?, ?)",
                (_utc_now_iso(), location, rainfall, risk, status),
            )
            return cursor.lastrowid
    finally:
        conn.close()


def get_recent_logs(limit: int = 20, *, db_path=None) -> list[dict]:
    """Returns the newest ``limit`` predictions, newest first.

    Each row is a plain dict with the keys ``time``, ``location``,
    ``rainfall``, ``risk`` and ``status``. An empty history is ``[]``.
    ``limit`` must be a positive integer.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError(f"limit must be a positive integer, got {limit!r}.")
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            'SELECT "time", location, rainfall, risk, status'
            " FROM prediction_history ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


def clear_logs(*, db_path=None) -> int:
    """Deletes every prediction-history row; returns how many were removed.

    The watchlist is never touched by this call.
    """
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute("DELETE FROM prediction_history")
            return cursor.rowcount
    finally:
        conn.close()


def _validate_watchlist_name(name) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Watchlist location name must be a non-empty string.")
    return name.strip()


def _validate_coordinates(lat, lon) -> tuple[float, float]:
    for label, value, low, high in (
        ("lat", lat, _LAT_MIN, _LAT_MAX),
        ("lon", lon, _LON_MIN, _LON_MAX),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Watchlist {label} must be a number, got {value!r}.")
        if not math.isfinite(value):
            raise ValueError(f"Watchlist {label} must be finite, got {value!r}.")
        if not low <= value <= high:
            raise ValueError(
                f"Watchlist {label} must be between {low} and {high}, got {value!r}."
            )
    return float(lat), float(lon)


def add_watchlist_location(name, lat, lon, *, db_path=None) -> bool:
    """Adds a location; ``True`` when new, ``False`` when it already exists.

    Names are matched case-insensitively and after stripping whitespace, so
    ``"Kedarnath"`` and ``"  kedarnath  "`` are the same location. Only a
    uniqueness violation means "already exists" — invalid coordinates or an
    empty name raise ``ValueError`` instead, and any other database error
    propagates.
    """
    clean_name = _validate_watchlist_name(name)
    clean_lat, clean_lon = _validate_coordinates(lat, lon)
    conn = _connect(db_path)
    try:
        with conn:
            try:
                conn.execute(
                    "INSERT INTO watchlist (name, lat, lon, created_at)"
                    " VALUES (?, ?, ?, ?)",
                    (clean_name, clean_lat, clean_lon, _utc_now_iso()),
                )
            except sqlite3.IntegrityError as exc:
                if "UNIQUE constraint failed" in str(exc):
                    return False
                raise
    finally:
        conn.close()
    return True


def remove_watchlist_location(name, *, db_path=None) -> bool:
    """Removes a location by name; ``False`` when it was not stored."""
    if not isinstance(name, str):
        raise ValueError("Watchlist location name must be a string.")
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute(
                "DELETE FROM watchlist WHERE name = ?", (name.strip(),)
            )
            return cursor.rowcount > 0
    finally:
        conn.close()


def get_watchlist(*, db_path=None) -> list[dict]:
    """Returns every stored location as ``{name, lat, lon}``, A–Z by name."""
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT name, lat, lon FROM watchlist ORDER BY name COLLATE NOCASE ASC"
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]

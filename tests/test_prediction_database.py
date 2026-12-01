"""Tests for src/prediction/database.py — SQLite prediction history + watchlist.

Every test uses an explicit ``tmp_path`` database, so the suite never touches
the real ``data/prediction_history.sqlite3``. The module under test is
imported as ``src.prediction.database`` (the package import the dashboard
uses); ``test_app_core.py`` covers the dashboard's import path separately.
"""

import importlib
import sqlite3

import pytest

from src.prediction import database


@pytest.fixture()
def db_path(tmp_path):
    """A database path inside a fresh temporary directory."""
    return tmp_path / "nested" / "history.sqlite3"


def _raw_tables(db_path):
    with sqlite3.connect(db_path) as conn:
        return {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }


def _raw_indexes(db_path):
    with sqlite3.connect(db_path) as conn:
        return {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }


# ── init ────────────────────────────────────────────────────────────────


def test_init_creates_db_parent_dir_tables_and_index(db_path):
    assert not db_path.parent.exists()
    returned = database.init_db(db_path=db_path)
    assert returned == db_path
    assert db_path.exists()
    assert db_path.parent.exists()
    assert {"prediction_history", "watchlist"} <= _raw_tables(db_path)
    assert "idx_prediction_history_time" in _raw_indexes(db_path)


def test_init_is_idempotent_and_preserves_records(db_path):
    database.init_db(db_path=db_path)
    database.save_prediction("Dehradun", "12.3 mm", "risk index 87.1/100", "HIGH", db_path=db_path)
    database.save_prediction("Kedarnath", "4.0 mm", "risk index 20.0/100", "LOW", db_path=db_path)
    database.init_db(db_path=db_path)
    assert len(database.get_recent_logs(db_path=db_path)) == 2


def test_default_path_is_derived_from_module_location():
    assert database.DEFAULT_DB_PATH.name == "prediction_history.sqlite3"
    assert database.DEFAULT_DB_PATH.parent.name == "data"
    assert database._resolve_db_path() == database.DEFAULT_DB_PATH


def test_env_path_is_respected(monkeypatch, tmp_path):
    custom = tmp_path / "from_env.sqlite3"
    monkeypatch.setenv("PREDICTION_DB_PATH", str(custom))
    assert database.init_db() == custom
    assert custom.exists()


def test_explicit_path_beats_env(monkeypatch, tmp_path):
    monkeypatch.setenv("PREDICTION_DB_PATH", str(tmp_path / "env.sqlite3"))
    explicit = tmp_path / "explicit.sqlite3"
    assert database.init_db(db_path=explicit) == explicit
    assert explicit.exists()
    assert not (tmp_path / "env.sqlite3").exists()


# ── history ─────────────────────────────────────────────────────────────


def test_save_returns_row_id_and_stores_display_strings(db_path):
    row_id = database.save_prediction(
        "Dehradun", "12.3 mm", "risk index 87.1/100", "HIGH", db_path=db_path
    )
    assert row_id == 1
    (row,) = database.get_recent_logs(db_path=db_path)
    assert row["location"] == "Dehradun"
    assert row["rainfall"] == "12.3 mm"
    assert row["risk"] == "risk index 87.1/100"
    assert row["status"] == "HIGH"
    assert row["time"].endswith("+00:00")  # UTC ISO timestamp


def test_get_recent_logs_empty_when_empty(db_path):
    database.init_db(db_path=db_path)
    assert database.get_recent_logs(db_path=db_path) == []


def test_get_recent_logs_newest_first_and_limit(db_path):
    for i in range(5):
        database.save_prediction(f"Place {i}", f"{i}.0 mm", "risk index 10.0/100", "LOW", db_path=db_path)
    rows = database.get_recent_logs(db_path=db_path)
    assert [r["location"] for r in rows] == [f"Place {i}" for i in (4, 3, 2, 1, 0)]
    assert len(database.get_recent_logs(2, db_path=db_path)) == 2
    assert database.get_recent_logs(2, db_path=db_path)[0]["location"] == "Place 4"


@pytest.mark.parametrize("bad_limit", [0, -1, "3", 3.5, True, None])
def test_get_recent_logs_rejects_invalid_limit(db_path, bad_limit):
    database.init_db(db_path=db_path)
    with pytest.raises(ValueError):
        database.get_recent_logs(bad_limit, db_path=db_path)


def test_clear_logs_returns_rowcount_and_preserves_watchlist(db_path):
    database.add_watchlist_location("Kedarnath", 30.7352, 79.0669, db_path=db_path)
    for i in range(3):
        database.save_prediction(f"Place {i}", "1.0 mm", "risk index 10.0/100", "LOW", db_path=db_path)
    assert database.clear_logs(db_path=db_path) == 3
    assert database.get_recent_logs(db_path=db_path) == []
    assert database.clear_logs(db_path=db_path) == 0
    assert [w["name"] for w in database.get_watchlist(db_path=db_path)] == ["Kedarnath"]


# ── watchlist ───────────────────────────────────────────────────────────


def test_add_and_get_watchlist(db_path):
    assert database.add_watchlist_location("Kedarnath", 30.7352, 79.0669, db_path=db_path) is True
    assert database.add_watchlist_location("Dehradun", 30.3165, 78.0322, db_path=db_path) is True
    rows = database.get_watchlist(db_path=db_path)
    assert rows == [
        {"name": "Dehradun", "lat": 30.3165, "lon": 78.0322},
        {"name": "Kedarnath", "lat": 30.7352, "lon": 79.0669},
    ]


def test_add_duplicate_is_false_case_insensitive_and_whitespace_normalized(db_path):
    assert database.add_watchlist_location("Kedarnath", 30.7352, 79.0669, db_path=db_path) is True
    assert database.add_watchlist_location("kedarnath", 30.0, 79.0, db_path=db_path) is False
    assert database.add_watchlist_location("  Kedarnath  ", 30.0, 79.0, db_path=db_path) is False
    rows = database.get_watchlist(db_path=db_path)
    assert len(rows) == 1
    assert rows[0]["name"] == "Kedarnath"  # original casing is kept


def test_get_watchlist_empty_when_empty(db_path):
    database.init_db(db_path=db_path)
    assert database.get_watchlist(db_path=db_path) == []


def test_remove_watchlist_location(db_path):
    database.add_watchlist_location("Kedarnath", 30.7352, 79.0669, db_path=db_path)
    database.add_watchlist_location("Dehradun", 30.3165, 78.0322, db_path=db_path)
    assert database.remove_watchlist_location("kedarnath", db_path=db_path) is True
    assert [w["name"] for w in database.get_watchlist(db_path=db_path)] == ["Dehradun"]
    assert database.remove_watchlist_location("Kedarnath", db_path=db_path) is False
    assert database.remove_watchlist_location("NeverAdded", db_path=db_path) is False


@pytest.mark.parametrize("bad_name", ["", "   ", None, 123])
def test_add_rejects_bad_name(db_path, bad_name):
    with pytest.raises(ValueError):
        database.add_watchlist_location(bad_name, 30.0, 79.0, db_path=db_path)


@pytest.mark.parametrize("bad_lat", [-91, 91, float("nan"), float("inf"), "30", None])
def test_add_rejects_bad_lat(db_path, bad_lat):
    with pytest.raises(ValueError):
        database.add_watchlist_location("Somewhere", bad_lat, 79.0, db_path=db_path)


@pytest.mark.parametrize("bad_lon", [-181, 181, float("nan"), float("inf"), "79", None])
def test_add_rejects_bad_lon(db_path, bad_lon):
    with pytest.raises(ValueError):
        database.add_watchlist_location("Somewhere", 30.0, bad_lon, db_path=db_path)


def test_add_accepts_boundary_coordinates(db_path):
    assert database.add_watchlist_location("North Pole", 90, 0, db_path=db_path) is True
    assert database.add_watchlist_location("Date Line", 0, 180, db_path=db_path) is True


# ── persistence ─────────────────────────────────────────────────────────


def test_records_survive_across_connections_and_reinit(db_path):
    database.init_db(db_path=db_path)
    database.save_prediction("Dehradun", "12.3 mm", "risk index 87.1/100", "HIGH", db_path=db_path)
    database.add_watchlist_location("Kedarnath", 30.7352, 79.0669, db_path=db_path)
    database.init_db(db_path=db_path)  # same path, again
    rows = database.get_recent_logs(db_path=db_path)
    assert len(rows) == 1 and rows[0]["location"] == "Dehradun"
    assert [w["name"] for w in database.get_watchlist(db_path=db_path)] == ["Kedarnath"]


def test_records_survive_module_reimport(db_path):
    database.save_prediction("Dehradun", "12.3 mm", "risk index 87.1/100", "HIGH", db_path=db_path)
    importlib.reload(database)
    assert len(database.get_recent_logs(db_path=db_path)) == 1


def test_helpers_work_without_init_db_called_first(db_path):
    # _ensure_schema runs lazily inside the connection helper.
    assert database.get_recent_logs(db_path=db_path) == []
    assert database.add_watchlist_location("Kedarnath", 30.7352, 79.0669, db_path=db_path) is True
    assert database.get_watchlist(db_path=db_path)[0]["name"] == "Kedarnath"


# ── error handling ──────────────────────────────────────────────────────


def test_connect_closes_connection_when_setup_fails(monkeypatch, db_path):
    """A failure inside connection setup must not leak the opened connection.

    Regression test: _connect() opened the connection and then ran PRAGMA
    statements and _ensure_schema() with no cleanup, so a failure there left
    the connection open (file handle + WAL lock held).
    """
    opened = []
    real_connect = sqlite3.connect

    def _recording_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", _recording_connect)
    monkeypatch.setattr(
        database,
        "_ensure_schema",
        lambda conn: (_ for _ in ()).throw(RuntimeError("simulated schema failure")),
    )
    with pytest.raises(RuntimeError, match="simulated schema failure"):
        database._connect(db_path)
    assert len(opened) == 1
    # A closed connection refuses further work.
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")


def test_all_helpers_propagate_on_broken_db(tmp_path):
    broken = tmp_path / "not-a-file"
    broken.mkdir()  # a directory where the database file should be
    with pytest.raises(sqlite3.Error):
        database.init_db(db_path=broken)
    with pytest.raises(sqlite3.Error):
        database.save_prediction("X", "1.0 mm", "risk index 1.0/100", "LOW", db_path=broken)
    with pytest.raises(sqlite3.Error):
        database.get_recent_logs(db_path=broken)
    with pytest.raises(sqlite3.Error):
        database.clear_logs(db_path=broken)
    with pytest.raises(sqlite3.Error):
        database.add_watchlist_location("X", 30.0, 79.0, db_path=broken)
    with pytest.raises(sqlite3.Error):
        database.remove_watchlist_location("X", db_path=broken)
    with pytest.raises(sqlite3.Error):
        database.get_watchlist(db_path=broken)


def test_failed_save_leaves_nothing_partial_and_watchlist_intact(db_path):
    database.save_prediction("Dehradun", "12.3 mm", "risk index 87.1/100", "HIGH", db_path=db_path)
    database.add_watchlist_location("Kedarnath", 30.7352, 79.0669, db_path=db_path)
    # Triggers that abort every write: a genuine mid-transaction failure
    # inside the real database (chmod-based read-only files do not stop
    # root, so they cannot simulate this here).
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TRIGGER fail_history_insert BEFORE INSERT ON prediction_history"
            " BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END"
        )
        conn.execute(
            "CREATE TRIGGER fail_watchlist_insert BEFORE INSERT ON watchlist"
            " BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END"
        )
        conn.execute(
            "CREATE TRIGGER fail_history_delete BEFORE DELETE ON prediction_history"
            " BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END"
        )
    # Every write fails, reads keep working, and nothing partial is stored.
    with pytest.raises(sqlite3.Error):
        database.save_prediction("Nowhere", "9.9 mm", "risk index 50.0/100", "LOW", db_path=db_path)
    with pytest.raises(sqlite3.Error):
        database.add_watchlist_location("Elsewhere", 31.0, 80.0, db_path=db_path)
    with pytest.raises(sqlite3.Error):
        database.clear_logs(db_path=db_path)
    assert len(database.get_recent_logs(db_path=db_path)) == 1
    assert database.get_recent_logs(db_path=db_path)[0]["location"] == "Dehradun"
    assert [w["name"] for w in database.get_watchlist(db_path=db_path)] == ["Kedarnath"]

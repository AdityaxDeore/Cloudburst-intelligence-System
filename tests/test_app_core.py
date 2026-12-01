import os
import sys
import tempfile
import types
from unittest.mock import MagicMock, patch


# Streamlit stub
streamlit = types.ModuleType("streamlit")


def _noop(*args, **kwargs):
    return None


streamlit.set_page_config = _noop
streamlit.markdown = _noop


def _cache_decorator(*args, **kwargs):
    def decorator(func):
        return func
    return decorator


streamlit.cache_data = _cache_decorator
streamlit.cache_resource = _cache_decorator


class _Context:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def __getattr__(self, name):
        return _noop


def _context(*args, **kwargs):
    return _Context()


streamlit.spinner = _context
streamlit.expander = _context
streamlit.status = _context
streamlit.form = _context
streamlit.container = _context
streamlit.popover = _context
streamlit.chat_message = _context
streamlit.tabs = lambda labels: tuple(_Context() for _ in labels)


class _StopApp(Exception):
    pass


def _raise_stop(*args, **kwargs):
    raise _StopApp()


streamlit.stop = _raise_stop


class _ColumnsContext:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def _columns(spec):
    count = spec if isinstance(spec, int) else len(spec)
    return tuple(_ColumnsContext() for _ in range(count))


streamlit.columns = _columns
streamlit.sidebar = _ColumnsContext()
streamlit.button = lambda *args, **kwargs: False
streamlit.checkbox = lambda *args, **kwargs: False


def _first_option(label, options=None, *args, **kwargs):
    if options is None:
        options = kwargs.get("options")
    return options[0] if options else None


streamlit.selectbox = _first_option
streamlit.radio = _first_option


def _slider(*args, **kwargs):
    if "value" in kwargs:
        return kwargs["value"]
    return args[2] if len(args) >= 3 else 0


streamlit.slider = _slider
streamlit.number_input = _slider
streamlit.text_input = lambda *args, **kwargs: ""
streamlit.text_area = lambda *args, **kwargs: ""


class _SessionState(dict):
    def __getattr__(self, name):
        return self.get(name)


streamlit.session_state = _SessionState()


def _streamlit_getattr(name):
    return lambda *args, **kwargs: _Context()


streamlit.__getattr__ = _streamlit_getattr
sys.modules["streamlit"] = streamlit


# Matplotlib stubs
matplotlib = types.ModuleType("matplotlib")
matplotlib_pyplot = types.ModuleType("matplotlib.pyplot")
matplotlib.pyplot = matplotlib_pyplot
sys.modules["matplotlib"] = matplotlib
sys.modules["matplotlib.pyplot"] = matplotlib_pyplot


# Folium stubs
folium = types.ModuleType("folium")
folium_plugins = types.ModuleType("folium.plugins")
folium_plugins.HeatMap = MagicMock()
folium_plugins.HeatMapWithTime = MagicMock()
folium_plugins.MarkerCluster = MagicMock()
folium.plugins = folium_plugins
sys.modules["folium"] = folium
sys.modules["folium.plugins"] = folium_plugins


streamlit_folium = types.ModuleType("streamlit_folium")
streamlit_folium.st_folium = MagicMock()
sys.modules["streamlit_folium"] = streamlit_folium


# dotenv stub
dotenv = types.ModuleType("dotenv")
dotenv.load_dotenv = _noop
sys.modules["dotenv"] = dotenv


# Network guard: keep the real ``requests`` module (other test modules rely on
# its exception classes, e.g. ``requests.Timeout``) and only make ``get`` fail,
# so importing the app never reaches the network. Stopped in teardown_module.
import requests

requests_get_patcher = patch.object(
    requests, "get", side_effect=requests.RequestException("network disabled in tests")
)
requests_get_patcher.start()


# Twilio stubs
twilio = types.ModuleType("twilio")
twilio_rest = types.ModuleType("twilio.rest")
twilio_rest.Client = MagicMock()
twilio.rest = twilio_rest
sys.modules["twilio"] = twilio
sys.modules["twilio.rest"] = twilio_rest


# Keep joblib.load patched for the lifetime of this module
joblib_load_patcher = patch("joblib.load", MagicMock())
joblib_load_patcher.start()

# Point the dashboard's database at a scratch directory BEFORE app.py is
# imported: importing the app runs the real init_db(), and without this the
# test suite would create data/prediction_history.sqlite3 in the repo.
_APP_TEST_DB_DIR = tempfile.mkdtemp(prefix="cloudburst-app-test-db-")
_APP_TEST_DB_PATH = os.path.join(_APP_TEST_DB_DIR, "prediction_history.sqlite3")
_PREVIOUS_PREDICTION_DB_PATH = os.environ.get("PREDICTION_DB_PATH")
os.environ["PREDICTION_DB_PATH"] = _APP_TEST_DB_PATH

import importlib.util

_spec = importlib.util.find_spec("src.prediction.app")
app = importlib.util.module_from_spec(_spec)
sys.modules["src.prediction.app"] = app
try:
    _spec.loader.exec_module(app)
except _StopApp:
    pass


def teardown_module(module):
    """Undo the module-level patches so they do not leak into other test files."""
    requests_get_patcher.stop()
    joblib_load_patcher.stop()
    if _PREVIOUS_PREDICTION_DB_PATH is None:
        os.environ.pop("PREDICTION_DB_PATH", None)
    else:
        os.environ["PREDICTION_DB_PATH"] = _PREVIOUS_PREDICTION_DB_PATH


def test_calculate_confidence_full_agreement():
    assert app.calculate_confidence(50, 50, 50, 50) == (100.0, "High", "#059669")

    

def test_calculate_confidence_no_models():
    assert app.calculate_confidence(None, None, None, None) == (85.0, "High", "#059669")


def test_calculate_confidence_single_model():
    assert app.calculate_confidence(42, None, None, None) == (85.0, "High", "#059669")


def test_calculate_confidence_wide_disagreement():
    assert app.calculate_confidence(0, 100, None, None) == (10.0, "Low", "#dc2626")


def test_calculate_confidence_partial_agreement():
    assert app.calculate_confidence(40, 60, None, None) == (75.0, "Moderate", "#d97706")

    

# Weather fetching goes through ``app.weather_service`` (src/weather). These
# tests drive the real Open-Meteo adapter with a fake HTTP client, so they
# exercise the same parsing the dashboard uses without touching the network.
from src.weather import WeatherService
from src.weather.open_meteo import ELEVATION_URL, FORECAST_URL, GEOCODING_URL, OpenMeteoProvider

_DEHRADUN = {"latitude": 30.27, "longitude": 78.0, "name": "Dehradun", "country": "India"}


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _RouteHttp:
    """Answers by URL; a route value is a payload dict or an exception to raise."""

    def __init__(self, routes):
        self.routes = routes

    def get(self, url, params=None, timeout=None):
        answer = self.routes[url]
        if isinstance(answer, Exception):
            raise answer
        return _FakeResponse(answer)


def _open_meteo_service(forecast, geocoding=None, elevation=640):
    routes = {
        GEOCODING_URL: geocoding if geocoding is not None else {"results": [_DEHRADUN]},
        FORECAST_URL: forecast,
        ELEVATION_URL: {"elevation": [elevation]},
    }
    return WeatherService(OpenMeteoProvider(http=_RouteHttp(routes)), log=lambda *_: None)


def test_open_meteo_weather_unknown_location():
    service = _open_meteo_service({"current": {}}, geocoding={"results": []})
    with patch.object(app, "weather_service", service):
        assert app.get_weather("Nowhere") is None


def test_open_meteo_weather_request_failure():
    service = _open_meteo_service(requests.RequestException("down"))
    with patch.object(app, "weather_service", service):
        assert app.get_weather("Dehradun") is None


def test_open_meteo_weather_empty_current():
    service = _open_meteo_service({"current": {}})
    with patch.object(app, "weather_service", service):
        assert app.get_weather("Dehradun") is None


def test_open_meteo_weather_parses_response():
    payload = {
        "current": {
            "temperature_2m": 21.26,
            "relative_humidity_2m": 80.04,
            "precipitation": 12.3,
            "surface_pressure": 1005.26,
            "wind_speed_10m": 36.0,
            "weather_code": 65,
            "cloud_cover": 90,
            "visibility": 5500,
        },
        "hourly": {
            "surface_pressure": [1008.26],
            "relative_humidity_2m": [75.04],
        },
    }
    with patch.object(app, "weather_service", _open_meteo_service(payload)):
        result = app.get_weather("Dehradun")
    assert result["precip"] == 12.3
    assert result["temp"] == 21.3
    assert result["humidity"] == 80.0
    assert result["pressure"] == 1005.3
    assert result["wind"] == 10.0
    assert result["vis"] == 5.5
    assert result["pressure_delta"] == -3.0
    assert result["humidity_delta"] == 5.0
    assert result["condition"] == "Heavy rain"
    assert result["name"] == "Dehradun"
    assert result["elevation"] == 640
    assert result["consensus"] is False


def test_open_meteo_weather_unknown_condition_code():
    payload = {"current": {"weather_code": 7}, "hourly": {}}
    with patch.object(app, "weather_service", _open_meteo_service(payload, elevation=0)):
        result = app.get_weather("Dehradun")
    assert result["condition"] == "Unknown"


def test_get_weather_delegates_to_weather_service():
    sentinel = {"name": "Dehradun", "consensus": False}
    service = MagicMock()
    service.current_weather.return_value = sentinel
    with patch.object(app, "weather_service", service):
        assert app.get_weather("Dehradun") is sentinel
    service.current_weather.assert_called_once_with("Dehradun")


def test_send_alert_without_recipients():
    with patch.object(app.smtplib, "SMTP") as smtp:
        result = app.send_alert("Advisory", "Body", [])
    assert result == (False, "Add at least one email recipient before sending an advisory.")
    smtp.assert_not_called()


def test_send_alert_sends_to_each_recipient():
    server = MagicMock()
    with patch.object(app, "SENDER_EMAIL", "alerts@example.com"):
        with patch.object(app, "SENDER_PASS", "secret"):
            with patch.object(app.smtplib, "SMTP", return_value=server) as smtp:
                result = app.send_alert("Advisory", "Body", ["a@example.com", "b@example.com"])
    assert result == (True, "Sent to 2 recipient(s)")
    smtp.assert_called_once_with("smtp.gmail.com", 587)
    server.starttls.assert_called_once_with()
    server.login.assert_called_once_with("alerts@example.com", "secret")
    assert server.send_message.call_count == 2
    server.quit.assert_called_once_with()


def test_send_alert_smtp_failure():
    with patch.object(app.smtplib, "SMTP", side_effect=Exception("connection refused")):
        result = app.send_alert("Advisory", "Body", ["a@example.com"])
    assert result == (False, "connection refused")


def test_send_sms_alert_success():
    client = MagicMock()
    with patch.object(app, "TWILIO_SID", "sid123"):
        with patch.object(app, "TWILIO_AUTH", "auth123"):
            with patch.object(app, "TWILIO_PHONE", "+10000000000"):
                with patch.object(app, "Client", return_value=client) as client_class:
                    result = app.send_sms_alert("Flood warning", "+8801000000000")
    assert result == (True, "SMS Sent")
    client_class.assert_called_once_with("sid123", "auth123")
    client.messages.create.assert_called_once_with(
        body="Flood warning", from_="+10000000000", to="+8801000000000"
    )


def test_send_sms_alert_failure():
    with patch.object(app, "Client", side_effect=Exception("bad credentials")):
        result = app.send_sms_alert("Flood warning", "+8801000000000")
    assert result == (False, "bad credentials")


    
# ── Persistent prediction database (issue #2) ─────────────────────────

from src.prediction import database as _database


def test_app_import_uses_tmp_database():
    # Importing app.py runs the real init_db(); it must land in the scratch
    # directory, never in data/ under the repo.
    assert app.DB_INIT_ERROR is None
    assert app.DB_AVAILABLE is True
    assert os.path.exists(_APP_TEST_DB_PATH)
    assert not os.path.exists(
        os.path.join(os.path.dirname(__file__), "..", "data", "prediction_history.sqlite3")
    )


def test_app_uses_real_database_functions_not_noop_fallbacks():
    for name in (
        "init_db",
        "save_prediction",
        "get_recent_logs",
        "clear_logs",
        "add_watchlist_location",
        "remove_watchlist_location",
        "get_watchlist",
    ):
        assert getattr(app, name).__module__ == "src.prediction.database"


def test_log_prediction_once_saves_once_per_session():
    app._log_prediction_once("Dehradun", "12.3 mm", "risk index 87.1/100", "HIGH")
    app._log_prediction_once("Dehradun", "12.3 mm", "risk index 87.1/100", "HIGH")
    rows = _database.get_recent_logs(db_path=_APP_TEST_DB_PATH)
    assert len([r for r in rows if r["location"] == "Dehradun"]) == 1


def test_log_prediction_once_saves_changed_prediction():
    app._log_prediction_once("Kedarnath", "4.0 mm", "risk index 20.0/100", "LOW")
    app._log_prediction_once("Kedarnath", "9.9 mm", "risk index 55.0/100", "MODERATE")
    rows = _database.get_recent_logs(db_path=_APP_TEST_DB_PATH)
    assert len([r for r in rows if r["location"] == "Kedarnath"]) == 2


def test_log_prediction_once_failed_save_does_not_update_dedup_state():
    import pytest

    key = ("Badrinath", "1.0 mm", "risk index 10.0/100", "LOW")
    with patch.object(app, "save_prediction", side_effect=Exception("disk full")):
        with pytest.raises(Exception, match="disk full"):
            app._log_prediction_once(*key)
    assert streamlit.session_state.get("_last_saved_prediction") != key
    # The retry succeeds once the database works again.
    assert app._log_prediction_once(*key) is True
    rows = _database.get_recent_logs(db_path=_APP_TEST_DB_PATH)
    assert len([r for r in rows if r["location"] == "Badrinath"]) == 1


def test_app_import_reports_database_init_failure():
    import importlib

    import pytest

    errors = []
    had_error_attr = "error" in streamlit.__dict__
    old_error = streamlit.__dict__.get("error")
    streamlit.error = errors.append
    blocker = tempfile.NamedTemporaryFile(delete=False)
    blocker.close()
    previous_env = os.environ.get("PREDICTION_DB_PATH")
    os.environ["PREDICTION_DB_PATH"] = os.path.join(
        blocker.name, "prediction_history.sqlite3"
    )
    try:
        try:
            importlib.reload(app)
        except _StopApp:
            pass
        assert app.DB_INIT_ERROR is not None
        assert app.DB_AVAILABLE is False
        assert any("unavailable" in message for message in errors)
    finally:
        if previous_env is None:
            os.environ.pop("PREDICTION_DB_PATH", None)
        else:
            os.environ["PREDICTION_DB_PATH"] = previous_env
        if had_error_attr:
            streamlit.error = old_error
        else:
            del streamlit.error
        os.unlink(blocker.name)
        try:
            importlib.reload(app)
        except _StopApp:
            pass
    assert app.DB_INIT_ERROR is None
    assert app.DB_AVAILABLE is True


def test_app_import_uses_dotenv_db_path(monkeypatch, tmp_path):
    """PREDICTION_DB_PATH from .env is the database opened at startup.

    Regression test: app.py used to call init_db() before load_dotenv(), so
    a path configured in .env was ignored at startup — the default database
    was created instead, while later operations used the .env path.
    """
    import importlib
    from pathlib import Path

    dotenv_path = tmp_path / "from-dotenv.sqlite3"
    # load_dotenv() with no argument searches upward from the calling file
    # (app.py), not from the working directory, so the .env belongs at the
    # repository root — exactly where a user keeps it. It is removed again
    # in the finally block below.
    repo_root = Path(app.__file__).resolve().parent.parent.parent
    env_file = repo_root / ".env"
    assert not env_file.exists(), "a repo-root .env already exists; refusing to overwrite it"
    env_file.write_text(f"PREDICTION_DB_PATH={dotenv_path}\n")
    default_db = _database.DEFAULT_DB_PATH
    default_existed = default_db.exists()
    default_mtime = default_db.stat().st_mtime_ns if default_existed else None

    # The real python-dotenv loader, not the module-level no-op stub: the
    # point of this test is that app.py loads .env before init_db().
    stub_dotenv = sys.modules["dotenv"]
    monkeypatch.delitem(sys.modules, "dotenv")
    import dotenv  # noqa: F401  (real loader from site-packages)

    monkeypatch.delenv("PREDICTION_DB_PATH", raising=False)
    try:
        try:
            importlib.reload(app)
        except _StopApp:
            pass
        assert app.DB_INIT_ERROR is None
        assert app.DB_AVAILABLE is True
        assert dotenv_path.exists()
        assert _database._resolve_db_path() == dotenv_path
        # A write through the imported app lands in the .env database.
        app.save_prediction("Dehradun", "12.3 mm", "risk index 87.1/100", "HIGH")
        rows = _database.get_recent_logs(db_path=dotenv_path)
        assert len(rows) == 1 and rows[0]["location"] == "Dehradun"
        # The default database was not created or touched by this import.
        assert default_db.exists() is default_existed
        if default_existed:
            assert default_db.stat().st_mtime_ns == default_mtime
    finally:
        env_file.unlink(missing_ok=True)
        sys.modules["dotenv"] = stub_dotenv
        # Restore the module-level scratch database before re-importing, so
        # the reload below cannot create the default database.
        os.environ["PREDICTION_DB_PATH"] = _APP_TEST_DB_PATH
        try:
            importlib.reload(app)
        except _StopApp:
            pass


def test_send_alert_trims_valid_recipients_before_smtp():
    server = MagicMock()
    with patch.object(app, "SENDER_EMAIL", "alerts@example.com"):
        with patch.object(app, "SENDER_PASS", "secret"):
            with patch.object(app.smtplib, "SMTP", return_value=server) as smtp:
                result = app.send_alert("Advisory", "Body", ["  a@example.com  "])
    assert result == (True, "Sent to 1 recipient(s)")
    smtp.assert_called_once_with("smtp.gmail.com", 587)
    sent_msg = server.send_message.call_args.args[0]
    assert sent_msg["To"] == "a@example.com"


def test_send_alert_rejects_invalid_or_whitespace_without_calling_smtp():
    for bad_recipients in [["   "], ["bad-email"], ["ok@example.com", "bad-email"], ["a@b\r\nBcc:c@d.com"]]:
        with patch.object(app.smtplib, "SMTP") as smtp:
            ok, message = app.send_alert("Advisory", "Body", bad_recipients)
        assert ok is False
        assert message
        smtp.assert_not_called()


def test_send_sms_alert_trims_valid_international_number():
    client = MagicMock()
    with patch.object(app, "TWILIO_SID", "sid123"):
        with patch.object(app, "TWILIO_AUTH", "auth123"):
            with patch.object(app, "TWILIO_PHONE", "+10000000000"):
                with patch.object(app, "Client", return_value=client) as client_class:
                    result = app.send_sms_alert("Flood warning", "  +919876543210  ")
    assert result == (True, "SMS Sent")
    client_class.assert_called_once_with("sid123", "auth123")
    client.messages.create.assert_called_once_with(
        body="Flood warning", from_="+10000000000", to="+919876543210"
    )


def test_send_sms_alert_rejects_empty_and_malformed_without_calling_twilio():
    for bad_number in [None, "", "   ", "9876543210", "+0123456789", "+123", "+1 415 555 2671"]:
        with patch.object(app, "Client") as client_class:
            ok, message = app.send_sms_alert("Flood warning", bad_number)
        assert ok is False
        assert message
        client_class.assert_not_called()


def test_render_manual_advisory_send_blocks_invalid_recipients_with_field_errors():
    from src.prediction.advisory_cooldown import AdvisoryCooldownService, InMemoryCooldownStore
    from datetime import timedelta

    service = AdvisoryCooldownService(InMemoryCooldownStore(), timedelta(minutes=30))
    errors = []
    with patch.object(app, "get_advisory_cooldown_service", return_value=service):
        with patch.object(app.st, "button", return_value=True):
            with patch.object(app.st, "error", side_effect=errors.append):
                with patch.object(app.smtplib, "SMTP") as smtp:
                    with patch.object(app, "Client") as client_class:
                        app.render_manual_advisory_send(
                            entry_key="test_invalid",
                            button_label="Send",
                            subject="Subj",
                            body="Body",
                            location="Dehradun",
                            severity="HIGH",
                            email_recipients=["invalid-email"],
                            sms_to="9876543210",
                        )
    smtp.assert_not_called()
    client_class.assert_not_called()
    assert len(errors) == 2
    assert errors[0].startswith("Email:")
    assert errors[1].startswith("SMS:")

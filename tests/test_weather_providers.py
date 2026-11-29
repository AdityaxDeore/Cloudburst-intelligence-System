"""Tests for the weather provider adapters and service (issue #20).

No test makes a network call: every request goes to ``FakeHttp``.

The equivalence tests run the pre-refactor app functions
(``tests/legacy_weather_reference.py``, a verbatim copy) and the new
``WeatherService`` against the same fake provider responses, and require the
same dashboard data and the same provider requests.
"""

import copy
import types
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import pytest
import requests

import legacy_weather_reference as legacy
from src.weather import (
    LocationNotFoundError,
    OpenMeteoProvider,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderTransportError,
    ProviderUnavailableError,
    WeatherAPIProvider,
    WeatherProviderError,
    build_weather_service,
    is_configured_api_key,
)

API_KEY = "test-secret-key-123"

WA_CURRENT = "api.weatherapi.com/v1/current.json"
WA_FORECAST = "api.weatherapi.com/v1/forecast.json"
OM_GEOCODE = "geocoding-api.open-meteo.com/v1/search"
OM_FORECAST = "api.open-meteo.com/v1/forecast"
OM_ELEVATION = "api.open-meteo.com/v1/elevation"


# ─────────────────────────────────────────────────────────────────────────────
# Fake HTTP layer
# ─────────────────────────────────────────────────────────────────────────────

class FakeResponse:
    def __init__(self, status_code=200, payload=None, invalid_json=False):
        self.status_code = status_code
        self._payload = payload
        self._invalid_json = invalid_json

    def json(self):
        if self._invalid_json:
            raise requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0)
        return copy.deepcopy(self._payload)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


def ok(payload):
    return FakeResponse(200, payload)


class FakeHttp:
    """Routes requests by host+path (scheme ignored) and records them.

    Query parameters from the URL string and from ``params=`` are merged and
    stringified, so ``url?a=1`` and ``url, params={"a": 1}`` compare equal.
    A route value is a FakeResponse, an exception instance to raise, or a
    list of either (consumed in order for repeated calls).
    """

    def __init__(self, routes):
        self.routes = {k: (list(v) if isinstance(v, list) else v) for k, v in routes.items()}
        self.calls = []

    def get(self, url, params=None, timeout=None):
        parts = urlsplit(url)
        endpoint = parts.netloc + parts.path
        merged = dict(parse_qsl(parts.query, keep_blank_values=True))
        merged.update({k: str(v) for k, v in (params or {}).items()})
        self.calls.append({"scheme": parts.scheme, "endpoint": endpoint, "params": merged, "timeout": timeout})
        if endpoint not in self.routes:
            raise AssertionError(f"unexpected request to {endpoint}")
        result = self.routes[endpoint]
        if isinstance(result, list):
            result = result.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def requests_made(self):
        return [(c["endpoint"], c["params"]) for c in self.calls]


# ─────────────────────────────────────────────────────────────────────────────
# Provider payloads
# ─────────────────────────────────────────────────────────────────────────────

WEATHERAPI_CURRENT = {
    "location": {"name": "Dehradun", "country": "India", "lat": 30.32, "lon": 78.03},
    "current": {
        "temp_c": 18.4, "precip_mm": 2.35, "humidity": 82, "pressure_mb": 1009.0,
        "wind_kph": 14.4, "wind_dir": "SW", "feelslike_c": 17.9, "vis_km": 6.0,
        "uv": 3.0, "cloud": 75, "condition": {"text": "Light rain"},
    },
}

WEATHERAPI_CURRENT_MINIMAL = {
    "location": {"name": "Kedarnath", "country": "India", "lat": 30.73, "lon": 79.07},
    "current": {
        "temp_c": 9, "precip_mm": 12, "humidity": 97, "pressure_mb": 995,
        "wind_kph": 7, "condition": {"text": "Heavy rain"},
    },
}

OPEN_METEO_CONSENSUS = {
    "current": {
        "temperature_2m": 16.2, "relative_humidity_2m": 90, "precipitation": 1.1,
        "surface_pressure": 1004.6, "wind_speed_10m": 10.8,
    },
    "hourly": {
        "surface_pressure": [1007.9, 1006.1, 1005.0, 1004.6],
        "relative_humidity_2m": [80, 84, 88, 90],
    },
}

OPEN_METEO_CURRENT = {
    "current": {
        "temperature_2m": 16.24, "relative_humidity_2m": 91, "precipitation": 0.4,
        "surface_pressure": 1004.62, "wind_speed_10m": 12.6, "weather_code": 63,
        "cloud_cover": 96, "visibility": 8350,
    },
    "hourly": {"surface_pressure": [1008.1, 1004.62], "relative_humidity_2m": [83, 91]},
}

GEOCODE = {"results": [{"name": "Dehradun", "latitude": 30.3165, "longitude": 78.0322, "country": "India"}]}
ELEVATION = {"elevation": [640.0]}

OPEN_METEO_FORECAST = {
    "hourly": {
        "time": ["2026-11-29T23:00", "2026-11-30T00:00", "2026-11-30T01:00"],
        "precipitation": [0.2, None, 1.4],
        "relative_humidity_2m": [88, 90, 93],
    }
}

WEATHERAPI_FORECAST = {
    "forecast": {"forecastday": [
        {"hour": [{"time": "2026-11-29 23:00", "precip_mm": 0.1, "humidity": 85}]},
        {"hour": [{"time": "2026-11-30 00:00", "precip_mm": 0.0, "humidity": 87},
                  {"time": "2026-11-30 01:00", "precip_mm": 2.4, "humidity": 92}]},
    ]}
}


# ─────────────────────────────────────────────────────────────────────────────
# Equivalence with the pre-refactor implementation
# ─────────────────────────────────────────────────────────────────────────────

def run_legacy(monkeypatch, api_key, routes, fn, query):
    http = FakeHttp(routes)
    fake_requests = types.SimpleNamespace(
        get=http.get, RequestException=requests.RequestException,
        Timeout=requests.Timeout, HTTPError=requests.HTTPError,
    )
    monkeypatch.setattr(legacy, "requests", fake_requests)
    monkeypatch.setattr(legacy, "WEATHER_API_KEY", api_key)
    return getattr(legacy, fn)(query), http


def run_new(api_key, routes, method, query):
    http = FakeHttp(routes)
    service = build_weather_service(api_key, http=http, log=lambda message: None)
    return getattr(service, method)(query), http


CURRENT_SCENARIOS = {
    "weatherapi_with_consensus": (API_KEY, "Dehradun", {
        WA_CURRENT: ok(WEATHERAPI_CURRENT), OM_FORECAST: ok(OPEN_METEO_CONSENSUS), OM_ELEVATION: ok(ELEVATION)}),
    "weatherapi_minimal_fields_with_consensus": (API_KEY, "Kedarnath", {
        WA_CURRENT: ok(WEATHERAPI_CURRENT_MINIMAL), OM_FORECAST: ok(OPEN_METEO_CONSENSUS), OM_ELEVATION: ok(ELEVATION)}),
    "weatherapi_consensus_http_error": (API_KEY, "Dehradun", {
        WA_CURRENT: ok(WEATHERAPI_CURRENT), OM_FORECAST: FakeResponse(503), OM_ELEVATION: ok(ELEVATION)}),
    "weatherapi_consensus_timeout": (API_KEY, "Dehradun", {
        WA_CURRENT: ok(WEATHERAPI_CURRENT), OM_FORECAST: requests.Timeout("slow"), OM_ELEVATION: ok(ELEVATION)}),
    "weatherapi_consensus_without_hourly": (API_KEY, "Dehradun", {
        WA_CURRENT: ok(WEATHERAPI_CURRENT), OM_FORECAST: ok({"current": OPEN_METEO_CONSENSUS["current"]}),
        OM_ELEVATION: ok(ELEVATION)}),
    "weatherapi_consensus_without_current": (API_KEY, "Dehradun", {
        WA_CURRENT: ok(WEATHERAPI_CURRENT), OM_FORECAST: ok({"hourly": OPEN_METEO_CONSENSUS["hourly"]}),
        OM_ELEVATION: ok(ELEVATION)}),
    "weatherapi_elevation_unavailable": (API_KEY, "Dehradun", {
        WA_CURRENT: ok(WEATHERAPI_CURRENT), OM_FORECAST: ok(OPEN_METEO_CONSENSUS), OM_ELEVATION: FakeResponse(500)}),
    "weatherapi_http_error": (API_KEY, "Dehradun", {WA_CURRENT: FakeResponse(401, {"error": {}})}),
    "weatherapi_connection_error": (API_KEY, "Dehradun", {WA_CURRENT: requests.ConnectionError("down")}),
    "open_meteo_city": (None, "Dehradun", {
        OM_GEOCODE: ok(GEOCODE), OM_FORECAST: ok(OPEN_METEO_CURRENT), OM_ELEVATION: ok(ELEVATION)}),
    "open_meteo_coordinates": (None, "30.7346,79.0669", {
        OM_FORECAST: ok(OPEN_METEO_CURRENT), OM_ELEVATION: ok(ELEVATION)}),
    "open_meteo_placeholder_key": ("your_weather_api_key_here", "Dehradun", {
        OM_GEOCODE: ok(GEOCODE), OM_FORECAST: ok(OPEN_METEO_CURRENT), OM_ELEVATION: ok(ELEVATION)}),
    "open_meteo_without_hourly_history": (None, "Dehradun", {
        OM_GEOCODE: ok(GEOCODE), OM_FORECAST: ok({"current": OPEN_METEO_CURRENT["current"]}),
        OM_ELEVATION: ok(ELEVATION)}),
    "open_meteo_unknown_weather_code": (None, "Dehradun", {
        OM_GEOCODE: ok(GEOCODE),
        OM_FORECAST: ok({**OPEN_METEO_CURRENT, "current": {**OPEN_METEO_CURRENT["current"], "weather_code": 7}}),
        OM_ELEVATION: ok(ELEVATION)}),
    "open_meteo_unknown_city": (None, "Atlantis", {OM_GEOCODE: ok({"results": []})}),
    "open_meteo_no_current": (None, "Dehradun", {OM_GEOCODE: ok(GEOCODE), OM_FORECAST: ok({"hourly": {}})}),
    "open_meteo_geocoding_error": (None, "Dehradun", {OM_GEOCODE: FakeResponse(500)}),
    "open_meteo_forecast_timeout": (None, "Dehradun", {
        OM_GEOCODE: ok(GEOCODE), OM_FORECAST: requests.Timeout("slow")}),
}


@pytest.mark.parametrize("scenario", sorted(CURRENT_SCENARIOS))
def test_current_weather_matches_previous_implementation(monkeypatch, scenario):
    api_key, query, routes = CURRENT_SCENARIOS[scenario]
    expected, legacy_http = run_legacy(monkeypatch, api_key, routes, "get_weather", query)
    actual, new_http = run_new(api_key, routes, "current_weather", query)

    assert actual == expected
    if expected is not None:
        assert [type(actual[k]) for k in expected] == [type(expected[k]) for k in expected]
    # Same providers called, in the same order, with the same parameters.
    assert new_http.requests_made() == legacy_http.requests_made()


FORECAST_SCENARIOS = {
    "weatherapi": (API_KEY, "Dehradun", {WA_FORECAST: ok(WEATHERAPI_FORECAST)}),
    "weatherapi_http_error": (API_KEY, "Dehradun", {WA_FORECAST: FakeResponse(403)}),
    "weatherapi_malformed": (API_KEY, "Dehradun", {
        WA_FORECAST: ok({"forecast": {"forecastday": [{"hour": [{"time": "2026-11-29 23:00"}]}]}})}),
    "open_meteo_city": (None, "Dehradun", {OM_GEOCODE: ok(GEOCODE), OM_FORECAST: ok(OPEN_METEO_FORECAST)}),
    "open_meteo_coordinates": (None, "30.7346,79.0669", {OM_FORECAST: ok(OPEN_METEO_FORECAST)}),
    "open_meteo_unknown_city": (None, "Atlantis", {OM_GEOCODE: ok({})}),
    "open_meteo_http_error": (None, "Dehradun", {OM_GEOCODE: ok(GEOCODE), OM_FORECAST: FakeResponse(502)}),
}


@pytest.mark.parametrize("scenario", sorted(FORECAST_SCENARIOS))
def test_forecast_matches_previous_implementation(monkeypatch, scenario):
    api_key, query, routes = FORECAST_SCENARIOS[scenario]
    expected, legacy_http = run_legacy(monkeypatch, api_key, routes, "get_forecast", query)
    actual, new_http = run_new(api_key, routes, "forecast", query)

    assert actual == expected
    assert new_http.requests_made() == legacy_http.requests_made()


# ─────────────────────────────────────────────────────────────────────────────
# Normalized contract
# ─────────────────────────────────────────────────────────────────────────────

def test_weatherapi_observation_uses_canonical_units():
    http = FakeHttp({WA_CURRENT: ok(WEATHERAPI_CURRENT)})
    obs = WeatherAPIProvider(API_KEY, http=http).current_conditions("Dehradun")

    assert obs.provider == "WeatherAPI"
    assert (obs.location.latitude, obs.location.longitude, obs.location.name) == (30.32, 78.03, "Dehradun")
    assert obs.wind_speed_ms == pytest.approx(4.0)  # 14.4 km/h
    assert obs.pressure_hpa == 1009.0
    assert obs.feels_like_c == 17.9
    assert obs.condition == "Light rain"


def test_open_meteo_observation_uses_canonical_units():
    http = FakeHttp({OM_FORECAST: ok(OPEN_METEO_CURRENT)})
    provider = OpenMeteoProvider(http=http)
    obs = provider.current_conditions(provider.resolve_location("30.7,79.0"))

    assert obs.provider == "Open-Meteo"
    assert obs.wind_speed_ms == pytest.approx(3.5)  # 12.6 km/h
    assert obs.visibility_km == round(8350 / 1000, 1)  # m -> km, one decimal as before
    assert obs.condition == "Rain"
    assert obs.pressure_3h_ago_hpa == 1008.1
    assert obs.humidity_3h_ago_pct == 83


@pytest.mark.parametrize("payload, provider_name", [
    (OPEN_METEO_FORECAST, "open_meteo"), (WEATHERAPI_FORECAST, "weatherapi")])
def test_forecast_keeps_full_provider_timestamps(payload, provider_name):
    if provider_name == "weatherapi":
        hours = WeatherAPIProvider(API_KEY, http=FakeHttp({WA_FORECAST: ok(payload)})).hourly_forecast("x")
    else:
        provider = OpenMeteoProvider(http=FakeHttp({OM_FORECAST: ok(payload)}))
        hours = provider.hourly_forecast(provider.resolve_location("30.7,79.0"))
    # The normalized contract keeps the date, so a later change (issue #9)
    # can label midnight crossings; the dashboard still gets HH:MM today.
    assert [h.local_time[:10] for h in hours] == ["2026-11-29", "2026-11-30", "2026-11-30"]


# ─────────────────────────────────────────────────────────────────────────────
# Error classification
# ─────────────────────────────────────────────────────────────────────────────

def test_timeout_is_a_transport_timeout():
    provider = OpenMeteoProvider(http=FakeHttp({OM_GEOCODE: requests.Timeout("slow")}))
    with pytest.raises(ProviderTimeoutError) as info:
        provider.resolve_location("Dehradun")
    assert isinstance(info.value, ProviderTransportError)


def test_connection_failure_is_a_transport_error():
    provider = WeatherAPIProvider(API_KEY, http=FakeHttp({WA_CURRENT: requests.ConnectionError("dns")}))
    with pytest.raises(ProviderTransportError) as info:
        provider.current_conditions("Dehradun")
    assert not isinstance(info.value, ProviderTimeoutError)


@pytest.mark.parametrize("status", [400, 401, 403, 429, 500, 503])
def test_error_status_is_a_response_error(status):
    provider = WeatherAPIProvider(API_KEY, http=FakeHttp({WA_CURRENT: FakeResponse(status, {})}))
    with pytest.raises(ProviderResponseError) as info:
        provider.current_conditions("Dehradun")
    assert info.value.status_code == status


def test_invalid_json_is_a_response_error():
    provider = OpenMeteoProvider(http=FakeHttp({OM_GEOCODE: FakeResponse(200, invalid_json=True)}))
    with pytest.raises(ProviderResponseError):
        provider.resolve_location("Dehradun")


@pytest.mark.parametrize("payload", [
    [],                                                        # not an object
    {"location": WEATHERAPI_CURRENT["location"]},              # no current section
    {**WEATHERAPI_CURRENT, "current": {**WEATHERAPI_CURRENT["current"], "temp_c": "warm"}},
    {**WEATHERAPI_CURRENT, "current": {**WEATHERAPI_CURRENT["current"], "condition": None}},
    {**WEATHERAPI_CURRENT, "location": {"name": "x", "country": "y", "lat": None, "lon": 1}},
])
def test_malformed_weatherapi_payload_is_a_response_error(payload):
    provider = WeatherAPIProvider(API_KEY, http=FakeHttp({WA_CURRENT: ok(payload)}))
    with pytest.raises(ProviderResponseError):
        provider.current_conditions("Dehradun")


@pytest.mark.parametrize("route, payload, call", [
    (OM_GEOCODE, {"results": [{"name": "x"}]}, "geocode"),
    (OM_FORECAST, {"current": {"temperature_2m": None}}, "current"),
    (OM_FORECAST, {"current": {"temperature_2m": 1}, "hourly": {"surface_pressure": ["a"]}}, "current"),
    (OM_FORECAST, {"hourly": {"time": [1, 2]}}, "forecast"),
    (OM_FORECAST, {"current": {"surface_pressure": "high"}}, "consensus"),
    (OM_ELEVATION, {"elevation": []}, "elevation"),
])
def test_malformed_open_meteo_payload_is_a_response_error(route, payload, call):
    provider = OpenMeteoProvider(http=FakeHttp({route: ok(payload)}))
    place = provider.resolve_location("30.7,79.0")
    actions = {
        "geocode": lambda: provider.resolve_location("Dehradun"),
        "current": lambda: provider.current_conditions(place),
        "forecast": lambda: provider.hourly_forecast(place),
        "consensus": lambda: provider.consensus_sample(30.7, 79.0),
        "elevation": lambda: provider.elevation(30.7, 79.0),
    }
    with pytest.raises(ProviderResponseError):
        actions[call]()


def test_unknown_location_is_location_not_found():
    provider = OpenMeteoProvider(http=FakeHttp({OM_GEOCODE: ok({"results": []})}))
    with pytest.raises(LocationNotFoundError):
        provider.resolve_location("Atlantis")


@pytest.mark.parametrize("key", [None, "", "your_weather_api_key_here", "YOUR_WEATHER_API_KEY"])
def test_weatherapi_without_a_real_key_is_unavailable(key):
    assert not is_configured_api_key(key)
    with pytest.raises(ProviderUnavailableError):
        WeatherAPIProvider(key, http=FakeHttp({}))


def test_service_uses_open_meteo_when_weatherapi_is_unavailable():
    service = build_weather_service(None, http=FakeHttp({}))
    assert service.weatherapi is None
    assert service.primary_provider == "Open-Meteo"
    assert build_weather_service(API_KEY, http=FakeHttp({})).primary_provider == "WeatherAPI"


def test_all_provider_errors_share_a_base_class():
    for cls in (ProviderUnavailableError, ProviderTransportError, ProviderTimeoutError,
                ProviderResponseError, LocationNotFoundError):
        assert issubclass(cls, WeatherProviderError)


# ─────────────────────────────────────────────────────────────────────────────
# Credentials and transport
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("failure", [
    requests.ConnectionError(f"Max retries exceeded with url: /v1/current.json?key={API_KEY}&q=x"),
    requests.Timeout(f"Read timed out. (url=/v1/current.json?key={API_KEY})"),
    FakeResponse(401, {"error": {"message": "API key is invalid"}}),
    FakeResponse(200, invalid_json=True),
])
def test_api_key_never_appears_in_errors_or_logs(failure):
    logs = []
    service = build_weather_service(API_KEY, http=FakeHttp({WA_CURRENT: failure, WA_FORECAST: failure}),
                                    log=logs.append)
    assert service.current_weather("Dehradun") is None
    assert service.forecast("Dehradun") == []
    assert logs, "failures should be logged"
    for message in logs:
        assert API_KEY not in message

    with pytest.raises(WeatherProviderError) as info:
        service.weatherapi.current_conditions("Dehradun")
    assert API_KEY not in str(info.value)
    # The requests exception (whose text can contain the URL) is not chained.
    assert info.value.__cause__ is None
    assert info.value.__context__ is None or info.value.__suppress_context__
    assert API_KEY not in repr(service.weatherapi)


def test_weatherapi_key_is_sent_as_a_parameter_over_https():
    http = FakeHttp({WA_CURRENT: ok(WEATHERAPI_CURRENT), WA_FORECAST: ok(WEATHERAPI_FORECAST)})
    provider = WeatherAPIProvider(API_KEY, http=http)
    provider.current_conditions("Dehradun")
    provider.hourly_forecast("Dehradun")
    for call in http.calls:
        assert call["scheme"] == "https"
        assert call["params"]["key"] == API_KEY


def test_app_module_no_longer_builds_provider_requests():
    source = (Path(__file__).resolve().parents[1] / "src" / "prediction" / "app.py").read_text(encoding="utf-8")
    for fragment in ("weatherapi.com", "open-meteo.com", "requests.get", "import requests"):
        assert fragment not in source

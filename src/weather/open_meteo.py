"""Open-Meteo adapter (no API key required).

Covers geocoding, current conditions, the consensus sample used to cross-check
WeatherAPI, hourly forecasts and elevation. Open-Meteo reports wind in km/h and
visibility in metres; both are converted here.
"""

from typing import List, Optional

import requests

from .errors import LocationNotFoundError, ProviderResponseError
from .http import get_json, optional_number, require_number, status_below_400, status_is_200
from .models import ConsensusSample, CurrentObservation, HourlyForecast, Location

PROVIDER = "Open-Meteo"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"

WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Drizzle",
    55: "Heavy drizzle", 61: "Slight rain", 63: "Rain", 65: "Heavy rain",
    80: "Rain showers", 81: "Heavy rain showers", 82: "Violent rain showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Severe thunderstorm",
}

CURRENT_FIELDS = (
    "temperature_2m,relative_humidity_2m,precipitation,surface_pressure,"
    "wind_speed_10m,weather_code,cloud_cover,visibility"
)
CONSENSUS_FIELDS = "temperature_2m,relative_humidity_2m,precipitation,surface_pressure,wind_speed_10m"
TREND_FIELDS = "surface_pressure,relative_humidity_2m"


def parse_coordinates(query: str) -> Optional[Location]:
    """Returns a Location for a ``"lat,lon"`` query, or None for a place name.

    Behavior is unchanged from the original app helper: values are not range
    checked here (coordinate validation is tracked separately in issue #8).
    """
    try:
        lat, lon = (float(value.strip()) for value in query.split(",", maxsplit=1))
    except (ValueError, AttributeError):
        return None
    return Location(latitude=lat, longitude=lon, name=query, country="")


def _first(values) -> Optional[float]:
    """First element of an hourly series (the value ~3 hours ago), if any."""
    if isinstance(values, list) and values:
        return values[0]
    return None


class OpenMeteoProvider:
    def __init__(self, http=requests, timeout: float = 8, short_timeout: float = 5):
        self.http = http
        self.timeout = timeout
        # The consensus and elevation lookups are optional enrichments and
        # have always used a shorter timeout.
        self.short_timeout = short_timeout

    def resolve_location(self, query: str) -> Location:
        """Turns a city name or ``"lat,lon"`` pair into a Location."""
        coordinates = parse_coordinates(query)
        if coordinates is not None:
            return coordinates

        payload = get_json(
            self.http, PROVIDER, GEOCODING_URL,
            {"name": query, "count": 1, "language": "en", "format": "json"},
            self.timeout, accept_status=status_below_400,
        )
        results = payload.get("results", [])
        if not results:
            raise LocationNotFoundError(PROVIDER, "no place matched the location query")
        match = results[0]
        try:
            return Location(
                latitude=require_number(match["latitude"], PROVIDER, "latitude"),
                longitude=require_number(match["longitude"], PROVIDER, "longitude"),
                name=match["name"],
                country=match.get("country", ""),
            )
        except (KeyError, TypeError, AttributeError):
            raise ProviderResponseError(PROVIDER, "geocoding result is missing required fields") from None

    def current_conditions(self, location: Location) -> CurrentObservation:
        payload = get_json(
            self.http, PROVIDER, FORECAST_URL,
            {
                "latitude": location.latitude, "longitude": location.longitude,
                "current": CURRENT_FIELDS, "hourly": TREND_FIELDS,
                "past_hours": 3, "forecast_hours": 1,
            },
            self.timeout, accept_status=status_below_400,
        )
        current = payload.get("current", {})
        if not current or not isinstance(current, dict):
            raise ProviderResponseError(PROVIDER, "response has no current conditions")
        hourly = payload.get("hourly", {}) or {}
        if not isinstance(hourly, dict):
            raise ProviderResponseError(PROVIDER, "hourly section is not an object")

        temperature = require_number(current.get("temperature_2m", 0), PROVIDER, "temperature_2m")
        wind_kmh = require_number(current.get("wind_speed_10m", 0), PROVIDER, "wind_speed_10m")
        visibility_m = require_number(current.get("visibility", 0), PROVIDER, "visibility")
        return CurrentObservation(
            provider=PROVIDER,
            location=location,
            precipitation_mm=require_number(current.get("precipitation", 0), PROVIDER, "precipitation"),
            temperature_c=temperature,
            feels_like_c=temperature,  # Open-Meteo does not report apparent temperature here
            humidity_pct=require_number(current.get("relative_humidity_2m", 0), PROVIDER, "relative_humidity_2m"),
            pressure_hpa=require_number(current.get("surface_pressure", 0), PROVIDER, "surface_pressure"),
            wind_speed_ms=wind_kmh / 3.6,
            condition=WEATHER_CODES.get(current.get("weather_code"), "Unknown"),
            wind_direction=None,
            visibility_km=round(visibility_m / 1000, 1),
            uv_index=None,
            cloud_cover_pct=current.get("cloud_cover"),
            pressure_3h_ago_hpa=optional_number(_first(hourly.get("surface_pressure")), PROVIDER, "surface_pressure[0]"),
            humidity_3h_ago_pct=optional_number(_first(hourly.get("relative_humidity_2m")), PROVIDER, "relative_humidity_2m[0]"),
        )

    def consensus_sample(self, latitude, longitude) -> ConsensusSample:
        """Open-Meteo values at a WeatherAPI location, for the consensus blend."""
        payload = get_json(
            self.http, PROVIDER, FORECAST_URL,
            {
                "latitude": latitude, "longitude": longitude,
                "current": CONSENSUS_FIELDS, "past_hours": 3, "hourly": TREND_FIELDS,
            },
            self.short_timeout, accept_status=status_is_200,
        )
        current = payload.get("current", {}) or {}
        hourly = payload.get("hourly", {}) or {}
        if not isinstance(current, dict) or not isinstance(hourly, dict):
            raise ProviderResponseError(PROVIDER, "consensus response has an unexpected shape")
        return ConsensusSample(
            temperature_c=optional_number(current.get("temperature_2m"), PROVIDER, "temperature_2m"),
            humidity_pct=optional_number(current.get("relative_humidity_2m"), PROVIDER, "relative_humidity_2m"),
            pressure_hpa=optional_number(current.get("surface_pressure"), PROVIDER, "surface_pressure"),
            wind_speed_kmh=optional_number(current.get("wind_speed_10m"), PROVIDER, "wind_speed_10m"),
            pressure_3h_ago_hpa=optional_number(_first(hourly.get("surface_pressure")), PROVIDER, "surface_pressure[0]"),
            humidity_3h_ago_pct=optional_number(_first(hourly.get("relative_humidity_2m")), PROVIDER, "relative_humidity_2m[0]"),
        )

    def hourly_forecast(self, location: Location) -> List[HourlyForecast]:
        payload = get_json(
            self.http, PROVIDER, FORECAST_URL,
            {
                "latitude": location.latitude, "longitude": location.longitude,
                "hourly": "precipitation,relative_humidity_2m", "forecast_days": 3,
            },
            self.timeout, accept_status=status_below_400,
        )
        hourly = payload.get("hourly", {}) or {}
        if not isinstance(hourly, dict):
            raise ProviderResponseError(PROVIDER, "hourly section is not an object")
        times = hourly.get("time", []) or []
        if not all(isinstance(t, str) for t in times):
            raise ProviderResponseError(PROVIDER, "forecast timestamps are not strings")
        return [
            HourlyForecast(local_time=t, precipitation_mm=p, humidity_pct=h)
            for t, p, h in zip(times, hourly.get("precipitation", []) or [],
                               hourly.get("relative_humidity_2m", []) or [])
        ]

    def elevation(self, latitude, longitude):
        payload = get_json(
            self.http, PROVIDER, ELEVATION_URL,
            {"latitude": latitude, "longitude": longitude},
            self.short_timeout, accept_status=status_is_200,
        )
        try:
            return payload.get("elevation", [0])[0]
        except (IndexError, TypeError, KeyError):
            raise ProviderResponseError(PROVIDER, "elevation response is malformed") from None

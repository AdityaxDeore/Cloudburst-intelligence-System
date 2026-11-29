"""WeatherAPI.com adapter (requires ``WEATHER_API_KEY``).

The key is sent as a query parameter. It is never written into a URL string
that this code logs, and errors raised here never include the request URL.
WeatherAPI reports wind in km/h, which is converted to m/s here.
"""

from typing import List, Optional, Tuple

import requests

from .errors import ProviderResponseError, ProviderUnavailableError
from .http import get_json, require_number, status_is_200
from .models import CurrentObservation, HourlyForecast, Location

PROVIDER = "WeatherAPI"
CURRENT_URL = "https://api.weatherapi.com/v1/current.json"
FORECAST_URL = "https://api.weatherapi.com/v1/forecast.json"
PLACEHOLDER_MARKER = "your_weather_api_key"


def is_configured_api_key(api_key: Optional[str]) -> bool:
    """True only for a real key, not empty and not the sample placeholder."""
    return bool(api_key and PLACEHOLDER_MARKER not in api_key.lower())


class WeatherAPIProvider:
    def __init__(self, api_key: Optional[str], http=requests, timeout: float = 8):
        if not is_configured_api_key(api_key):
            raise ProviderUnavailableError(PROVIDER, "WEATHER_API_KEY is not configured")
        self._api_key = api_key
        self.http = http
        self.timeout = timeout

    def __repr__(self) -> str:  # never expose the key
        return f"WeatherAPIProvider(timeout={self.timeout})"

    def current_conditions(self, query: str) -> CurrentObservation:
        payload = get_json(
            self.http, PROVIDER, CURRENT_URL,
            {"key": self._api_key, "q": query}, self.timeout, accept_status=status_is_200,
        )
        try:
            current = payload["current"]
            loc = payload["location"]
            location = Location(
                latitude=require_number(loc["lat"], PROVIDER, "location.lat"),
                longitude=require_number(loc["lon"], PROVIDER, "location.lon"),
                name=loc["name"],
                country=loc["country"],
            )
            temperature = require_number(current["temp_c"], PROVIDER, "temp_c")
            wind_kph = require_number(current["wind_kph"], PROVIDER, "wind_kph")
            return CurrentObservation(
                provider=PROVIDER,
                location=location,
                precipitation_mm=require_number(current["precip_mm"], PROVIDER, "precip_mm"),
                temperature_c=temperature,
                feels_like_c=current.get("feelslike_c", temperature),
                humidity_pct=require_number(current["humidity"], PROVIDER, "humidity"),
                pressure_hpa=require_number(current["pressure_mb"], PROVIDER, "pressure_mb"),
                wind_speed_ms=wind_kph / 3.6,
                condition=current["condition"]["text"],
                wind_direction=current.get("wind_dir"),
                visibility_km=current.get("vis_km"),
                uv_index=current.get("uv"),
                cloud_cover_pct=current.get("cloud"),
            )
        except (KeyError, TypeError, AttributeError):
            raise ProviderResponseError(PROVIDER, "current conditions response is missing required fields") from None

    def hourly_forecast(self, query: str, days: int = 3) -> List[HourlyForecast]:
        payload = get_json(
            self.http, PROVIDER, FORECAST_URL,
            {"key": self._api_key, "q": query, "days": days}, self.timeout, accept_status=status_is_200,
        )
        try:
            hours = []
            for day in payload.get("forecast", {}).get("forecastday", []):
                for hour in day.get("hour", []):
                    if not isinstance(hour["time"], str):
                        raise TypeError
                    hours.append(HourlyForecast(
                        local_time=hour["time"],
                        precipitation_mm=hour["precip_mm"],
                        humidity_pct=hour["humidity"],
                    ))
            return hours
        except (KeyError, TypeError, AttributeError):
            raise ProviderResponseError(PROVIDER, "forecast response is missing required fields") from None

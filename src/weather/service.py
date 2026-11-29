"""Provider selection, consensus blending and the dashboard data contract.

The Streamlit app calls :class:`WeatherService` and never talks to a provider
directly. Provider selection and the consensus rules are unchanged from the
original in-app implementation (see ``docs/weather-providers.md``):

* No usable ``WEATHER_API_KEY``: Open-Meteo supplies current conditions,
  forecast and elevation.
* Key configured: WeatherAPI supplies current conditions and forecast. An
  Open-Meteo sample at the same coordinates then provides the 3-hour pressure
  and humidity trends and an 80/20 (Open-Meteo/WeatherAPI) blend for humidity,
  pressure and wind. Temperature and precipitation stay 100% WeatherAPI. If the
  sample fails, WeatherAPI values are used alone and ``consensus`` is False.
* A WeatherAPI failure is not retried with Open-Meteo (that fallback is issue #5).
"""

from typing import Callable, Dict, List, Optional

import requests

from .errors import LocationNotFoundError, WeatherProviderError
from .models import ConsensusSample, CurrentObservation, HourlyForecast
from .open_meteo import OpenMeteoProvider
from .weatherapi import WeatherAPIProvider, is_configured_api_key

PLACEHOLDER = "—"

Log = Callable[[str], None]


def _or_placeholder(value):
    return PLACEHOLDER if value is None else value


def _pick(sample_value, fallback):
    return fallback if sample_value is None else sample_value


def observation_to_dashboard(
    observation: CurrentObservation,
    elevation,
    pressure_delta=0,
    humidity_delta=0,
    consensus: bool = False,
) -> Dict:
    """The ``wx`` dict consumed by the dashboard and the prediction pipeline."""
    location = observation.location
    return {
        "precip": round(observation.precipitation_mm, 2),
        "temp": round(observation.temperature_c, 1),
        "humidity": round(observation.humidity_pct, 1),
        "pressure": round(observation.pressure_hpa, 1),
        "wind": round(observation.wind_speed_ms, 2),
        "pressure_delta": pressure_delta,
        "humidity_delta": humidity_delta,
        "wind_dir": _or_placeholder(observation.wind_direction),
        "feelslike": observation.feels_like_c,
        "vis": _or_placeholder(observation.visibility_km),
        "uv": _or_placeholder(observation.uv_index),
        "cloud": _or_placeholder(observation.cloud_cover_pct),
        "condition": observation.condition,
        "lat": location.latitude,
        "lon": location.longitude,
        "elevation": elevation,
        "name": location.name,
        "country": location.country,
        "consensus": consensus,
    }


def forecast_to_dashboard(hours: List[HourlyForecast]) -> List[Dict]:
    """The forecast rows used by the trend chart: ``HH:MM`` labels as before."""
    return [
        {"time": hour.local_time[-5:], "precip": hour.precipitation_mm, "humidity": hour.humidity_pct}
        for hour in hours
    ]


def apply_consensus(observation: CurrentObservation, sample: ConsensusSample) -> Dict:
    """Blends an Open-Meteo sample into a WeatherAPI observation.

    Returns the blended values and trend deltas. Deltas use the Open-Meteo
    current value minus its value ~3 hours earlier, falling back to the
    WeatherAPI value when Open-Meteo did not report a current value.
    """
    humidity = observation.humidity_pct
    pressure = observation.pressure_hpa
    wind = observation.wind_speed_ms

    pressure_delta = 0
    humidity_delta = 0
    if sample.pressure_3h_ago_hpa is not None:
        pressure_delta = round(_pick(sample.pressure_hpa, pressure) - sample.pressure_3h_ago_hpa, 2)
    if sample.humidity_3h_ago_pct is not None:
        humidity_delta = round(_pick(sample.humidity_pct, humidity) - sample.humidity_3h_ago_pct, 2)

    # Temperature and precipitation intentionally stay WeatherAPI-only: Open-Meteo's
    # coarse model grid is strongly biased in narrow Himalayan valleys.
    blended_humidity = (humidity * 0.20) + (_pick(sample.humidity_pct, humidity) * 0.80)
    blended_pressure = (pressure * 0.20) + (_pick(sample.pressure_hpa, pressure) * 0.80)
    sample_wind = _pick(sample.wind_speed_kmh, wind * 3.6) / 3.6  # km/h -> m/s
    blended_wind = (wind * 0.20) + (sample_wind * 0.80)

    return {
        "humidity_pct": blended_humidity,
        "pressure_hpa": blended_pressure,
        "wind_speed_ms": blended_wind,
        "pressure_delta": pressure_delta,
        "humidity_delta": humidity_delta,
    }


class WeatherService:
    def __init__(self, open_meteo: OpenMeteoProvider,
                 weatherapi: Optional[WeatherAPIProvider] = None, log: Log = print):
        self.open_meteo = open_meteo
        self.weatherapi = weatherapi
        self.log = log

    @property
    def primary_provider(self) -> str:
        return "WeatherAPI" if self.weatherapi is not None else "Open-Meteo"

    def elevation(self, latitude, longitude):
        """Elevation in metres, or 0 when the lookup fails (optional enrichment)."""
        try:
            return self.open_meteo.elevation(latitude, longitude)
        except WeatherProviderError as error:
            self.log(f"Elevation lookup failed: {error}")
            return 0

    def current_weather(self, query: str) -> Optional[Dict]:
        """Dashboard ``wx`` dict for a city name or ``"lat,lon"``; None on failure."""
        if self.weatherapi is None:
            return self._open_meteo_current(query)
        return self._weatherapi_current(query)

    def forecast(self, query: str) -> List[Dict]:
        """Dashboard forecast rows; an empty list on failure."""
        try:
            if self.weatherapi is not None:
                hours = self.weatherapi.hourly_forecast(query)
            else:
                hours = self.open_meteo.hourly_forecast(self.open_meteo.resolve_location(query))
        except LocationNotFoundError:
            return []
        except WeatherProviderError as error:
            self.log(f"Forecast error: {error}")
            return []
        return forecast_to_dashboard(hours)

    def _open_meteo_current(self, query: str) -> Optional[Dict]:
        try:
            observation = self.open_meteo.current_conditions(self.open_meteo.resolve_location(query))
        except LocationNotFoundError:
            return None
        except WeatherProviderError as error:
            self.log(f"Open-Meteo weather error: {error}")
            return None

        location = observation.location
        pressure_delta = humidity_delta = 0
        if observation.pressure_3h_ago_hpa is not None:
            pressure_delta = round(observation.pressure_hpa - observation.pressure_3h_ago_hpa, 2)
        if observation.humidity_3h_ago_pct is not None:
            humidity_delta = round(observation.humidity_pct - observation.humidity_3h_ago_pct, 2)
        return observation_to_dashboard(
            observation,
            elevation=self.elevation(location.latitude, location.longitude),
            pressure_delta=pressure_delta,
            humidity_delta=humidity_delta,
            consensus=False,
        )

    def _weatherapi_current(self, query: str) -> Optional[Dict]:
        try:
            observation = self.weatherapi.current_conditions(query)
        except WeatherProviderError as error:
            self.log(f"Primary weather API error: {error}")
            return None

        location = observation.location
        pressure_delta = humidity_delta = 0
        consensus = False
        try:
            sample = self.open_meteo.consensus_sample(location.latitude, location.longitude)
        except WeatherProviderError as error:
            self.log(f"Open-Meteo consensus failed (continuing with WeatherAPI only): {error}")
        else:
            blended = apply_consensus(observation, sample)
            observation = CurrentObservation(**{
                **observation.__dict__,
                "humidity_pct": blended["humidity_pct"],
                "pressure_hpa": blended["pressure_hpa"],
                "wind_speed_ms": blended["wind_speed_ms"],
            })
            pressure_delta = blended["pressure_delta"]
            humidity_delta = blended["humidity_delta"]
            consensus = True

        return observation_to_dashboard(
            observation,
            elevation=self.elevation(location.latitude, location.longitude),
            pressure_delta=pressure_delta,
            humidity_delta=humidity_delta,
            consensus=consensus,
        )


def build_weather_service(api_key: Optional[str], http=requests, log: Log = print) -> WeatherService:
    """Creates the service the app uses, picking providers from the key."""
    weatherapi = WeatherAPIProvider(api_key, http=http) if is_configured_api_key(api_key) else None
    return WeatherService(OpenMeteoProvider(http=http), weatherapi, log=log)

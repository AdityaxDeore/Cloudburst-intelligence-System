"""Normalized weather data returned by every provider adapter.

All unit conversions happen inside the adapters, so these objects always use
the units in the field names:

* temperatures in degrees Celsius
* precipitation in millimetres
* pressure in hectopascals (hPa, equal to millibars)
* humidity and cloud cover in percent
* wind speed in metres per second (consensus samples keep the raw km/h value)
* visibility in kilometres

``None`` means the provider did not report that value. Timestamps are kept
exactly as the provider returned them, in the forecast location's local time;
no timezone conversion is applied.
"""

from dataclasses import dataclass
from typing import Optional, Union

Number = Union[int, float]


@dataclass(frozen=True)
class Location:
    latitude: Number
    longitude: Number
    name: str
    country: str = ""


@dataclass(frozen=True)
class CurrentObservation:
    """Current conditions for one location from one provider."""

    provider: str
    location: Location
    precipitation_mm: Number
    temperature_c: Number
    feels_like_c: Number
    humidity_pct: Number
    pressure_hpa: Number
    wind_speed_ms: Number
    condition: str
    wind_direction: Optional[str] = None
    visibility_km: Optional[Number] = None
    uv_index: Optional[Number] = None
    cloud_cover_pct: Optional[Number] = None
    # Values from about three hours earlier, used for the trend deltas.
    pressure_3h_ago_hpa: Optional[Number] = None
    humidity_3h_ago_pct: Optional[Number] = None


@dataclass(frozen=True)
class ConsensusSample:
    """Open-Meteo values used to cross-check a WeatherAPI observation.

    Any field may be ``None`` when Open-Meteo did not return it; the caller then
    keeps the WeatherAPI value for that field.
    """

    temperature_c: Optional[Number] = None
    humidity_pct: Optional[Number] = None
    pressure_hpa: Optional[Number] = None
    wind_speed_kmh: Optional[Number] = None
    pressure_3h_ago_hpa: Optional[Number] = None
    humidity_3h_ago_pct: Optional[Number] = None


@dataclass(frozen=True)
class HourlyForecast:
    """One forecast hour.

    ``local_time`` is the provider's timestamp string, unchanged
    (e.g. ``"2026-11-29 14:00"`` from WeatherAPI, ``"2026-11-29T14:00"`` from
    Open-Meteo). Values are passed through as returned and may be ``None``.
    """

    local_time: str
    precipitation_mm: Optional[Number]
    humidity_pct: Optional[Number]

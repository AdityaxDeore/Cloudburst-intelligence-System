"""Weather provider adapters and the normalized interface used by the app.

See ``docs/weather-providers.md`` for the data contract, units, error types and
the fallback/consensus rules.
"""

from .errors import (
    LocationNotFoundError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderTransportError,
    ProviderUnavailableError,
    WeatherProviderError,
)
from .models import ConsensusSample, CurrentObservation, HourlyForecast, Location
from .open_meteo import OpenMeteoProvider
from .service import WeatherService, build_weather_service
from .weatherapi import WeatherAPIProvider, is_configured_api_key

__all__ = [
    "ConsensusSample", "CurrentObservation", "HourlyForecast", "Location",
    "LocationNotFoundError", "OpenMeteoProvider", "ProviderResponseError",
    "ProviderTimeoutError", "ProviderTransportError", "ProviderUnavailableError",
    "WeatherAPIProvider", "WeatherProviderError", "WeatherService",
    "build_weather_service", "is_configured_api_key",
]

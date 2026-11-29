"""Error types raised by weather provider adapters.

Messages are built only from the provider name, a short description and (when
relevant) the HTTP status. They never include request URLs, query parameters or
the text of the underlying ``requests`` exception, because those can contain the
WeatherAPI key.
"""

from typing import Optional


class WeatherProviderError(Exception):
    """Base class for every provider failure."""

    def __init__(self, provider: str, message: str, status_code: Optional[int] = None):
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.status_code = status_code


class ProviderUnavailableError(WeatherProviderError):
    """The provider cannot be used at all, e.g. no API key is configured."""


class ProviderTransportError(WeatherProviderError):
    """The request did not complete (connection error, DNS failure, ...)."""


class ProviderTimeoutError(ProviderTransportError):
    """The request did not complete within its timeout."""


class ProviderResponseError(WeatherProviderError):
    """The provider answered, but with an error status or an unusable payload."""


class LocationNotFoundError(WeatherProviderError):
    """The location query did not match any place."""

"""Shared HTTP helper for provider adapters.

The HTTP client is injected (anything with a ``requests``-style
``get(url, params=..., timeout=...)``), so tests can supply a fake and never
touch the network.
"""

from typing import Any, Callable, Dict, Mapping, Optional

import requests

from .errors import (
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderTransportError,
)


def status_is_200(status: int) -> bool:
    return status == 200


def status_below_400(status: int) -> bool:
    """Matches ``Response.raise_for_status()``: 4xx and 5xx are errors."""
    return status < 400


def get_json(
    http,
    provider: str,
    url: str,
    params: Optional[Mapping[str, Any]],
    timeout: float,
    accept_status: Callable[[int], bool] = status_is_200,
) -> Dict[str, Any]:
    """GETs ``url`` and returns the decoded JSON object.

    Raises ProviderTimeoutError / ProviderTransportError when the request does
    not complete, and ProviderResponseError for a rejected status or a payload
    that is not a JSON object. Exceptions are raised ``from None`` so the
    original ``requests`` error, whose text can include the full URL and the
    API key, is not chained into tracebacks or logs.
    """
    try:
        response = http.get(url, params=params, timeout=timeout)
    except requests.Timeout:
        raise ProviderTimeoutError(provider, f"request timed out after {timeout}s") from None
    except requests.RequestException as exc:
        raise ProviderTransportError(provider, f"request failed ({type(exc).__name__})") from None

    status = response.status_code
    if not accept_status(status):
        raise ProviderResponseError(provider, f"unexpected HTTP status {status}", status_code=status)
    try:
        payload = response.json()
    except ValueError:
        raise ProviderResponseError(provider, "response was not valid JSON", status_code=status) from None
    if not isinstance(payload, dict):
        raise ProviderResponseError(provider, "response was not a JSON object", status_code=status)
    return payload


def require_number(value: Any, provider: str, field: str):
    """Returns ``value`` unchanged if it is an int or float, else raises."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProviderResponseError(provider, f"field {field!r} is missing or not a number")
    return value


def optional_number(value: Any, provider: str, field: str):
    """Like require_number, but ``None`` is allowed and returned as-is."""
    return None if value is None else require_number(value, provider, field)

# Weather providers

All weather data reaches the app through the `src/weather` package. The
Streamlit app (`src/prediction/app.py`) only calls `WeatherService` through two
cached wrappers, `get_weather(city)` and `get_forecast(city)`, and never builds
provider URLs itself.

Verified against `src/weather/` and `tests/test_weather_providers.py` on the
branch that introduced this package (issue #20).

## Modules

| Module | Responsibility |
|---|---|
| `src/weather/weatherapi.py` | WeatherAPI.com: current conditions and hourly forecast (needs `WEATHER_API_KEY`) |
| `src/weather/open_meteo.py` | Open-Meteo (no key): geocoding, current conditions, consensus sample, hourly forecast, elevation |
| `src/weather/http.py` | Shared GET + JSON decoding and error classification |
| `src/weather/models.py` | Normalized data classes returned by the adapters |
| `src/weather/errors.py` | Error types |
| `src/weather/service.py` | Provider selection, consensus blending, conversion to the dashboard format |

The HTTP client is injected (`build_weather_service(api_key, http=...)`), so
tests use a fake client and make no network calls.

## Normalized data contract

Adapters convert units at the boundary. Field names state the unit.

`CurrentObservation`

| Field | Unit / meaning |
|---|---|
| `provider` | `"WeatherAPI"` or `"Open-Meteo"` |
| `location` | `Location(latitude, longitude, name, country)` |
| `precipitation_mm` | mm |
| `temperature_c`, `feels_like_c` | °C (Open-Meteo reports no apparent temperature, so `feels_like_c` equals `temperature_c`) |
| `humidity_pct` | % |
| `pressure_hpa` | hPa (= mb) |
| `wind_speed_ms` | m/s (both providers report km/h; divided by 3.6) |
| `condition` | text (Open-Meteo weather codes are mapped to text; unknown codes become `"Unknown"`) |
| `wind_direction`, `uv_index` | WeatherAPI only, otherwise `None` |
| `visibility_km` | km (Open-Meteo metres / 1000, rounded to 1 decimal) |
| `cloud_cover_pct` | % |
| `pressure_3h_ago_hpa`, `humidity_3h_ago_pct` | Open-Meteo hourly values about 3 hours earlier, used for trend deltas |

`HourlyForecast(local_time, precipitation_mm, humidity_pct)` keeps the
provider's full timestamp string unchanged (WeatherAPI `"YYYY-MM-DD HH:MM"`,
Open-Meteo `"YYYY-MM-DDTHH:MM"`), in the location's local time. No timezone
conversion is applied. Values may be `None` when the provider has a gap.

`ConsensusSample` holds the Open-Meteo values used for the consensus blend;
any field may be `None`.

### Dashboard format

`WeatherService.current_weather()` returns the same `wx` dict the dashboard
used before this refactor: `precip`, `temp`, `humidity`, `pressure`, `wind`,
`pressure_delta`, `humidity_delta`, `wind_dir`, `feelslike`, `vis`, `uv`,
`cloud`, `condition`, `lat`, `lon`, `elevation`, `name`, `country`,
`consensus`. Values are rounded as before (precipitation and wind to 2
decimals; temperature, humidity and pressure to 1), and values a provider does
not report are shown as `"—"`.

`WeatherService.forecast()` returns `[{"time": "HH:MM", "precip", "humidity"}]`,
the same rows as before. The full timestamp is still available in the
normalized `HourlyForecast` objects.

## Provider selection, fallback and consensus

This behavior is unchanged by the refactor.

1. **No usable key** (`WEATHER_API_KEY` empty, or containing the sample text
   `your_weather_api_key`): Open-Meteo provides current conditions, forecast
   and elevation. A `"lat,lon"` query is used directly; anything else is
   geocoded first.
2. **Key configured:** WeatherAPI provides current conditions and the forecast.
   An Open-Meteo sample at WeatherAPI's coordinates is then used for:
   - `pressure_delta` / `humidity_delta`: Open-Meteo current value minus its
     value ~3 hours earlier (the WeatherAPI value is used if Open-Meteo has no
     current value). Without hourly history the delta is `0`.
   - an **80/20 blend** (80% Open-Meteo, 20% WeatherAPI) of humidity,
     pressure and wind.
   - Temperature and precipitation stay **100% WeatherAPI**: Open-Meteo's
     coarse model grid is strongly biased in narrow Himalayan valleys.
   - `consensus` is `True` when the sample was used. If the sample request
     fails, WeatherAPI values are used alone, the deltas are `0` and
     `consensus` is `False`.
3. **WeatherAPI fails** (error status, network failure, malformed response):
   `current_weather()` returns `None` and `forecast()` returns `[]`. There is
   no automatic switch to Open-Meteo yet; that fallback is issue #5.
4. **Elevation** is an optional enrichment: if the lookup fails, it is `0`.

## Errors

All adapter errors derive from `WeatherProviderError` and carry the provider
name and, where relevant, the HTTP `status_code`.

| Error | Meaning |
|---|---|
| `ProviderUnavailableError` | The provider cannot be used, e.g. no WeatherAPI key |
| `ProviderTransportError` | The request did not complete (connection failure, DNS, ...) |
| `ProviderTimeoutError` | Subclass of `ProviderTransportError`: the request timed out |
| `ProviderResponseError` | Error HTTP status, invalid JSON, or missing/non-numeric required fields |
| `LocationNotFoundError` | Geocoding returned no match |

`WeatherService` catches these, logs a short message and returns the empty
results described above, so the dashboard behaves as it did before.

## Credentials

- The WeatherAPI key is sent as a request parameter over HTTPS.
- Error messages are built only from the provider name, a description and the
  HTTP status. They never contain request URLs, parameters, or the text of the
  underlying `requests` exception, and that exception is not chained (`from
  None`), so the key cannot leak into logs or tracebacks.
- `WeatherAPIProvider.__repr__` does not include the key.

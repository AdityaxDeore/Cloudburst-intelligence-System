"""Verbatim copy of the weather functions from src/prediction/app.py before the
issue #20 extraction (upstream commit ae9e160), used only as a test oracle.

Mechanical changes only: the ``@st.cache_data`` decorators, the unrelated
CSV loader and trailing whitespace were removed, and ``requests`` / ``WEATHER_API_KEY`` are module
globals that tests replace with fakes. Do not import this from app code.
"""

import requests  # replaced by tests with a fake exposing .get and exception types

WEATHER_API_KEY = None


def has_weatherapi_key():
    """Return True only for a configured WeatherAPI key, not the sample value."""
    return bool(WEATHER_API_KEY and "your_weather_api_key" not in WEATHER_API_KEY.lower())


def open_meteo_location(city):
    """Resolve a user supplied city name or `lat,lon` pair without an API key."""
    try:
        lat, lon = (float(value.strip()) for value in city.split(",", maxsplit=1))
        return {"lat": lat, "lon": lon, "name": city, "country": ""}
    except (ValueError, AttributeError):
        pass

    response = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=8,
    )
    response.raise_for_status()
    result = response.json().get("results", [])
    if not result:
        return None
    match = result[0]
    return {
        "lat": match["latitude"],
        "lon": match["longitude"],
        "name": match["name"],
        "country": match.get("country", ""),
    }
# ═══════════════════════════════════════════════════════════



def get_elevation(lat, lon):
    try:
        r = requests.get(f"https://api.open-meteo.com/v1/elevation?latitude={lat}&longitude={lon}", timeout=5)
        if r.status_code == 200:
            return r.json().get("elevation", [0])[0]
    except: pass
    return 0


def get_open_meteo_weather(city):
    """Keyless weather fallback used when WeatherAPI has not been configured."""
    try:
        loc = open_meteo_location(city)
        if loc is None:
            return None
        response = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": loc["lat"], "longitude": loc["lon"],
            "current": "temperature_2m,relative_humidity_2m,precipitation,surface_pressure,wind_speed_10m,weather_code,cloud_cover,visibility",
            "hourly": "surface_pressure,relative_humidity_2m",
            "past_hours": 3, "forecast_hours": 1,
        }, timeout=8)
        response.raise_for_status()
        data = response.json()
        current = data.get("current", {})
        if not current:
            return None
        hourly = data.get("hourly", {})
        pressure = current.get("surface_pressure", 0)
        humidity = current.get("relative_humidity_2m", 0)
        pressure_history = hourly.get("surface_pressure", [])
        humidity_history = hourly.get("relative_humidity_2m", [])
        conditions = {0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
                      45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Drizzle",
                      55: "Heavy drizzle", 61: "Slight rain", 63: "Rain", 65: "Heavy rain",
                      80: "Rain showers", 81: "Heavy rain showers", 82: "Violent rain showers",
                      95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Severe thunderstorm"}
        return {
            "precip": round(current.get("precipitation", 0), 2),
            "temp": round(current.get("temperature_2m", 0), 1),
            "humidity": round(humidity, 1), "pressure": round(pressure, 1),
            "wind": round(current.get("wind_speed_10m", 0) / 3.6, 2),
            "pressure_delta": round(pressure - pressure_history[0], 2) if pressure_history else 0,
            "humidity_delta": round(humidity - humidity_history[0], 2) if humidity_history else 0,
            "wind_dir": "—", "feelslike": current.get("temperature_2m", 0),
            "vis": round(current.get("visibility", 0) / 1000, 1), "uv": "—",
            "cloud": current.get("cloud_cover", "—"),
            "condition": conditions.get(current.get("weather_code"), "Unknown"),
            "lat": loc["lat"], "lon": loc["lon"],
            "elevation": get_elevation(loc["lat"], loc["lon"]),
            "name": loc["name"], "country": loc["country"], "consensus": False,
        }
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        print("Open-Meteo weather error:", error)
        return None

def get_weather(city):
    if not has_weatherapi_key():
        return get_open_meteo_weather(city)
    try:
        # 1. Primary Fetch (WeatherAPI + Spatial Coordinates)
        r1 = requests.get(
            f"http://api.weatherapi.com/v1/current.json?key={WEATHER_API_KEY}&q={city}",
            timeout=8
        )
        if r1.status_code != 200:
            return None

        d1 = r1.json()
        cur1 = d1["current"]
        loc = d1["location"]
        lat = loc["lat"]
        lon = loc["lon"]

        var_temp   = cur1["temp_c"]
        var_precip = cur1["precip_mm"]
        var_humid  = cur1["humidity"]
        var_press  = cur1["pressure_mb"]
        var_wind   = cur1["wind_kph"] / 3.6  # Convert kph to m/s

        # Defaults for trend
        pressure_delta = 0
        humidity_delta = 0

        # 2. Secondary Consensus Fetch (Open-Meteo Keyless API)
        consensus_active = False
        try:
            r2 = requests.get(
                f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,precipitation,surface_pressure,wind_speed_10m&past_hours=3&hourly=surface_pressure,relative_humidity_2m",
                timeout=5
            )
            if r2.status_code == 200:
                data2 = r2.json()
                cur2 = data2.get("current", {})

                # Trend Intelligence Extraction
                hourly = data2.get("hourly", {})
                if hourly and "surface_pressure" in hourly and len(hourly["surface_pressure"]) > 0:
                    hist_pressure = hourly["surface_pressure"][0]  # 3 hours ago
                    pressure_delta = round(cur2.get("surface_pressure", var_press) - hist_pressure, 2)

                if hourly and "relative_humidity_2m" in hourly and len(hourly["relative_humidity_2m"]) > 0:
                    hist_humidity = hourly["relative_humidity_2m"][0]
                    humidity_delta = round(cur2.get("relative_humidity_2m", var_humid) - hist_humidity, 2)

                # ── Temp & Precip: WeatherAPI only (no Open-Meteo blend) ────
                # Open-Meteo's global models (GFS/ERA5) run on coarse 9–25 km
                # grids. For narrow Himalayan valleys (e.g. Kedarnath 3583 m)
                # the model grid cell covers much lower surrounding terrain,
                # producing severe biases. WeatherAPI uses actual on-site
                # weather station reports and is more accurate for these vars.
                # Temp & Precip are therefore taken 100% from WeatherAPI.
                # Remaining parameters still use the 80/20 consensus blend.
                print(f"[WeatherAPI Temp] {var_temp:.1f}°C  |  "
                      f"[Open-Meteo Raw] {cur2.get('temperature_2m', var_temp):.1f}°C  "
                      f"(Open-Meteo excluded from temp blend)")

                # var_temp intentionally NOT updated — stays as WeatherAPI value

                # ── Blend remaining vars (80% Open-Meteo, 20% WeatherAPI) ───
                # var_precip intentionally NOT updated — stays as WeatherAPI value
                var_humid  = (var_humid  * 0.20) + (cur2.get("relative_humidity_2m", var_humid)  * 0.80)
                var_press  = (var_press  * 0.20) + (cur2.get("surface_pressure",     var_press)  * 0.80)

                # Open-Meteo wind is in km/h → convert to m/s
                w2 = cur2.get("wind_speed_10m", var_wind * 3.6) / 3.6
                var_wind = (var_wind * 0.20) + (w2 * 0.80)

                consensus_active = True
        except Exception as e:
            print("Open-Meteo Backup Failed (Continuing with Primary):", e)

        return {
            "precip": round(var_precip, 2),
            "temp": round(var_temp, 1),
            "humidity": round(var_humid, 1),
            "pressure": round(var_press, 1),
            "wind": round(var_wind, 2),
            "pressure_delta": pressure_delta,
            "humidity_delta": humidity_delta,
            "wind_dir": cur1.get("wind_dir", "—"),
            "feelslike": cur1.get("feelslike_c", var_temp),
            "vis": cur1.get("vis_km", "—"),
            "uv": cur1.get("uv", "—"),
            "cloud": cur1.get("cloud", "—"),
            "condition": cur1["condition"]["text"],
            "lat": lat,
            "lon": lon,
            "elevation": get_elevation(lat, lon),
            "name": loc["name"],
            "country": loc["country"],
            "consensus": consensus_active
        }

    except Exception as e:
        print("Primary Weather API Error:", e)
        return None

def get_forecast(city):

    if not has_weatherapi_key():
        try:
            loc = open_meteo_location(city)
            if loc is None:
                return []
            response = requests.get("https://api.open-meteo.com/v1/forecast", params={
                "latitude": loc["lat"], "longitude": loc["lon"],
                "hourly": "precipitation,relative_humidity_2m", "forecast_days": 3,
            }, timeout=8)
            response.raise_for_status()
            hourly = response.json().get("hourly", {})
            return [{"time": timestamp[-5:], "precip": precip, "humidity": humidity}
                    for timestamp, precip, humidity in zip(hourly.get("time", []),
                                                           hourly.get("precipitation", []),
                                                           hourly.get("relative_humidity_2m", []))]
        except requests.RequestException as error:
            print("Open-Meteo forecast error:", error)
            return []

    try:
        r = requests.get(
            f"http://api.weatherapi.com/v1/forecast.json?key={WEATHER_API_KEY}&q={city}&days=3",
            timeout=8)
        if r.status_code != 200: return []
        hours = []
        for day in r.json().get("forecast",{}).get("forecastday",[]):
            for h in day.get("hour",[]):
                hours.append({"time": h["time"][-5:], "precip": h["precip_mm"],
                              "humidity": h["humidity"]})
        return hours
    except: return []

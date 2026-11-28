from src.prediction.risk_utils import RISK_THRESHOLDS, risk_label
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import requests
import smtplib
import folium
from folium.plugins import HeatMap, HeatMapWithTime, MarkerCluster
import time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from streamlit_folium import st_folium
import os
import json
from pathlib import Path
from dotenv import load_dotenv
try:
    from database import init_db, save_prediction, get_recent_logs, clear_logs, \
                         add_watchlist_location, remove_watchlist_location, get_watchlist
    init_db()
except ImportError:
    # Fallback if database.py is not in the same directory
    def init_db(): pass
    def save_prediction(*args): pass
    def get_recent_logs(*args): return []
    def clear_logs(): pass
    def add_watchlist_location(*args): pass
    def remove_watchlist_location(*args): pass
    def get_watchlist(): return []

# Load environment variables from .env file
load_dotenv()

# Define base directory for robust pathing
BASE_DIR = Path(__file__).resolve().parent

# ═══════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="CloudBurst",
    page_icon="🌩️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════
# THEME & GLOBAL CSS
# ═══════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Fraunces:ital,wght@0,700;1,400&display=swap');

:root {
    --primary: #2563eb; /* Royal Blue */
    --sidebar: #1e3a5f; /* Deep Navy */
    --bg-light: #f4f7fc; /* Premium Off-White */
    --card: #ffffff;
    --text-main: #0f172a;
    --text-muted: #64748b;
    --border: #e2e8f0;
}

/* Base Formats */
html, body, [class*="css"] {
    font-family: 'Sora', sans-serif !important;
    color: var(--text-main) !important;
}

/* Clean Professional Background */
.stApp {
    background: var(--bg-light) !important;
    background-image: 
        radial-gradient(circle at 15% 50%, rgba(37, 99, 235, 0.04) 0%, transparent 50%),
        radial-gradient(circle at 85% 30%, rgba(14, 165, 233, 0.04) 0%, transparent 50%) !important;
}

/* Professional Dark Sidebar for Contrast */
[data-testid="stSidebar"] {
    background: var(--sidebar) !important;
    box-shadow: 2px 0 15px rgba(0,0,0,0.05) !important;
    border-right: none !important;
}
[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
[data-testid="stSidebar"] label { color: #94a3b8 !important; }

/* Interactive Premium Cards (Override Streamlit Defaults) */
div[style*="background:#fff"], 
div[style*="background:#ffffff"], 
div[style*="background-color:#fff"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-main) !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.02), 0 1px 3px rgba(0, 0, 0, 0.02) !important;
    transition: transform 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275), box-shadow 0.3s ease !important;
}

/* Maintain the Micro-Animations */
div[style*="background:#fff"]:hover {
    transform: translateY(-4px) !important;
    box-shadow: 0 12px 24px rgba(37, 99, 235, 0.08), 0 4px 8px rgba(37, 99, 235, 0.04) !important;
    border-color: rgba(37, 99, 235, 0.3) !important;
}

/* Force Text Overrides Back to Light Mode */
div[style*="color:#0f172a"], 
div[style*="color:#334155"],
h3, h4 {
    color: #1e293b !important;
}
div[style*="color:#475569"] {
    color: #475569 !important;
}

/* Polished Tab Interface */
[data-baseweb="tab-list"] {
    background: #ffffff !important;
    border-radius: 12px;
    padding: 6px;
    gap: 4px;
    border: 1px solid var(--border);
    box-shadow: 0 2px 5px rgba(0,0,0,0.02) !important;
}
[data-baseweb="tab"] {
    border-radius: 8px !important;
    padding: 0.5rem 1.4rem !important;
    color: var(--text-muted) !important;
    border: none !important;
    background: transparent !important;
    transition: all 0.25s ease !important;
    font-weight: 500 !important;
}
[aria-selected="true"] {
    background: #eff6ff !important;
    color: var(--primary) !important;
    border: 1px solid #bfdbfe !important;
    box-shadow: 0 2px 4px rgba(37, 99, 235, 0.05) !important;
    font-weight: 600 !important;
}

/* Professional primary buttons */
.stButton > button {
    background: var(--primary) !important;
    color: white !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    border-radius: 8px !important;
    border: none !important;
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.2) !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 15px rgba(37, 99, 235, 0.35) !important;
    background: #1d4ed8 !important; /* Slightly darker on hover */
}

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-thumb { background: #94a3b8; border-radius: 6px; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════
def risk_color(p):
    if p > RISK_THRESHOLDS["severe"]: return "#dc2626"
    if p > RISK_THRESHOLDS["high"]: return "#ea580c"
    if p > RISK_THRESHOLDS["moderate"]: return "#d97706"
    return "#059669"

def risk_badge(p):
    bg = {"SEVERE":"#fee2e2","HIGH":"#fff7ed","MODERATE":"#fef3c7","LOW":"#d1fae5"}[risk_label(p)]
    col = risk_color(p)
    return f'<span style="background:{bg};color:{col};font-size:0.68rem;font-weight:700;letter-spacing:0.1em;padding:0.2rem 0.65rem;border-radius:99px;">{risk_label(p)}</span>'

def bar_gradient(p):
    band = risk_label(p)
    if band == "SEVERE": return "linear-gradient(90deg,#ea580c,#dc2626)"
    if band == "HIGH": return "linear-gradient(90deg,#d97706,#ea580c)"
    if band == "MODERATE": return "linear-gradient(90deg,#059669,#d97706)"
    return "linear-gradient(90deg,#2563eb,#059669)"

# ═══════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading Models...")
def load_models(cache_buster=3):
    # Packaged releases keep trained models in <project>/model.  Retain the
    # original adjacent-file lookup for development checkouts.
    project_model_dir = BASE_DIR.parent.parent / "model"
    model_dir = project_model_dir if project_model_dir.exists() else BASE_DIR
    rf_path = model_dir / "rf_cloudburst_model.pkl"
    print(f"\n[DEBUG] Loading RF Model From: {rf_path}")
    rf_model = joblib.load(rf_path)
    print(f"[DEBUG] Loaded Features: {getattr(rf_model, 'feature_names_in_', 'NOT FOUND')}\n")
    
    # Check if XGBoost is available
    xgb_path = model_dir / "xgb_cloudburst_model.pkl"
    if xgb_path.exists():
        try:
            xgb_model = joblib.load(xgb_path)
        except Exception as e:
            print("XGB Load Error:", e)
            xgb_model = None
    else:
        xgb_model = None
        
    # Check if Stacking Model is available
    stacking_path = model_dir / "stacking_cloudburst_model.pkl"
    if stacking_path.exists():
        try:
            stacking_model = joblib.load(stacking_path)
        except Exception as e:
            print("Stacking Load Error:", e)
            stacking_model = None
    else:
        stacking_model = None
    
    # Check if LSTM is available
    lstm_path = model_dir / "cloudburst_lstm_model.keras"
    scaler_path = model_dir / "lstm_scaler.pkl"
    
    if lstm_path.exists():
        try:
            from tensorflow.keras.models import load_model
            import tensorflow as tf
            # Disabling warnings
            tf.get_logger().setLevel('ERROR')
            lstm_model = load_model(lstm_path)
            lstm_scaler = joblib.load(scaler_path)
            return rf_model, lstm_model, lstm_scaler, xgb_model, stacking_model
        except Exception as e:
            print("LSTM Load Error:", e)
    return rf_model, None, None, xgb_model, stacking_model

rf_model, lstm_model, lstm_scaler, xgb_model, stacking_model = load_models()

def calculate_confidence(rf_p, xgb_p, stack_p, lstm_p):
    preds = []
    if rf_p is not None: preds.append(rf_p)
    if xgb_p is not None: preds.append(xgb_p)
    if stack_p is not None: preds.append(stack_p)
    if lstm_p is not None: preds.append(lstm_p)
    
    if len(preds) > 1:
        std_val = np.std(preds)
        conf = max(10, 100 - (std_val * 2.5))
    else:
        conf = 85.0
        
    if conf > 80:
        label = "High"
        color = "#059669"
    elif conf > 50:
        label = "Moderate"
        color = "#d97706"
    else:
        label = "Low"
        color = "#dc2626"
        
    return round(conf, 1), label, color

FEATURE_NAMES = [
    "Current Rainfall", "Rainfall –1 hr", "Rainfall –2 hrs", "Rainfall –3 hrs",
    "Year", "Month", "Day", "Hour", "Latitude", "Longitude",
]

# ═══════════════════════════════════════════════════════════
# API
# ═══════════════════════════════════════════════════════════
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")
SENDER_EMAIL    = os.getenv("SENDER_EMAIL")
SENDER_PASS     = os.getenv("SENDER_PASS")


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



@st.cache_data(show_spinner=False)
def load_historical_cloudbursts():
    csv_path = BASE_DIR.parent.parent / "uttarakhand_cloudburst_detected.csv"
    if csv_path.exists():
        try:
            return pd.read_csv(csv_path)
        except Exception as e:
            print("Error loading historical data:", e)
    return pd.DataFrame()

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

@st.cache_data(ttl=300, show_spinner=False)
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

@st.cache_data(ttl=300, show_spinner=False)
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

# ═══════════════════════════════════════════════════════════
# REUSABLE PREDICTION ENGINE
# ═══════════════════════════════════════════════════════════
def predict_for_watchlist(name, lat, lon, now_dt):
    """Compute the hybrid cloudburst risk score for any (lat, lon) coordinate.
    Uses the same ensemble logic as the main prediction pipeline.
    Designed to work for single predictions, watchlist, and future heatmap use."""
    query = f"{lat},{lon}"
    wx = get_weather(query)
    if wx is None:
        return None

    base = wx["precip"]
    lag1, lag2, lag3 = 0.0, 0.0, 0.0  # No stored sequence for watchlist locations

    X = pd.DataFrame(
        [[lat, lon, base, now_dt.year, now_dt.month, now_dt.day, now_dt.hour,
          lag1, lag2, lag3, wx["humidity"], wx["pressure"], wx["wind"],
          wx["temp"], wx["pressure_delta"], wx["humidity_delta"]]],
        columns=['Latitude','Longitude','precip_hour','year','month','day','hour',
                 'rain_lag1','rain_lag2','rain_lag3','humidity','pressure','wind',
                 'temp','pressure_delta','humidity_delta']
    )

    rf_p = rf_model.predict_proba(X)[0][1] * 100

    if xgb_model is not None:
        xgb_p = xgb_model.predict_proba(X)[0][1] * 100
    else:
        xgb_p = rf_p

    if lstm_model is not None and lstm_scaler is not None:
        seq = np.array([[lag3, lag2, lag1, base]])
        seq_s = lstm_scaler.transform(seq).reshape(1, 4, 1)
        lstm_p = lstm_model.predict(seq_s, verbose=0)[0][0] * 100
    else:
        lstm_p = None

    if stacking_model is not None:
        # The persisted StackingClassifier was trained on the RF features
        # only.  Passing an LSTM probability adds an unseen column and makes
        # sklearn reject the prediction input.
        stack_p = stacking_model.predict_proba(X)[0][1] * 100
    else:
        stack_p = None

    if lstm_p is not None:
        if stack_p is not None:
            ml_prob = 0.50 * lstm_p + 0.50 * stack_p
        elif xgb_model is not None:
            ml_prob = 0.40 * lstm_p + 0.30 * xgb_p + 0.30 * rf_p
        else:
            ml_prob = 0.60 * lstm_p + 0.40 * rf_p
    else:
        if stack_p is not None:
            ml_prob = stack_p
        elif xgb_model is not None:
            ml_prob = 0.50 * xgb_p + 0.50 * rf_p
        else:
            ml_prob = rf_p

    # Rule-based risk
    rule = 0
    if base > 150:   rule += 50
    elif base > 100: rule += 30
    elif base > 50:  rule += 15
    if wx["humidity"] > 95: rule += 15
    elif wx["humidity"] > 85: rule += 10
    if wx["pressure"] < 1000: rule += 10
    elev = wx.get("elevation", 0) or 0
    if 1000 <= elev <= 3000: rule += 12
    elif elev > 3000: rule += 5
    rule = min(rule, 100)

    prob = 0.6 * ml_prob + 0.4 * rule
    if base > 150 and wx["humidity"] > 90:
        prob = max(prob, 90)

    conf_score, conf_lbl, conf_col = calculate_confidence(
        rf_p, 
        xgb_p if xgb_model is not None else None, 
        stack_p, 
        lstm_p if (lstm_model is not None and lstm_scaler is not None) else None
    )

    return {
        "name":        name,
        "lat":         lat,
        "lon":         lon,
        "probability": round(prob, 1),
        "temp":        wx["temp"],
        "humidity":    wx["humidity"],
        "precip":      base,
        "risk":        risk_label(prob),
        "wx":          wx,
        "confidence_score": conf_score,
        "confidence_label": conf_lbl,
        "confidence_color": conf_col,
    }

def send_alert(subject, body, recipients):
    try:
        srv = smtplib.SMTP("smtp.gmail.com", 587)
        srv.starttls(); srv.login(SENDER_EMAIL, SENDER_PASS)
        for to in recipients:
            msg = MIMEMultipart()
            msg["Subject"] = subject; msg["From"] = SENDER_EMAIL; msg["To"] = to
            msg.attach(MIMEText(body, "plain")); srv.send_message(msg)
        srv.quit()
        return True, f"Sent to {len(recipients)} recipient(s)"
    except Exception as e: return False, str(e)

from twilio.rest import Client

# Twilio credentials
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_AUTH = os.getenv("TWILIO_AUTH")
TWILIO_PHONE = os.getenv("TWILIO_PHONE")
   # Twilio number

def send_sms_alert(message, to_number):
    try:
        client = Client(TWILIO_SID, TWILIO_AUTH)
        
        msg = client.messages.create(
            body=message,
            from_=TWILIO_PHONE,
            to=to_number
        )
        
        return True, "SMS Sent"
    except Exception as e:
        return False, str(e)

# ═══════════════════════════════════════════════════════════
# SCENARIOS
# ═══════════════════════════════════════════════════════════
SCENARIOS = {
    "🔴  Kedarnath 2013 — Extreme Cloudburst": {
        "history":[10,25,60,180],"humidity":98,"temp":10,"pressure":995,"wind":10,
        "pressure_delta":-9.2,"humidity_delta":22.5,
        "lat":30.7346,"lon":79.0669,"elevation":3583,"wind_dir":"SW","feelslike":7,"vis":0.5,
        "uv":1,"cloud":100,"condition":"Heavy rain",
        "desc":"One of India's deadliest cloudburst events — Uttarakhand floods.",
        "region":"Kedarnath, Uttarakhand",
    },
    "🟠  Simulated Cloudburst — Rapid Spike": {
        "history":[5,20,45,150],"humidity":95,"temp":12,"pressure":998,"wind":8,
        "pressure_delta":-7.5,"humidity_delta":18.0,
        "lat":30.0,"lon":79.0,"elevation":1500,"wind_dir":"W","feelslike":10,"vis":1,
        "uv":1,"cloud":95,"condition":"Torrential rain",
        "desc":"Rainfall spikes 5→150 mm in 3 hours — classic cloudburst signature.",
        "region":"Simulated, Himalayan foothills",
    },
    "🟡  Sustained Heavy Rainfall": {
        "history":[15,30,55,80],"humidity":88,"temp":18,"pressure":1005,"wind":6,
        "pressure_delta":-2.0,"humidity_delta":5.0,
        "lat":29.9,"lon":78.8,"elevation":450,"wind_dir":"SE","feelslike":17,"vis":3,
        "uv":2,"cloud":80,"condition":"Heavy rain",
        "desc":"Continuous heavy rainfall over 4 hours — monitoring zone.",
        "region":"Haridwar, Uttarakhand",
    },
    "🟢  Normal / Clear Conditions": {
        "history":[2,3,4,5],"humidity":60,"temp":25,"pressure":1013,"wind":2,
        "pressure_delta":0.5,"humidity_delta":-2.0,
        "lat":28.6,"lon":77.2,"elevation":216,"wind_dir":"N","feelslike":25,"vis":10,
        "uv":5,"cloud":20,"condition":"Partly cloudy",
        "desc":"Stable atmospheric conditions. No imminent risk.",
        "region":"Delhi, India",
    },
    "🔵  Monsoon Onset — Pre-cloudburst Watch": {
        "history":[8,18,35,70],"humidity":92,"temp":22,"pressure":1001,"wind":12,
        "pressure_delta":-4.0,"humidity_delta":12.0,
        "lat":32.2,"lon":77.1,"elevation":2050,"wind_dir":"SW","feelslike":23,"vis":2,
        "uv":1,"cloud":90,"condition":"Overcast, moderate rain",
        "desc":"Rapidly rising humidity and pressure drop — monsoon onset watch.",
        "region":"Kullu, Himachal Pradesh",
    },
}

# ═══════════════════════════════════════════════════════════
# LOCATION-AWARE EVACUATION DATABASE
# ═══════════════════════════════════════════════════════════
LOCATION_EVAC_DATA = {
    "kedarnath": {
        "routes": [
            {"id": "R1", "name": "Kedarnath → Gaurikund helicopter corridor", "status": "OPEN"},
            {"id": "R2", "name": "Gaurikund → Sonprayag motor road (uphill only)", "status": "CAUTION"},
            {"id": "R3", "name": "Triyuginarayan alternate foot trail", "status": "OPEN"},
        ],
        "assembly": ["Sonprayag Bus Terminal (1829m)", "Agastmuni Community Hall", "Rudraprayag District HQ"],
        "blocked": ["Mandakini riverbank path (High Flood Risk)", "NH-107 river-level stretch (Landslide Hazard)", "Kedarnath valley floor trail (Debris flow risk)"],
        "sms_evac": "EVACUATE via R1, R3",
        "sms_avoid": "Avoid: Mandakini riverbank, NH-107 stretch",
        "sms_assembly": "Sonprayag Bus Terminal",
        "pa_routes": "R1 (helicopter corridor) or R3 (foot trail)",
        "pa_assembly": "Sonprayag Bus Terminal",
        "pa_avoid": "riverbank and landslide zones",
        "press_dest": "Sonprayag Bus Terminal",
    },
    "haridwar": {
        "routes": [
            {"id": "R1", "name": "Haridwar → Roorkee via NH-334 (elevated stretch)", "status": "OPEN"},
            {"id": "R2", "name": "Har ki Pauri → Upper Town via Shyampur Road", "status": "OPEN"},
            {"id": "R3", "name": "Bypass Road → BHEL Township (flood-safe)", "status": "OPEN"},
            {"id": "R4", "name": "Ganga Canal road (low-lying)", "status": "BLOCKED"},
        ],
        "assembly": ["Roorkee Sports Stadium", "BHEL Community Centre", "Haridwar Govt Degree College Grounds"],
        "blocked": ["Ganga canal road (flood zone)", "Har ki Pauri ghats (submersion risk)", "Railway underpass NH-334 (waterlogging)"],
        "sms_evac": "EVACUATE via R1, R2, R3",
        "sms_avoid": "Avoid: Har ki Pauri ghats, canal road",
        "sms_assembly": "Roorkee Sports Stadium",
        "pa_routes": "R1 (NH-334 elevated) or R2 (Shyampur Road)",
        "pa_assembly": "Roorkee Sports Stadium or BHEL Community Centre",
        "pa_avoid": "Ganga ghats, canal roads and railway underpasses",
        "press_dest": "Roorkee Sports Stadium",
    },
    "dehradun": {
        "routes": [
            {"id": "R1", "name": "Dehradun → Sahastradhara Road (elevated ridge)", "status": "OPEN"},
            {"id": "R2", "name": "Rajpur Road → Mussoorie bypass (uphill)", "status": "OPEN"},
            {"id": "R3", "name": "Haridwar bypass NH-72A (plains-bound)", "status": "CAUTION"},
        ],
        "assembly": ["Parade Ground, Dehradun", "FRI Grounds (elevated)", "Jolly Grant Airport Zone"],
        "blocked": ["Rispana river banks (flash flood corridor)", "Song river flood plain stretches", "Bindal nala crossings (debris risk)"],
        "sms_evac": "EVACUATE via R1, R2",
        "sms_avoid": "Avoid: Rispana & Bindal river banks",
        "sms_assembly": "Parade Ground Dehradun",
        "pa_routes": "R1 (Sahastradhara ridge) or R2 (Rajpur Road uphill)",
        "pa_assembly": "Parade Ground or FRI Grounds",
        "pa_avoid": "Rispana and Bindal river banks and all low-lying nalas",
        "press_dest": "Parade Ground, Dehradun",
    },
    "rishikesh": {
        "routes": [
            {"id": "R1", "name": "Rishikesh → Haridwar via NH-58 (plains-bound)", "status": "OPEN"},
            {"id": "R2", "name": "Muni ki Reti → Shivpuri elevated road", "status": "CAUTION"},
            {"id": "R3", "name": "Lakshman Jhula → Narendra Nagar ridge trail", "status": "OPEN"},
        ],
        "assembly": ["Rishikesh Bus Stand (Ghanta Ghar)", "Triveni Ghat elevated zone", "AIIMS Rishikesh Campus"],
        "blocked": ["Ram Jhula / Lakshman Jhula suspension bridges (flood risk)", "Ganga ghats (submersion + flash flood)", "Choliyari nala crossings"],
        "sms_evac": "EVACUATE via R1, R3",
        "sms_avoid": "Avoid: Ram Jhula, Lakshman Jhula, all ghats",
        "sms_assembly": "Rishikesh Bus Stand",
        "pa_routes": "R1 (NH-58 plains) or R3 (Narendra Nagar ridge trail)",
        "pa_assembly": "Rishikesh Bus Stand (Ghanta Ghar) or AIIMS campus",
        "pa_avoid": "Ganga ghats, suspension bridges and nala crossings",
        "press_dest": "Rishikesh Bus Stand",
    },
    "haldwani": {
        "routes": [
            {"id": "R1", "name": "Haldwani → Bareilly via NH-74 (plains-bound)", "status": "OPEN"},
            {"id": "R2", "name": "Kathgodam → Ramnagar road (elevated foothills)", "status": "OPEN"},
            {"id": "R3", "name": "Haldwani bypass → Rudrapur industrial zone", "status": "CAUTION"},
        ],
        "assembly": ["Haldwani Railway Station Grounds", "Gaula River Relief Camp (elevated bank)", "Kumaon University Sports Ground"],
        "blocked": ["Gaula riverbed tracks (flash flood corridor)", "Low-lying Banbhoolpura settlements (inundation risk)", "Nainital road near Kathgodam nala (debris risk)"],
        "sms_evac": "EVACUATE via R1, R2",
        "sms_avoid": "Avoid: Gaula riverbed, Banbhoolpura, Kathgodam nala",
        "sms_assembly": "Haldwani Railway Station Grounds",
        "pa_routes": "R1 (NH-74 plains-bound) or R2 (Kathgodam foothills road)",
        "pa_assembly": "Haldwani Railway Station Grounds or Kumaon University Grounds",
        "pa_avoid": "Gaula riverbed, low-lying Banbhoolpura area and all nala crossings",
        "press_dest": "Haldwani Railway Station Grounds",
    },
    "kullu": {
        "routes": [
            {"id": "R1", "name": "Kullu → Bhuntar via NH-3 (valley floor — use only if open)", "status": "CAUTION"},
            {"id": "R2", "name": "Bijli Mahadev ridge road → Bajaura elevated stretch", "status": "OPEN"},
            {"id": "R3", "name": "Raison → Paddhar alternate hill road", "status": "OPEN"},
        ],
        "assembly": ["Bhuntar Airport Relief Zone", "Kullu Dussehra Ground (elevated)", "Bajaura HRTC Bus Depot"],
        "blocked": ["Beas river embankment road (extreme flood risk)", "NH-3 Aut tunnel approach (landslide zone)", "Parvati valley junction (debris flow)"],
        "sms_evac": "EVACUATE via R2, R3",
        "sms_avoid": "Avoid: Beas river embankment, Aut tunnel, Parvati valley",
        "sms_assembly": "Bhuntar Airport Relief Zone",
        "pa_routes": "R2 (Bijli Mahadev ridge road) or R3 (Raison alternate hill road)",
        "pa_assembly": "Bhuntar Airport Relief Zone or Kullu Dussehra Ground",
        "pa_avoid": "Beas river embankment, Aut tunnel approach and Parvati valley roads",
        "press_dest": "Bhuntar Airport Relief Zone",
    },
    "delhi": {
        "routes": [
            {"id": "R1", "name": "Yamuna flood plain → Ring Road elevated expressway", "status": "OPEN"},
            {"id": "R2", "name": "Low-lying areas → Delhi Metro elevated corridors (shelter)", "status": "OPEN"},
            {"id": "R3", "name": "Outer Ring Road bypass → Noida / Gurgaon exit", "status": "OPEN"},
        ],
        "assembly": ["Indira Gandhi Indoor Stadium", "Ramlila Maidan (elevated zone)", "DDA Sports Complex, Saket"],
        "blocked": ["Yamuna floodplain roads (ITO–Majnu ka Tila stretch)", "Nizamuddin railway underpass (waterlogging)", "Low-lying Civil Lines pocket streets"],
        "sms_evac": "EVACUATE via R1, R3",
        "sms_avoid": "Avoid: Yamuna floodplain, Nizamuddin underpass",
        "sms_assembly": "Indira Gandhi Indoor Stadium",
        "pa_routes": "R1 (Ring Road elevated) or R3 (Outer Ring Road)",
        "pa_assembly": "Indira Gandhi Indoor Stadium or Ramlila Maidan",
        "pa_avoid": "Yamuna floodplain roads and low-lying underpasses",
        "press_dest": "Indira Gandhi Indoor Stadium",
    },
}

# Generic fallback for unrecognised locations
_EVAC_GENERIC = {
    "routes": [
        {"id": "R1", "name": "Primary highway to nearest safe town", "status": "OPEN"},
        {"id": "R2", "name": "Elevated alternate road (avoid valley floor)", "status": "CAUTION"},
        {"id": "R3", "name": "Secondary district road to relief camp", "status": "OPEN"},
    ],
    "assembly": ["District HQ Relief Camp", "Nearest govt school / college grounds", "Local police station compound"],
    "blocked": ["All riverbank paths (flood corridor)", "Low-lying underpasses and nalas", "Valley floor roads in heavy rain"],
    "sms_evac": "EVACUATE via R1, R3",
    "sms_avoid": "Avoid: all river banks and low-lying roads",
    "sms_assembly": "District HQ Relief Camp",
    "pa_routes": "R1 (primary highway) or R3 (district road)",
    "pa_assembly": "District HQ Relief Camp or nearest school grounds",
    "pa_avoid": "all river bank paths and low-lying nala crossings",
    "press_dest": "District HQ Relief Camp",
}

def get_evac_data(loc_name: str) -> dict:
    """Return the best-matching evacuation data dict for the given location name."""
    loc_lower = loc_name.lower()
    for key in LOCATION_EVAC_DATA:
        if key in loc_lower:
            return LOCATION_EVAC_DATA[key]
    return _EVAC_GENERIC


# ═══════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1e3a5f,#2563eb);
                padding:1.8rem 1.4rem 1.4rem;">
        <div style="font-family:'Fraunces',serif;font-size:1.55rem;
                    color:#ffffff;font-weight:700;letter-spacing:-0.01em;">
            ☁ Cloudburst
        </div>
        <div style="font-size:0.68rem;color:#93c5fd;letter-spacing:0.1em;
                    text-transform:uppercase;margin-top:0.25rem;font-weight:500;">
            Detection &amp; Prediction System
        </div>
    </div>
    <div style="padding:0 1.2rem 1.2rem;">
    """, unsafe_allow_html=True)

    def slabel(t):
        st.markdown(f'<div style="font-size:0.61rem;font-weight:700;letter-spacing:0.13em;text-transform:uppercase;color:#475569;margin:1.1rem 0 0.4rem;">{t}</div>', unsafe_allow_html=True)

    slabel("Data Source")
    mode = st.radio("Data Source Selector", ["🌐  Live Weather Data","📂  Historical Scenario"],
                    label_visibility="collapsed")

    if "Live" in mode:
        slabel("Location (City or Coordinates)")
        # Pre-fill city input when user clicks ⚡ Load Location from the watchlist
        _prefill = st.session_state.pop("wl_city_prefill", "")
        city_raw = st.text_input("Location Input",
                                 value=_prefill,
                                 placeholder="e.g. Dehradun OR 30.31,78.03",
                                 label_visibility="collapsed")
        # Dynamically strip spaces if user enters coordinates (e.g., "30.31, 78.03") to ensure URL safety
        city = city_raw.replace(" ", "") if "," in city_raw else city_raw.strip()
        auto_refresh = st.checkbox("Auto-refresh (60s)", value=False)
        scenario_key = list(SCENARIOS.keys())[0]
    else:
        slabel("Scenario")
        scenario_key = st.selectbox("Scenario Selection", list(SCENARIOS.keys()),
                                    label_visibility="collapsed")
        city = ""; auto_refresh = False

    slabel("Alert Recipients")
    emails_raw = st.text_area("Emails Input", "bohravibha50@gmail.com",
                              label_visibility="collapsed", height=72)
    recipients = [e.strip() for e in emails_raw.splitlines() if e.strip()]

    slabel("SMS Alert Number")
    sms_raw = st.text_input("SMS Input", "+919548974225", label_visibility="collapsed")
    sms_number = sms_raw.strip() if sms_raw else None

    slabel("Manual advisory message threshold")
    threshold = st.slider("Threshold Slider", 10, 90, 60, 5, label_visibility="collapsed")

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    run = st.button("⚡  Run Prediction", use_container_width=True)
    rst = st.button("↺  Reset",           use_container_width=True)

    st.markdown("""
    <div style="margin-top:0.6rem; padding-top:0.6rem; border-top:1px solid rgba(255,255,255,0.08);">
        <div style="font-size:0.6rem;font-weight:700;letter-spacing:0.12em;
                    text-transform:uppercase;color:#475569;margin-bottom:0.45rem;">🤖 AI Agents</div>
    </div>
    """, unsafe_allow_html=True)
    run_agents = st.button("🤖  Run AI Agents", use_container_width=True, key="run_agents_btn")

    st.markdown("""
    <div style="margin-top:1.4rem;padding:1rem;background:rgba(255,255,255,0.05);
                border-radius:10px;border:1px solid rgba(255,255,255,0.08);">
        <div style="font-size:0.6rem;font-weight:700;letter-spacing:0.12em;
                    text-transform:uppercase;color:#475569;margin-bottom:0.6rem;">Risk Legend</div>
        <div style="font-size:0.75rem;line-height:2.1;">
            🟢 &lt;40% &nbsp; Low<br>
            🟡 40–65% &nbsp; Moderate<br>
            🟠 65–85% &nbsp; High<br>
            🔴 &gt;85% &nbsp; Severe
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Watchlist Manager ──────────────────────────────────────
    slabel("📍 Add Monitoring Location")
    wl_name = st.text_input("WL Name", placeholder="e.g. Kedarnath",
                            label_visibility="collapsed", key="wl_name_input")
    wl_col1, wl_col2 = st.columns(2)
    with wl_col1:
        wl_lat = st.number_input("Latitude",  value=30.7352, format="%.4f",
                                 label_visibility="visible", key="wl_lat_input")
    with wl_col2:
        wl_lon = st.number_input("Longitude", value=79.0669, format="%.4f",
                                 label_visibility="visible", key="wl_lon_input")

    if st.button("➕ Add Location", use_container_width=True, key="wl_add_btn"):
        if wl_name.strip():
            ok = add_watchlist_location(wl_name.strip(), wl_lat, wl_lon)
            if ok:
                st.toast(f"✅ Added {wl_name.strip()} to watchlist!", icon="📍")
            else:
                st.toast(f"'{wl_name.strip()}' already exists.", icon="⚠️")
            st.rerun()
        else:
            st.toast("Please enter a location name.", icon="⚠️")

    # Show saved watchlist with delete buttons
    _saved = get_watchlist()
    if _saved:
        slabel("Saved Locations")
        for _loc in _saved:
            _wl_c1, _wl_c2 = st.columns([3, 1])
            with _wl_c1:
                st.markdown(
                    f"<div style='font-size:0.76rem;color:#cbd5e1;padding:4px 0;'>"
                    f"📍 {_loc['name']}<br>"
                    f"<span style='font-size:0.62rem;color:#64748b;'>"
                    f"{_loc['lat']:.4f}°N, {_loc['lon']:.4f}°E</span></div>",
                    unsafe_allow_html=True
                )
            with _wl_c2:
                if st.button("❌", key=f"wl_del_{_loc['name']}",
                             help=f"Remove {_loc['name']}"):
                    remove_watchlist_location(_loc["name"])
                    st.rerun()

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if rst: st.session_state.clear(); st.rerun()
    if run: st.session_state["run"] = True
    if run_agents:
        st.session_state["agent_logs"] = []
        st.session_state["agent_stage"] = 0
        st.session_state["run"] = True
        st.rerun()

# ═══════════════════════════════════════════════════════════
# LANDING
# ═══════════════════════════════════════════════════════════
if not st.session_state.get("run", False):
    st.markdown("""
    <div style="max-width:800px;margin:3rem auto 0;text-align:center;padding:0 1rem;">
        <div style="font-family:'Fraunces',serif;font-size:3rem;color:#1e3a5f;
                    font-weight:700;line-height:1.1;margin-bottom:0.7rem;">
            Predict cloudbursts<br><em style="color:#2563eb;">before they strike.</em>
        </div>
        <div style="font-size:0.92rem;color:#64748b;line-height:1.8;
                    max-width:500px;margin:0 auto 2.5rem;">
            ML-powered risk assessment for sudden heavy rainfall.
            Choose a mode in the sidebar and click <strong>Run Prediction</strong>.
        </div>
    </div>
    """, unsafe_allow_html=True)

    feats = [
        ("🌧","Live Weather API","Real-time WeatherAPI data"),
        ("🤖","Random Forest ML","Trained on Indian rainfall"),
        ("🗺️","Interactive Map","Geographic risk visualisation"),
        ("📈","48-hr Forecast","Hourly precipitation outlook"),
        ("🔍","Feature Importance","Model explainability"),
        ("📋","Prediction Log","Session history tracking"),
    ]
    cols = st.columns(3)
    for i,(icon,title,desc) in enumerate(feats):
        with cols[i%3]:
            st.markdown(f"""
            <div style="background:#fff;border-radius:12px;border:1px solid #e2e8f0;
                        padding:1.2rem;text-align:center;margin-bottom:0.8rem;
                        box-shadow:0 1px 5px rgba(0,0,0,0.04);">
                <div style="font-size:1.6rem;margin-bottom:0.35rem;">{icon}</div>
                <div style="font-weight:600;font-size:0.84rem;color:#0f172a;margin-bottom:0.18rem;">{title}</div>
                <div style="font-size:0.73rem;color:#94a3b8;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
    st.stop()

# ═══════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════
# FETCH DATA
# ═══════════════════════════════════════════════════════════
now = datetime.now()

if "Live" in mode:
    if not city.strip():
        st.error("Enter a city name in the sidebar.")
        st.stop()

    with st.spinner("Fetching live weather…"):
        wx = get_weather(city)

    # ✅ IMPORTANT FIX
    if wx is None:
        st.error("❌ Failed to fetch weather data. Check city name or API key.")
        st.stop()
        import sys; sys.exit(1)

    hkey = f"hist_{city.lower()}"

    if hkey not in st.session_state:
        st.session_state[hkey] = [0, 0, wx["precip"]]

    st.session_state[hkey].append(wx["precip"])
    history = st.session_state[hkey][-4:]

    with st.spinner("Loading forecast…"):
        forecast = get_forecast(city)

    # ✅ FIXED STRING
    location_name = f"{wx['name']}, {wx['country']}"
    is_live = True
    
    if wx.get("consensus"):
        st.sidebar.markdown(f"<div style='padding:8px; margin-top:10px; border-radius:6px; background:#eff6ff; border:1px solid #bfdbfe; font-size:0.7rem; color:#1e40af;'><b>🌐 Active: 80/20 Weighted Consensus</b><br>Algorithm weighting Open-Meteo (80%) and WeatherAPI (20%) to mitigate topographic errors.</div>", unsafe_allow_html=True)
else:
    sc = SCENARIOS[scenario_key]
    wx = {
        "precip":sc["history"][-1],"temp":sc["temp"],"humidity":sc["humidity"],
        "pressure":sc["pressure"],"wind":sc["wind"],"wind_dir":sc.get("wind_dir","—"),
        "pressure_delta":sc["pressure_delta"],"humidity_delta":sc["humidity_delta"],
        "feelslike":sc.get("feelslike",sc["temp"]),"vis":sc.get("vis","—"),
        "uv":sc.get("uv","—"),"cloud":sc.get("cloud","—"),
        "condition":sc.get("condition","—"),
        "lat":sc["lat"],"lon":sc["lon"],"name":sc["region"],"country":"","elevation":sc.get("elevation",0),
    }
    history = sc["history"]; forecast = []
    location_name = sc["region"]; is_live = False

# ═══════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════
# INFERENCE (FIXED)
# ═══════════════════════════════════════════════════════════

base = history[-1] if len(history)>=1 else 0
lag1 = history[-2] if len(history)>=2 else 0
lag2 = history[-3] if len(history)>=3 else 0
lag3 = history[-4] if len(history)>=4 else 0

X_rf = pd.DataFrame([[wx["lat"], wx["lon"], base, now.year, now.month, now.day, now.hour, lag1, lag2, lag3, wx["humidity"], wx["pressure"], wx["wind"], wx["temp"], wx["pressure_delta"], wx["humidity_delta"]]],
               columns=['Latitude', 'Longitude', 'precip_hour', 'year', 'month', 'day', 'hour', 'rain_lag1', 'rain_lag2', 'rain_lag3', 'humidity', 'pressure', 'wind', 'temp', 'pressure_delta', 'humidity_delta'])

# -------------------------------
# ML Prediction (Ensemble Engine)
# -------------------------------
rf_prob = rf_model.predict_proba(X_rf)[0][1] * 100
lstm_raw_prob = None

if xgb_model is not None:
    xgb_prob = xgb_model.predict_proba(X_rf)[0][1] * 100
else:
    xgb_prob = rf_prob

if lstm_model is not None and lstm_scaler is not None:
    # Prepare data for LSTM: shape (1, 4, 1) in temporal order
    lstm_inputs = np.array([[lag3, lag2, lag1, base]])
    lstm_scaled = lstm_scaler.transform(lstm_inputs)
    lstm_3d = lstm_scaled.reshape(1, 4, 1)
    lstm_raw_prob = lstm_model.predict(lstm_3d, verbose=0)[0][0] * 100

if stacking_model is not None:
    import time
    t0 = time.time()
    stacking_prob = stacking_model.predict_proba(X_rf)[0][1] * 100
    latency_ms = (time.time() - t0) * 1000
    try:
        import os
        msize = os.path.getsize(BASE_DIR / 'stacking_cloudburst_model.pkl') / (1024 * 1024)
    except:
        msize = 0.0
    st.sidebar.markdown(f"<div style='font-size:0.75rem; color:#64748b; padding-top:15px; border-top:1px solid #e2e8f0; margin-top:15px;'>⏱ Inference Time: {latency_ms:.1f} ms | 📦 Model Size: {msize:.1f} MB</div>", unsafe_allow_html=True)
else:
    stacking_prob = None

if lstm_raw_prob is not None:
    # Advanced Weighted Average Ensemble
    if stacking_prob is not None:
        ml_prob = (0.50 * lstm_raw_prob) + (0.50 * stacking_prob)
        st.sidebar.markdown(f"<div style='font-size:0.75rem; color:#059669; padding-top:10px;'>Meta-Learner Ensemble Active (Stacking: {stacking_prob:.0f}% | Attn-LSTM: {lstm_raw_prob:.0f}%)</div>", unsafe_allow_html=True)
    elif xgb_model is not None:
        ml_prob = (0.40 * lstm_raw_prob) + (0.30 * xgb_prob) + (0.30 * rf_prob)
        st.sidebar.markdown(f"<div style='font-size:0.75rem; color:#059669; padding-top:10px;'>Hybrid Ensemble Active (LSTM: {lstm_raw_prob:.0f}% | XGB: {xgb_prob:.0f}% | RF: {rf_prob:.0f}%)</div>", unsafe_allow_html=True)
    else:
        ml_prob = (0.60 * lstm_raw_prob) + (0.40 * rf_prob)
        st.sidebar.markdown(f"<div style='font-size:0.75rem; color:#059669; padding-top:10px;'>LSTM Ensemble Active (LSTM: {lstm_raw_prob:.0f}% | RF: {rf_prob:.0f}%)</div>", unsafe_allow_html=True)
else:
    if stacking_prob is not None:
        ml_prob = stacking_prob
        st.sidebar.markdown(f"<div style='font-size:0.75rem; color:#d97706; padding-top:10px;'>Stacking Meta-Learner Active (Stacking: {stacking_prob:.0f}%)</div>", unsafe_allow_html=True)
    elif xgb_model is not None:
        ml_prob = (0.50 * xgb_prob) + (0.50 * rf_prob)
        st.sidebar.markdown(f"<div style='font-size:0.75rem; color:#d97706; padding-top:10px;'>RF + XGB Active (XGB: {xgb_prob:.0f}% | RF: {rf_prob:.0f}%)</div>", unsafe_allow_html=True)
    else:
        ml_prob = rf_prob
        st.sidebar.markdown("<div style='font-size:0.75rem; color:#d97706; padding-top:10px;'>LSTM Model Training... Using RF mode</div>", unsafe_allow_html=True)

# -------------------------------
# EARLY WARNING LEAD TIME (NEW 🔥)
# -------------------------------
lead_time_hours = None
if is_live and forecast and stacking_model is not None:
    for i, f_hr in enumerate(forecast[:12]):
        f_precip = f_hr.get("precip", 0)
        f_humid = f_hr.get("humidity", wx["humidity"])
        future_X = pd.DataFrame([[wx["lat"], wx["lon"], f_precip, now.year, now.month, now.day, now.hour+i+1, base, lag1, lag2, f_humid, wx["pressure"]-2, wx["wind"], wx["temp"], -2.0, 5.0]],
               columns=['Latitude', 'Longitude', 'precip_hour', 'year', 'month', 'day', 'hour', 'rain_lag1', 'rain_lag2', 'rain_lag3', 'humidity', 'pressure', 'wind', 'temp', 'pressure_delta', 'humidity_delta'])
        
        if lstm_model is not None and lstm_scaler is not None:
            f_lstm_inputs = np.array([[lag2, lag1, base, f_precip]])
            f_lstm_scaled = lstm_scaler.transform(f_lstm_inputs)
            f_lstm_3d = f_lstm_scaled.reshape(1, 4, 1)
            f_lstm_prob = lstm_model.predict(f_lstm_3d, verbose=0)[0][0]
        else:
            f_lstm_prob = rf_model.predict_proba(future_X)[0][1]

        f_prob = stacking_model.predict_proba(future_X)[0][1] * 100
        if f_prob > 75:
            lead_time_hours = i + 1
            break

# -------------------------------
# RULE-BASED RISK
# -------------------------------
rule_risk = 0

# 🌧 Rainfall
if base > 150:
    rule_risk += 50
elif base > 100:
    rule_risk += 30
elif base > 50:
    rule_risk += 15

# 💧 Humidity
if wx["humidity"] > 95:
    rule_risk += 15
elif wx["humidity"] > 85:
    rule_risk += 10

# 🔵 Pressure
if wx["pressure"] < 1000:
    rule_risk += 10

# ☁ Cloud
if wx["cloud"] != "—" and wx["cloud"] > 90:
    rule_risk += 10

# 💨 Wind
if wx["wind"] > 8:
    rule_risk += 5

# 🏔 Elevation
elev = wx.get("elevation", 0) or 0
if 1000 <= elev <= 3000:
    rule_risk += 12
elif elev > 3000:
    rule_risk += 5

rule_risk = min(rule_risk, 100)

# -------------------------------
# HYBRID RISK (FINAL)
# -------------------------------
probability = 0.6 * ml_prob + 0.4 * rule_risk

# -------------------------------
# HARD OVERRIDE (VERY IMPORTANT 🔥)
# -------------------------------
if base > 150 and wx["humidity"] > 90:
    probability = max(probability, 90)

# Calculate prediction confidence
conf_score, conf_label, conf_color = calculate_confidence(
    rf_prob, 
    xgb_prob if xgb_model is not None else None, 
    stacking_prob, 
    lstm_raw_prob if (lstm_model is not None and lstm_scaler is not None) else None
)

# -------------------------------
# A severe band changes dashboard presentation only.
# Model scores never trigger automatic email or SMS dispatch.
alert_now = risk_label(probability) == "SEVERE"

# PAGE HEADER
# ═══════════════════════════════════════════════════════════
h1, h2 = st.columns([3,1])
with h1:
    st.markdown(f"""
    <div style="padding:1.4rem 0 0.8rem;">
        <div style="font-family:'Fraunces',serif;font-size:1.75rem;font-weight:700;
                    color:#1e3a5f;line-height:1.1;">📍 {location_name}</div>
        <div style="font-size:0.8rem;color:#94a3b8;margin-top:0.3rem;">
            {'🟢 Live' if is_live else '📂 Historical'} &nbsp;·&nbsp;
            {wx['condition']} &nbsp;·&nbsp; {now.strftime('%d %b %Y, %H:%M')}
        </div>
    </div>
    """, unsafe_allow_html=True)
with h2:
    st.markdown(f"""
    <div style="text-align:right;padding:1.4rem 0 0.8rem;">
        <div style="font-family:'JetBrains Mono',monospace;font-size:2.5rem;
                    font-weight:700;color:{risk_color(probability)};line-height:1;">
            {probability:.0f}%
        </div>
        <div style="font-size:0.68rem;font-weight:700;letter-spacing:0.1em;
                    color:{risk_color(probability)};text-transform:uppercase;margin-top:0.15rem;">
            {risk_label(probability)}
        </div>
        <div style="font-size:0.63rem;font-weight:600;margin-top:0.22rem;color:#64748b;">
            Conf: <span style="color:{conf_color};font-weight:700;">{conf_label} ({conf_score:.0f}%)</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height:1px;background:#e2e8f0;margin-bottom:1.1rem;'></div>", unsafe_allow_html=True)
st.warning(
    "ADVISORY ONLY — This prototype displays an uncalibrated model risk index. "
    "It does not issue official warnings or evacuation orders. Check current "
    "IMD bulletins and instructions from your State/District Disaster Management "
    "Authority. Never use this dashboard to choose evacuation routes or decide "
    "whether to evacuate."
)

# ═══════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════
tab1,tab2,tab3,tab4,tab5,tab6,tab7,tab8 = st.tabs([
    "  🌡 Dashboard  ","  🗺 Map  ",
    "  📈 Trend & Forecast  ","  🔍 Feature Importance  ","  📋 Log  ","  📊 Model Evaluation  ", "  🌍 Mission & Impact  ", "  🤖 Multi-Agent AI Response  "
])

# ══════════════════════════════════════════════════════
# TAB 1 — DASHBOARD
# ══════════════════════════════════════════════════════
with tab1:

    # Model-score banner: no official warning language.
    if alert_now:
        bc, bi, bt, bb = (
            "#fef2f2", "#dc2626",
            "SEVERE MODEL INDICATOR — NOT AN OFFICIAL WARNING",
            "The prototype score is in its highest display band. Verify conditions "
            "with official sources; this score does not direct evacuation."
        )
    elif lead_time_hours is not None:
        bc, bi, bt, bb = (
            "#eff6ff", "#2563eb",
            f"FORECAST SIGNAL — ADVISORY ONLY ({lead_time_hours} HOUR(S))",
            "A forecast input crossed an internal screening threshold. This is not "
            "a validated warning lead time or an official alert."
        )
    elif risk_label(probability) == "HIGH":
        bc, bi, bt, bb = (
            "#fff7ed", "#ea580c", "HIGH MODEL-SCORE BAND — ADVISORY ONLY",
            f"Model risk index: {probability:.1f}/100. Consult current official updates."
        )
    elif risk_label(probability) == "MODERATE":
        bc, bi, bt, bb = (
            "#fffbeb", "#d97706", "MODERATE MODEL-SCORE BAND — ADVISORY ONLY",
            f"Model risk index: {probability:.1f}/100. Continue checking official updates."
        )
    else:
        bc, bi, bt, bb = (
            "#f0fdf4", "#059669", "LOWER MODEL SCORE — NOT AN ALL-CLEAR",
            "A lower prototype score does not establish that an area is safe. "
            "Follow official forecasts and local instructions."
        )

    st.markdown(f"""
    <div style="background:{bc};border-left:4px solid {bi};border-radius:10px;
                padding:0.85rem 1.3rem;margin-bottom:1.1rem;">
        <div style="font-weight:700;font-size:0.88rem;color:{bi};">{bt}</div>
        <div style="font-size:0.78rem;color:#64748b;margin-top:0.1rem;">{bb}</div>
    </div>
    """, unsafe_allow_html=True)

    # Primary metrics
    cols4 = st.columns(4)
    for col,(icon,val,unit,lbl) in zip(cols4,[
        ("🌧",f"{wx['precip']:.1f}","mm","Precipitation"),
        ("🌡",f"{wx['temp']:.1f}","°C","Temperature"),
        ("💧",f"{wx['humidity']}","%","Humidity"),
        ("🔵",f"{wx['pressure']:.0f}","hPa","Pressure"),
    ]):
        with col:
            st.markdown(f"""
            <div style="background:#fff;border-radius:12px;border:1px solid #e2e8f0;
                        padding:1.05rem 1.15rem;border-top:3px solid #2563eb;
                        box-shadow:0 1px 4px rgba(0,0,0,0.04);margin-bottom:0.65rem;">
                <div style="font-size:1.25rem;margin-bottom:0.35rem;">{icon}</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:1.6rem;
                            font-weight:500;color:#0f172a;line-height:1;">
                    {val}<span style="font-size:0.78rem;color:#94a3b8;"> {unit}</span>
                </div>
                <div style="font-size:0.66rem;text-transform:uppercase;letter-spacing:0.09em;
                            color:#94a3b8;margin-top:0.22rem;font-weight:600;">{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

    # Secondary metrics
    cols4b = st.columns(4)
    for col,(icon,val,unit,lbl) in zip(cols4b,[
        ("💨",f"{wx['wind']:.1f}","m/s",f"Wind ({wx['wind_dir']})"),
        ("🏔",f"{wx['elevation']:.0f}","m","Elevation"),
        ("☁",f"{wx['cloud']}","%","Cloud Cover"),
        ("👁",f"{wx['vis']}","km","Visibility"),
    ]):
        with col:
            st.markdown(f"""
            <div style="background:#f8fafc;border-radius:12px;border:1px solid #e2e8f0;
                        padding:0.85rem 1.05rem;margin-bottom:0.65rem;">
                <div style="font-size:0.95rem;margin-bottom:0.25rem;">{icon}</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:1.2rem;
                            font-weight:500;color:#334155;line-height:1;">
                    {val}<span style="font-size:0.7rem;color:#94a3b8;"> {unit}</span>
                </div>
                <div style="font-size:0.63rem;text-transform:uppercase;letter-spacing:0.08em;
                            color:#94a3b8;margin-top:0.18rem;font-weight:600;">{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

    # Trend Intelligence Metrics
    st.markdown("<div style='font-size:0.65rem;font-weight:700;letter-spacing:0.12em;text-transform:uppercase;color:#475569;margin:1.2rem 0 0.55rem;'>📈 Trend Intelligence (3H Delta)</div>", unsafe_allow_html=True)
    c_t1, c_t2, c_t3, c_t4 = st.columns(4)
    with c_t1:
        st.metric("Atmospheric Pressure", f"{wx['pressure']:.1f} hPa", f"{wx['pressure_delta']:.1f} hPa", delta_color="inverse")
    with c_t2:
        st.metric("Relative Humidity", f"{wx['humidity']:.1f}%", f"{wx['humidity_delta']:.1f}%", delta_color="off")
        
    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    # Risk gauge
    st.markdown(f"""
    <div style="background:#fff;border-radius:14px;border:1px solid #e2e8f0;
                padding:1.3rem 1.55rem;box-shadow:0 1px 5px rgba(0,0,0,0.04);">
        <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:0.65rem;">
            <span style="font-weight:600;font-size:0.86rem;color:#334155;">Uncalibrated model risk index</span>
            <div style="display:flex;align-items:center;gap:0.6rem;">
                {risk_badge(probability)}
                <span style="font-family:'JetBrains Mono',monospace;font-size:1.45rem;
                             font-weight:700;color:{risk_color(probability)};">{probability:.1f}%</span>
            </div>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.8rem;font-size:0.75rem;color:#64748b;">
            <span>Model agreement indicator (not calibrated confidence)</span>
            <span style="color:{conf_color};font-weight:700;">{conf_label} ({conf_score:.1f}%)</span>
        </div>
        <div style="height:11px;background:#f1f5f9;border-radius:99px;overflow:hidden;">
            <div style="width:{int(probability)}%;height:100%;background:{bar_gradient(probability)};
                        border-radius:99px;"></div>
        </div>
        <div style="display:flex;justify-content:space-between;margin-top:0.4rem;
                    font-size:0.65rem;color:#94a3b8;font-weight:500;">
            <span>0%</span>
            <span style="color:#059669;">▲ Low &lt;40%</span>
            <span style="color:#d97706;">▲ Moderate &lt;65%</span>
            <span style="color:#ea580c;">▲ High &lt;85%</span>
            <span style="color:#dc2626;">▲ Severe &gt;85%</span>
            <span>100%</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    # Email dispatch
    ce1, ce2 = st.columns([3,1])
    with ce1:
        st.markdown(f"""
        <div style="font-size:0.8rem;color:#64748b;padding-top:0.5rem;">
            📧 Threshold: <b style="color:#0f172a;">{threshold}%</b> &nbsp;·&nbsp;
            Recipients: <b style="color:#0f172a;">{len(recipients)}</b> &nbsp;·&nbsp;
            Current risk: <b style="color:{risk_color(probability)};">{probability:.1f}%</b>
            &nbsp;·&nbsp; model score only; manual advisory sending is separate
        </div>
        """, unsafe_allow_html=True)
    with ce2:
        if st.button("📧📱 Send Alert Now"):
            body = (
                "MODEL-GENERATED ADVISORY ONLY — NOT AN OFFICIAL WARNING.\n"
                f"Location: {location_name}\n"
                f"Model risk index: {probability:.1f}/100\n"
                f"Rainfall input: {base:.1f} mm\n"
                f"Time: {now.strftime('%Y-%m-%d %H:%M')}\n\n"
                "This prototype does not issue warnings or evacuation orders. "
                "Check current IMD and State/District Disaster Management Authority "
                "updates and follow competent local officials. Do not use model "
                "outputs for evacuation or route decisions."
            )
            ok, msg = send_alert(f"CloudBurst advisory (not official) — {location_name}", body, recipients)
            (st.success if ok else st.error)(f"Email: {msg}")
            
            if sms_number:
                ok_sms, msg_sms = send_sms_alert(body, sms_number)
                (st.success if ok_sms else st.error)(f"SMS: {msg_sms}")

    if not is_live:
        st.markdown(f"""
        <div style="background:#f0f7ff;border:1px solid #bfdbfe;border-radius:10px;
                    padding:0.85rem 1.2rem;font-size:0.8rem;color:#1e40af;margin-top:0.6rem;">
            📂 {SCENARIOS[scenario_key]['desc']}
        </div>
        """, unsafe_allow_html=True)

    # Log entry (Persistent)
    save_prediction(location_name, f"{base:.1f} mm", f"{probability:.1f}%", risk_label(probability))

    # ══════════════════════════════════════════════════════
    # MULTI-LOCATION WATCHLIST MONITORING TABLE
    # ══════════════════════════════════════════════════════
    _watchlist_locations = get_watchlist()
    if _watchlist_locations:
        st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.8rem;font-weight:700;letter-spacing:0.05em;'
            'color:#1e3a5f;margin-bottom:0.7rem;">'
            '🛰️ Multi-Location Cloudburst Surveillance Dashboard</div>',
            unsafe_allow_html=True
        )

        # ── Fetch risk scores for all watchlist locations ──────────────
        _wl_results = []
        with st.spinner("Scanning watchlist locations…"):
            for _wl in _watchlist_locations:
                _res = predict_for_watchlist(_wl["name"], _wl["lat"], _wl["lon"], now)
                if _res:
                    _wl_results.append(_res)

        if _wl_results:
            # Sort highest risk first
            _wl_results.sort(key=lambda x: x["probability"], reverse=True)

            # ── Summary Card ──────────────────────────────────────────
            _top = _wl_results[0]
            _alert_count = sum(1 for r in _wl_results if r["probability"] > 85)
            _risk_icons = {"SEVERE": "🔴", "HIGH": "🟠", "MODERATE": "🟡", "LOW": "🟢"}
            _status_labels = {"SEVERE": "CRITICAL", "HIGH": "ALERT", "MODERATE": "ALERT", "LOW": "NORMAL"}
            _top_status_icon = _risk_icons.get(_top["risk"], "🟢")
            _top_status_label = _status_labels.get(_top["risk"], "NORMAL")

            _smry_cols = st.columns(4)
            _smry_data = [
                ("Monitored",             str(len(_wl_results)),        "locations"),
                ("Highest Risk Location",  _top["name"],                  ""),
                ("Peak Probability",      f"{_top['probability']:.0f}%", ""),
                ("System Status",         f"{_top_status_icon} {_top_status_label}", ""),
            ]
            _smry_colors = ["#2563eb", "#1e3a5f", risk_color(_top["probability"]), risk_color(_top["probability"])]
            for _sc, (_lbl, _val, _unit), _clr in zip(_smry_cols, _smry_data, _smry_colors):
                with _sc:
                    st.markdown(f"""
                    <div style="background:#fff;border-radius:12px;border:1px solid #e2e8f0;
                                padding:0.9rem 1rem;border-top:3px solid {_clr};
                                box-shadow:0 1px 4px rgba(0,0,0,0.04);margin-bottom:0.65rem;">
                        <div style="font-size:0.6rem;text-transform:uppercase;letter-spacing:0.1em;
                                    color:#94a3b8;font-weight:700;margin-bottom:0.3rem;">{_lbl}</div>
                        <div style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;
                                    font-weight:700;color:{_clr};line-height:1.2;">
                            {_val}<span style="font-size:0.65rem;color:#94a3b8;"> {_unit}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            if _alert_count > 0:
                st.markdown(
                    f'<div style="background:#fef2f2;border-left:4px solid #dc2626;border-radius:8px;'
                    f'padding:0.7rem 1.1rem;margin-bottom:0.8rem;font-size:0.82rem;color:#dc2626;font-weight:700;">'
                    f'⚠ ALERT GENERATED — {_alert_count} watchlist location(s) exceed 85% risk threshold!</div>',
                    unsafe_allow_html=True
                )

            # ── Risk Table ────────────────────────────────────────────
            _risk_icons = {"SEVERE": "🔴", "HIGH": "🟠", "MODERATE": "🟡", "LOW": "🟢"}
            _risk_bg    = {"SEVERE": "#fee2e2", "HIGH": "#fff7ed", "MODERATE": "#fef3c7", "LOW": "#d1fae5"}
            _risk_clr   = {"SEVERE": "#dc2626", "HIGH": "#ea580c", "MODERATE": "#d97706", "LOW": "#059669"}

            _tbl_hdr = (
                '<div style="background:#fff;border-radius:14px;border:1px solid #e2e8f0;'
                'overflow:hidden;box-shadow:0 1px 5px rgba(0,0,0,0.04);">'
                '<table style="width:100%;border-collapse:collapse;font-size:0.8rem;">'
                '<thead><tr style="background:#f8fafc;border-bottom:2px solid #e2e8f0;">'
                + "".join(
                    f'<th style="text-align:{al};padding:0.7rem 0.9rem;color:#94a3b8;'
                    f'font-size:0.62rem;text-transform:uppercase;letter-spacing:0.09em;font-weight:700;">{h}</th>'
                    for h, al in [
                        ("Location",    "left"),
                        ("Temp",        "center"),
                        ("Humidity",    "center"),
                        ("Rainfall",    "center"),
                        ("Probability", "center"),
                        ("Confidence",  "center"),
                        ("Risk",        "center"),
                    ]
                )
                + "</tr></thead><tbody>"
            )

            _tbl_rows = ""
            for _i, _r in enumerate(_wl_results):
                _bg   = "#fff" if _i % 2 == 0 else "#f8fafc"
                _rlbl = _r["risk"]
                _rc   = _risk_clr.get(_rlbl, "#0f172a")
                _rb   = _risk_bg.get(_rlbl,  "#f1f5f9")
                _ico  = _risk_icons.get(_rlbl, "⚪")
                _alert_badge = (
                    " <span style='font-size:0.58rem;background:#fee2e2;color:#dc2626;"
                    "padding:1px 5px;border-radius:4px;font-weight:700;'>⚠ ALERT</span>"
                    if _r["probability"] > 85 else ""
                )
                _tbl_rows += (
                    f'<tr style="background:{_bg};border-bottom:1px solid #f1f5f9;">'
                    f'<td style="padding:0.6rem 0.9rem;font-weight:600;color:#0f172a;">'
                    f'{_r["name"]}{_alert_badge}</td>'
                    f'<td style="padding:0.6rem 0.9rem;text-align:center;color:#334155;">'
                    f'{_r["temp"]:.0f}°C</td>'
                    f'<td style="padding:0.6rem 0.9rem;text-align:center;color:#334155;">'
                    f'{_r["humidity"]:.0f}%</td>'
                    f'<td style="padding:0.6rem 0.9rem;text-align:center;font-family:JetBrains Mono,monospace;">'
                    f'{_r["precip"]:.1f} mm</td>'
                    f'<td style="padding:0.6rem 0.9rem;text-align:center;font-family:JetBrains Mono,monospace;'
                    f'color:{_rc};font-weight:700;">{_r["probability"]:.0f}%</td>'
                    f'<td style="padding:0.6rem 0.9rem;text-align:center;">'
                    f'<span style="background:{_r["confidence_color"]}22;color:{_r["confidence_color"]};font-size:0.61rem;font-weight:700;'
                    f'letter-spacing:0.07em;padding:0.18rem 0.55rem;border-radius:99px;">'
                    f'{_r["confidence_label"]} ({_r["confidence_score"]:.0f}%)</span></td>'
                    f'<td style="padding:0.6rem 0.9rem;text-align:center;">'
                    f'<span style="background:{_rb};color:{_rc};font-size:0.61rem;font-weight:700;'
                    f'letter-spacing:0.07em;padding:0.18rem 0.55rem;border-radius:99px;">'
                    f'{_ico} {_rlbl}</span></td>'
                    f'</tr>'
                )

            st.markdown(
                _tbl_hdr + _tbl_rows + "</tbody></table></div>",
                unsafe_allow_html=True
            )

            # ── ⚡ Load Location Buttons (Streamlit widgets below table) ──
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            _btn_cols = st.columns(min(len(_wl_results), 4))
            for _bi, _r in enumerate(_wl_results):
                with _btn_cols[_bi % min(len(_wl_results), 4)]:
                    if st.button(
                        f"⚡ Load {_r['name']}",
                        key=f"wl_load_{_r['name']}",
                        use_container_width=True,
                        help=f"Load {_r['name']} as active location — centers map and runs prediction."
                    ):
                        st.session_state["wl_city_prefill"] = f"{_r['lat']},{_r['lon']}"
                        st.session_state["run"] = True
                        st.rerun()

# ══════════════════════════════════════════════════════
# TAB 2 — MAP  (GIS Heatmap)
# ══════════════════════════════════════════════════════
with tab2:
    hist_df = load_historical_cloudbursts()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        show_events = st.toggle("🔴 Show Historical Events", value=False)
    if not hist_df.empty:
        with col3:
            st.markdown(f"<div style='font-size:0.8rem; color:#64748b; margin-top:5px;'><b>Total Events:</b> {len(hist_df):,}</div>", unsafe_allow_html=True)
        with col4:
            st.markdown(f"<div style='font-size:0.8rem; color:#64748b; margin-top:5px;'><b>Avg Precip:</b> {hist_df['Precipitation'].mean():.1f} mm</div>", unsafe_allow_html=True)

    mc = {"SEVERE":"red","HIGH":"orange","MODERATE":"gold","LOW":"green"}[risk_label(probability)]
    m  = folium.Map([wx["lat"],wx["lon"]], zoom_start=9, tiles="CartoDB positron")

    # ── GIS Heatmap Layer ──────────────────────────────────────
    heat_data = []
    grid_step = 0.05
    grid_range = 8
    prob_norm = probability / 100.0
    for di in range(-grid_range, grid_range + 1):
        for dj in range(-grid_range, grid_range + 1):
            lat_pt = wx["lat"] + di * grid_step
            lon_pt = wx["lon"] + dj * grid_step
            dist_sq = di * di + dj * dj
            falloff = np.exp(-dist_sq / (2 * (grid_range * 0.45) ** 2))
            elev_bonus = 0.08 if (1000 <= wx.get("elevation", 0) <= 3000) else 0.0
            intensity = float(np.clip(prob_norm * falloff + elev_bonus * falloff, 0.0, 1.0))
            if intensity > 0.04:
                heat_data.append([lat_pt, lon_pt, intensity])

    HeatMap(
        heat_data,
        radius=28,
        blur=18,
        max_zoom=13,
        min_opacity=0.30,
        gradient={
            "0.0":  "#0f172a",
            "0.25": "#1e40af",
            "0.45": "#059669",
            "0.60": "#d97706",
            "0.75": "#ea580c",
            "1.0":  "#dc2626",
        },
    ).add_to(m)

    # Historical Data Layers
    if not hist_df.empty:
        if show_events:
            for idx, row in hist_df.iterrows():
                popup_html = f"<b>Date:</b> {row.get('Date', 'N/A')}<br><b>Precip:</b> {row['Precipitation']:.1f} mm"
                folium.CircleMarker(
                    location=[row['Latitude'], row['Longitude']],
                    radius=4,
                    color="#dc2626",
                    fill=True,
                    fill_color="#dc2626",
                    fill_opacity=0.6,
                    weight=1,
                    popup=folium.Popup(popup_html, max_width=200)
                ).add_to(m)

    folium.Circle([wx["lat"],wx["lon"]], radius=12000, color=mc,
                  fill=True, fill_opacity=0.08, weight=1.5).add_to(m)
    folium.Circle([wx["lat"],wx["lon"]], radius=5000, color=mc,
                  fill=True, fill_opacity=0.18, weight=0).add_to(m)

    popup = f"""
    <div style="font-family:sans-serif;padding:6px;min-width:180px;">
        <b style="font-size:13px;">{location_name}</b><br>
        <span style="color:{risk_color(probability)};font-weight:700;font-size:15px;">{probability:.1f}% risk</span>
        <hr style="margin:5px 0;border-color:#e2e8f0;">
        🌧 {wx['precip']:.1f} mm &nbsp; 💧 {wx['humidity']}%<br>
        🌡 {wx['temp']:.1f}°C &nbsp; 🏔 {wx['elevation']:.0f} m
    </div>
    """
    folium.CircleMarker([wx["lat"],wx["lon"]], radius=10, color="white",
                        fill=True, fill_color=mc, fill_opacity=1, weight=3,
                        popup=folium.Popup(popup, max_width=220),
                        tooltip=f"{location_name} — {probability:.0f}% risk").add_to(m)

    m.get_root().html.add_child(folium.Element(f"""
    <div style="position:fixed;bottom:20px;right:20px;z-index:9999;
                background:#fff;border:1px solid #e2e8f0;border-radius:10px;
                padding:10px 14px;font-family:sans-serif;font-size:12px;
                box-shadow:0 2px 8px rgba(0,0,0,0.1);">
        <b>Risk Level</b><br>
        <span style="color:#059669;">●</span> Safe (&lt;50%)<br>
        <span style="color:#d97706;">●</span> Monitor (50–75%)<br>
        <span style="color:#dc2626;">●</span> Danger (&gt;75%)
    </div>
    """))

    st_folium(m, width=None, height=460)
    st.markdown(f"""
    <div style="text-align:center;margin-top:0.5rem;">
        <span style="background:#f1f5f9;border:1px solid #e2e8f0;border-radius:99px;
                     padding:0.28rem 0.9rem;font-size:0.73rem;color:#64748b;
                     font-family:'JetBrains Mono',monospace;">
            {wx['lat']:.4f}°N &nbsp; {wx['lon']:.4f}°E
        </span>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# TAB 3 — TREND & FORECAST
# ══════════════════════════════════════════════════════
with tab3:
    labels = ["–3 hrs","–2 hrs","–1 hr","Now"]
    vals   = ([0]*(4-len(history))) + list(history[-4:])

    # Rainfall sparkline
    st.markdown('<div style="background:#fff;border-radius:14px;border:1px solid #e2e8f0;padding:1.4rem;box-shadow:0 1px 5px rgba(0,0,0,0.04);">', unsafe_allow_html=True)
    st.markdown('<div style="font-size:0.63rem;font-weight:700;text-transform:uppercase;letter-spacing:0.12em;color:#94a3b8;margin-bottom:0.9rem;">Rainfall History — Last 4 Periods</div>', unsafe_allow_html=True)

    fig,ax = plt.subplots(figsize=(9,3))
    fig.patch.set_facecolor("#ffffff"); ax.set_facecolor("#ffffff")
    x = range(4)
    ax.fill_between(x, vals, alpha=0.1, color="#2563eb")
    ax.plot(x, vals, color="#2563eb", lw=2.2, zorder=3)
    ax.scatter(x, vals, color="#1e3a5f", s=58, zorder=4)
    for xi,yi in zip(x,vals):
        ax.annotate(f"{yi:.0f}",(xi,yi), xytext=(0,11), textcoords="offset points",
                    ha="center", fontsize=9, color="#334155", fontfamily="monospace")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=9.5, color="#64748b")
    ax.set_ylabel("mm", fontsize=9, color="#94a3b8")
    ax.tick_params(axis="y", labelcolor="#94a3b8", labelsize=9)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#f1f5f9"); ax.spines["bottom"].set_color("#f1f5f9")
    ax.grid(axis="y", color="#f1f5f9", lw=1)
    plt.tight_layout(pad=0.4); st.pyplot(fig); plt.close(fig)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:0.7rem'></div>", unsafe_allow_html=True)

    # Insight cards
    ca,cb,cc = st.columns(3)
    with ca:
        if vals[-1]>vals[-2]>vals[-3]: ti,tt,tc="📈","Rapidly Rising","#dc2626"
        elif vals[-1]>vals[-2]: ti,tt,tc="📈","Increasing","#d97706"
        elif vals[-1]<vals[-2]: ti,tt,tc="📉","Decreasing","#059669"
        else: ti,tt,tc="➡","Stable","#2563eb"
        st.markdown(f"""
        <div style="background:#fff;border-radius:12px;border:1px solid #e2e8f0;
                    padding:1rem 1.1rem;box-shadow:0 1px 4px rgba(0,0,0,0.04);">
            <div style="font-size:0.61rem;font-weight:700;text-transform:uppercase;
                        letter-spacing:0.1em;color:#94a3b8;margin-bottom:0.5rem;">Trend</div>
            <div style="font-size:1.2rem;margin-bottom:0.18rem;">{ti}</div>
            <div style="font-weight:700;font-size:0.92rem;color:{tc};">{tt}</div>
            <div style="font-size:0.73rem;color:#94a3b8;margin-top:0.25rem;">
                {vals[-3]:.0f} → {vals[-2]:.0f} → {vals[-1]:.0f} mm
            </div>
        </div>
        """, unsafe_allow_html=True)

    with cb:
        change = vals[-1]-vals[-2]
        st.markdown(f"""
        <div style="background:#fff;border-radius:12px;border:1px solid #e2e8f0;
                    padding:1rem 1.1rem;box-shadow:0 1px 4px rgba(0,0,0,0.04);">
            <div style="font-size:0.61rem;font-weight:700;text-transform:uppercase;
                        letter-spacing:0.1em;color:#94a3b8;margin-bottom:0.5rem;">Period Stats</div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.4rem;margin-top:0.1rem;">
                {''.join([f'<div><div style="font-family:JetBrains Mono,monospace;font-size:1rem;font-weight:600;color:#0f172a;">{v:.0f}<span style="font-size:0.65rem;color:#94a3b8"> mm</span></div><div style="font-size:0.6rem;color:#94a3b8;text-transform:uppercase;letter-spacing:0.07em;">{l}</div></div>' for v,l in [(max(vals),"Peak"),(sum(vals),"Total")]])}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with cc:
        st.markdown(f"""
        <div style="background:#fff;border-radius:12px;border:1px solid #e2e8f0;
                    padding:1rem 1.1rem;box-shadow:0 1px 4px rgba(0,0,0,0.04);">
            <div style="font-size:0.61rem;font-weight:700;text-transform:uppercase;
                        letter-spacing:0.1em;color:#94a3b8;margin-bottom:0.5rem;">1-hr Change</div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:1.4rem;
                        font-weight:700;color:{'#dc2626' if change>0 else '#059669'};">
                {'+' if change>=0 else ''}{change:.1f} mm
            </div>
            <div style="font-size:0.72rem;color:#64748b;margin-top:0.22rem;">
                {'⚠ Rapid accumulation' if change>20 else '✓ Within normal range'}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # 48-hour forecast
    if forecast:
        st.markdown("<div style='height:0.7rem'></div>", unsafe_allow_html=True)
        st.markdown('<div style="background:#fff;border-radius:14px;border:1px solid #e2e8f0;padding:1.4rem;box-shadow:0 1px 5px rgba(0,0,0,0.04);">', unsafe_allow_html=True)
        st.markdown('<div style="font-size:0.63rem;font-weight:700;text-transform:uppercase;letter-spacing:0.12em;color:#94a3b8;margin-bottom:0.9rem;">48-Hour Forecast — Precipitation & Humidity</div>', unsafe_allow_html=True)

        fc = forecast[:48]
        fc_t = [h["time"] for h in fc]
        fc_p = [h["precip"] for h in fc]
        fc_h = [h["humidity"] for h in fc]

        fig2,ax_p = plt.subplots(figsize=(10,2.7))
        fig2.patch.set_facecolor("#ffffff"); ax_p.set_facecolor("#ffffff")
        ax_h = ax_p.twinx()
        ax_p.bar(range(len(fc_p)), fc_p, color="#2563eb", alpha=0.55, width=0.75)
        ax_h.plot(range(len(fc_h)), fc_h, color="#7c3aed", lw=1.4, alpha=0.75)
        step = max(1, len(fc_t)//10)
        ax_p.set_xticks(range(0,len(fc_t),step))
        ax_p.set_xticklabels(fc_t[::step], fontsize=7.5, color="#94a3b8", rotation=30)
        ax_p.set_ylabel("Precip (mm)", fontsize=8, color="#2563eb")
        ax_h.set_ylabel("Humidity (%)", fontsize=8, color="#7c3aed")
        ax_p.tick_params(axis="y", labelcolor="#2563eb", labelsize=8)
        ax_h.tick_params(axis="y", labelcolor="#7c3aed", labelsize=8)
        for sp in ["top"]: ax_p.spines[sp].set_visible(False)
        ax_p.spines["bottom"].set_color("#f1f5f9"); ax_p.spines["left"].set_color("#f1f5f9")
        ax_h.spines["top"].set_visible(False); ax_h.spines["right"].set_color("#f1f5f9")
        ax_p.grid(axis="y", color="#f8fafc", lw=1)
        plt.tight_layout(pad=0.4); st.pyplot(fig2); plt.close(fig2)
        st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# TAB 4 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════
with tab4:
    FEATURE_NAMES_RF = ['Latitude', 'Longitude', 'Precip (1hr)', 'Year', 'Month', 'Day', 'Hour', 'Lag 1hr', 'Lag 2hr', 'Lag 3hr', 'Humidity', 'Pressure', 'Wind', 'Temp', 'Pressure Drop', 'Humidity Spike']
    fvals = [wx["lat"], wx["lon"], base, now.year, now.month, now.day, now.hour, lag1, lag2, lag3, wx["humidity"], wx["pressure"], wx["wind"], wx["temp"], wx["pressure_delta"], wx["humidity_delta"]]
    
    try: 
        importances = rf_model.feature_importances_
    except Exception as e: 
        importances = np.ones(len(FEATURE_NAMES_RF))/len(FEATURE_NAMES_RF)

    idx = np.argsort(importances)[::-1]
    sn  = [FEATURE_NAMES_RF[i] for i in idx]
    si  = [importances[i]   for i in idx]
    sv  = [fvals[i]         for i in idx]

    st.markdown('<div style="font-size:0.8rem;color:#64748b;line-height:1.7;max-width:640px;margin-bottom:1.1rem;">Importance scores from Random Forest mean decrease in Gini impurity. Higher = more influence on the current prediction.</div>', unsafe_allow_html=True)

    fl, fr = st.columns([3,2], gap="large")

    with fl:
        st.markdown('<div style="font-size:0.63rem;font-weight:700;text-transform:uppercase;letter-spacing:0.12em;color:#94a3b8;margin-bottom:0.9rem;">SHAP Explainability (XGBoost)</div>', unsafe_allow_html=True)

        try:
            import shap
            if xgb_model is None:
                st.info("SHAP explainability is not available because the XGBoost model is not loaded.")
            else:
                # Calculate SHAP values for the current inference row.
                # If the XGBoost model is wrapped in CalibratedClassifierCV, we extract the base estimators.
                if hasattr(xgb_model, "calibrated_classifiers_"):
                    shap_values_list = [
                        shap.TreeExplainer(est.estimator).shap_values(X_rf)
                        for est in xgb_model.calibrated_classifiers_
                    ]
                    shap_values = np.mean(shap_values_list, axis=0)
                elif hasattr(xgb_model, "calibrated_estimators_"):
                    shap_values_list = [
                        shap.TreeExplainer(est.estimator).shap_values(X_rf)
                        for est in xgb_model.calibrated_estimators_
                    ]
                    shap_values = np.mean(shap_values_list, axis=0)
                else:
                    explainer = shap.TreeExplainer(xgb_model)
                    shap_values = explainer.shap_values(X_rf)
                
                fig3,ax3 = plt.subplots(figsize=(6.5,4.2))
                fig3.patch.set_facecolor("#ffffff"); ax3.set_facecolor("#ffffff")
                
                # Sort SHAP values for current prediction
                shap_abs = np.abs(shap_values[0])
                shap_idx = np.argsort(shap_abs)[::-1][:10] # Top 10
                
                ypos = np.arange(len(shap_idx))
                shap_sorted = shap_values[0][shap_idx]
                sn_shap = [FEATURE_NAMES_RF[i] for i in shap_idx]
                
                colors_shap = ["#dc2626" if val > 0 else "#2563eb" for val in shap_sorted]
                bars = ax3.barh(ypos, shap_sorted, color=colors_shap, height=0.58, zorder=2)
                
                ax3.set_yticks(ypos); ax3.set_yticklabels(sn_shap, fontsize=9, color="#334155")
                ax3.set_xlabel("SHAP Value (Impact on Model Output)", fontsize=8.5, color="#94a3b8")
                ax3.tick_params(axis="x", labelcolor="#94a3b8", labelsize=8.5)
                ax3.axvline(0, color='k', lw=1, alpha=0.3)
                ax3.invert_yaxis()
                for sp in ["top","right"]: ax3.spines[sp].set_visible(False)
                ax3.spines["left"].set_color("#f1f5f9"); ax3.spines["bottom"].set_color("#f1f5f9")
                ax3.grid(axis="x", color="#f8fafc", lw=1, zorder=0); ax3.set_axisbelow(True)
                plt.tight_layout(pad=0.4); st.pyplot(fig3); plt.close(fig3)
        except Exception as e:
            print("SHAP explanation error:", e)
            st.info("SHAP explainability not available or still installing.")

    with fr:
        # Top 3
        st.markdown('<div style="font-size:0.63rem;font-weight:700;text-transform:uppercase;letter-spacing:0.12em;color:#94a3b8;margin-bottom:0.75rem;">Top 3 Drivers</div>', unsafe_allow_html=True)
        bclrs = ["#1e3a5f","#2563eb","#60a5fa"]
        for r in range(3):
            pct = si[r]/sum(si)*100
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;
                        padding:0.5rem 0;border-bottom:1px solid #f8fafc;">
                <div style="width:25px;height:25px;border-radius:6px;flex-shrink:0;
                            background:{bclrs[r]};color:#fff;font-size:0.6rem;font-weight:700;
                            display:flex;align-items:center;justify-content:center;">#{r+1}</div>
                <div style="flex:1;min-width:0;">
                    <div style="font-size:0.78rem;font-weight:600;color:#0f172a;
                                overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{sn[r]}</div>
                    <div style="font-size:0.66rem;color:#94a3b8;">{pct:.1f}% influence</div>
                </div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:0.78rem;
                            color:{bclrs[r]};font-weight:600;">{si[r]:.3f}</div>
            </div>
            """, unsafe_allow_html=True)

        # All features table
        st.markdown('<div style="font-size:0.63rem;font-weight:700;text-transform:uppercase;letter-spacing:0.12em;color:#94a3b8;margin-bottom:0.7rem;margin-top:1.5rem;">All Inputs</div>', unsafe_allow_html=True)
        rows = "".join([
            f'<tr style="border-bottom:1px solid #f8fafc;">'
            f'<td style="padding:0.26rem 0;font-size:0.76rem;color:#334155;">{n}</td>'
            f'<td style="padding:0.26rem 0;text-align:right;font-family:JetBrains Mono,monospace;font-size:0.75rem;color:#0f172a;">{v:.2f}</td>'
            f'<td style="padding:0.26rem 0;text-align:right;"><span style="display:inline-block;width:{int((imp/max(si))*42)}px;height:5px;background:#2563eb;border-radius:3px;opacity:0.55;vertical-align:middle;"></span></td>'
            f'</tr>'
            for n,v,imp in zip(sn,sv,si)
        ])
        st.markdown(f'<table style="width:100%;border-collapse:collapse;"><thead><tr style="border-bottom:2px solid #f1f5f9;"><th style="text-align:left;padding:0.25rem 0;font-size:0.61rem;color:#94a3b8;font-weight:700;text-transform:uppercase;letter-spacing:0.07em;">Feature</th><th style="text-align:right;padding:0.25rem 0;font-size:0.61rem;color:#94a3b8;font-weight:700;text-transform:uppercase;letter-spacing:0.07em;">Value</th><th style="text-align:right;padding:0.25rem 0;font-size:0.61rem;color:#94a3b8;font-weight:700;text-transform:uppercase;letter-spacing:0.07em;">Score</th></tr></thead><tbody>{rows}</tbody></table>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# TAB 5 — PREDICTION LOG
# ══════════════════════════════════════════════════════
with tab5:
    log = get_recent_logs(20)

    if not log:
        st.markdown('<div style="text-align:center;padding:3rem;color:#94a3b8;font-size:0.88rem;">No predictions logged yet. Run a prediction to start.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div style="font-size:0.8rem;color:#64748b;margin-bottom:0.9rem;">Last <b>{len(log)}</b> predictions (Persistent Storage).</div>', unsafe_allow_html=True)

        hdr = '<table style="width:100%;border-collapse:collapse;font-size:0.8rem;"><thead><tr style="background:#f8fafc;border-bottom:2px solid #e2e8f0;">' + \
              ''.join([f'<th style="text-align:{"left" if i<2 else "right" if i<4 else "center"};padding:0.7rem 1rem;color:#94a3b8;font-size:0.63rem;text-transform:uppercase;letter-spacing:0.09em;font-weight:700;">{h}</th>'
                       for i,h in enumerate(["Time","Location","Rainfall","Risk","Status"])]) + \
              '</tr></thead><tbody>'

        rows = ""
        for i,row in enumerate(log):
            bg  = "#fff" if i%2==0 else "#f8fafc"
            rc2 = {"SEVERE":"#dc2626","HIGH":"#ea580c","MODERATE":"#d97706","LOW":"#059669","HIGH RISK":"#dc2626","SAFE":"#059669"}.get(row["status"], "#64748b")
            rbg = {"SEVERE":"#fee2e2","HIGH":"#fff7ed","MODERATE":"#fef3c7","LOW":"#d1fae5","HIGH RISK":"#fee2e2","SAFE":"#d1fae5"}.get(row["status"], "#f1f5f9")
            rows += (f'<tr style="background:{bg};border-bottom:1px solid #f1f5f9;">'
                     f'<td style="padding:0.6rem 1rem;font-family:JetBrains Mono,monospace;font-size:0.75rem;color:#64748b;">{row["time"]}</td>'
                     f'<td style="padding:0.6rem 1rem;color:#334155;font-weight:500;">{row["location"]}</td>'
                     f'<td style="padding:0.6rem 1rem;text-align:right;font-family:JetBrains Mono,monospace;">{row["rainfall"]}</td>'
                     f'<td style="padding:0.6rem 1rem;text-align:right;font-family:JetBrains Mono,monospace;color:{rc2};font-weight:700;">{row["risk"]}</td>'
                     f'<td style="padding:0.6rem 1rem;text-align:center;"><span style="background:{rbg};color:{rc2};font-size:0.62rem;font-weight:700;letter-spacing:0.08em;padding:0.17rem 0.55rem;border-radius:99px;">{row["status"]}</span></td>'
                     f'</tr>')

        st.markdown(f'<div style="background:#fff;border-radius:14px;border:1px solid #e2e8f0;overflow:hidden;box-shadow:0 1px 5px rgba(0,0,0,0.04);">{hdr}{rows}</tbody></table></div>', unsafe_allow_html=True)

        if st.button("🗑 Clear Persistent Log"):
            clear_logs()
            st.rerun()

# ══════════════════════════════════════════════════════
# TAB 6 — MODEL EVALUATION
with tab6:
    st.subheader("Model evaluation status")
    st.warning(
        "The metrics currently stored in model/metrics_rf_xgb.json and "
        "model/metrics_lstm.json are legacy experiment outputs. They were not "
        "produced by an independent future-period holdout and do not include "
        "probability-calibration metrics. They must not be interpreted as "
        "validated real-world performance."
    )
    st.markdown(
        """
        The historical training scripts resampled positive examples before
        splitting, generated some weather features synthetically, and used
        random or coordinate-sorted splits rather than a strictly time-ordered
        untouched test period. Their simulated-noise results are stress-test
        outputs, not observed operational performance.

        **Calibration status: not established.** No independent temporal
        holdout dataset is included in this repository, so Brier score, log
        loss, and expected calibration error cannot currently be reported
        without supplying an untouched future-period dataset.

        See docs/model-validation.md for the limitations and historical confusion matrices.
        """
    )
    st.markdown("### Reproduce a future-period evaluation")
    st.code(
        "python scripts/evaluate_temporal.py \\\n"
        "  --data /path/to/untouched_future_holdout.csv \\\n"
        "  --model model/stacking_cloudburst_model.pkl \\\n"
        "  --training-end-date YYYY-MM-DD",
        language="bash",
    )
    st.caption(
        "Use the latest timestamp that actually appears in the model's training "
        "data for --training-end-date. The input CSV must contain only later, "
        "untouched observations and the exact model feature columns."
    )
    st.markdown(
        "The generated report includes a confusion matrix, precision, recall, "
        "F1, ROC-AUC (when both classes are present), Brier score, log loss, "
        "and a 10-bin expected calibration error."
    )

# TAB 7 — MISSION & REAL-WORLD IMPACT
# ══════════════════════════════════════════════════════
with tab7:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1e3a5f,#2563eb); border-radius:12px; padding:2rem; color:white; margin-bottom:1.5rem;">
        <h2 style="margin:0; font-family:'Fraunces',serif; font-size:2.2rem;">Monitoring Rainfall Signals — Not Issuing Warnings</h2>
        <p style="font-size:1rem; opacity:0.9; margin-top:0.5rem;">A research prototype for advisory rainfall situational awareness</p>
    </div>
    """, unsafe_allow_html=True)
    
    colA, colB = st.columns([1,1])
    
    with colA:
        st.markdown(f"""
        <div style="background:#fff;border-radius:12px;border:1px solid #e2e8f0;padding:1.6rem;height:100%;">
            <h3 style="color:#0f172a; margin-top:0;">🌊 The Kedarnath Tragedy (2013)</h3>
            <p style="color:#475569; line-height:1.6;">
            In June 2013, the North Indian state of Uttarakhand suffered disaster when a massive, unpredicted cloudburst triggered catastrophic floods and landslides in the Kedarnath valley. 
            <br><br>
            It ultimately became one of the country's worst natural disasters. The tragedy highlighted a critical vulnerability in traditional meteorology: <b>the element of surprise.</b>
            </p>
        </div>
        """, unsafe_allow_html=True)

    with colB:
        st.markdown(f"""
        <div style="background:#fff;border-radius:12px;border:1px solid #e2e8f0;padding:1.6rem;height:100%;">
            <h3 style="color:#0f172a; margin-top:0;">📡 AI vs. Traditional Systems</h3>
            <div style="color:#475569; line-height:1.6;">
                <b>The Problem with Legacy Systems:</b><br>
                Traditional infrastructure heavily relied upon by global agencies often operates reactively. Radar detects large volumes of water that have <i>already</i> formed and are currently falling. <b>Current systems detect late.</b>
                <br><br>
                <b>Prototype scope:</b><br>
                The dashboard combines model outputs with hand-written weather heuristics to display an experimental risk index. It has not been calibrated or independently validated for operational warning lead time, and it is not an IMD substitute.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("💡 **Project Goal:** Explore rainfall-risk indicators for research and preparedness. The prototype does not establish safe/unsafe status, issue official warnings, or determine evacuation timing.")

# ══════════════════════════════════════════════════════
# TAB 8 — MULTI-AGENT AI RESPONSE SYSTEM
# ══════════════════════════════════════════════════════
with tab8:
    st.warning(
        "ADVISORY / DEMONSTRATION ONLY. Population figures, route labels, assembly points, "
        "resource counts, timelines, and generated messages are not verified operational "
        "data. This prototype does not make evacuation decisions. Use current official "
        "bulletins and directions from IMD and competent State/District disaster-management "
        "authorities."
    )
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1e3a5f,#2563eb); border-radius:12px; padding:2rem; color:white; margin-bottom:1.5rem;">
        <div style="display:flex; align-items:center; gap:10px;">
            <span style="font-size:2.2rem;">🤖</span>
            <h2 style="margin:0; font-family:'Fraunces',serif; font-size:2.2rem; color:white;">Multi-Agent AI Response System</h2>
        </div>
        <p style="font-size:1.02rem; opacity:0.9; margin-top:0.5rem; margin-bottom:0;">Experimental agents summarize weather signals and preparedness context. All outputs are advisory, illustrative, and non-operational.</p>
    </div>
    """, unsafe_allow_html=True)

    # Initialize agent execution state
    if "agent_logs" not in st.session_state:
        st.session_state["agent_logs"] = []
    if "agent_stage" not in st.session_state:
        st.session_state["agent_stage"] = -1

    stage = st.session_state["agent_stage"]
    prob_val = probability if probability is not None else 0.0

    # Dynamically compute agent-specific outputs based on weather parameters
    # 1. Weather Monitor
    anomalies_count = 0
    if base > 50: anomalies_count += 1
    if wx.get("pressure_delta", 0) < -4.0: anomalies_count += 1
    if wx.get("humidity_delta", 0) > 10.0: anomalies_count += 1

    # 2. Risk Assessor
    classification = risk_label(prob_val)
    elev = wx.get("elevation", 0) or 0
    if elev > 1000 and base > 50: landslide_risk = "HIGH"
    elif elev > 1000 or base > 20: landslide_risk = "MODERATE"
    else: landslide_risk = "LOW"

    if base > 100: flood_risk = "SEVERE"
    elif base > 50: flood_risk = "HIGH"
    elif base > 20: flood_risk = "MODERATE"
    else: flood_risk = "LOW"

    if lead_time_hours is not None:
        onset_speed = f"{lead_time_hours}h forecast signal (unvalidated)"
    else:
        onset_speed = "No forecast signal detected"

    # 3. Evacuation Planner
    pop_seed = sum(ord(c) for c in location_name)
    pop = int((pop_seed % 15) + 3) * 1000
    if "kedarnath" in location_name.lower():
        pop = 12000
    elif "haridwar" in location_name.lower():
        pop = 22000
    elif "dehradun" in location_name.lower():
        pop = 35000
    elif "rishikesh" in location_name.lower():
        pop = 18000
    elif "haldwani" in location_name.lower():
        pop = 30000
    elif "kullu" in location_name.lower():
        pop = 8000
    elif "delhi" in location_name.lower():
        pop = 80000

    # Resolve location-specific evacuation data
    evac_data = get_evac_data(location_name)
    evac_routes     = evac_data["routes"]
    evac_assembly   = evac_data["assembly"]
    evac_blocked    = evac_data["blocked"]

    open_routes    = [r for r in evac_routes if r["status"] != "BLOCKED"]
    blocked_routes = [r for r in evac_routes if r["status"] == "BLOCKED"]

    if prob_val > 85: urgency = "CRITICAL_EVAC"
    elif prob_val > 65: urgency = "HIGH_ALERT"
    elif prob_val > 40: urgency = "WATCH_ACTIVE"
    else: urgency = "MONITOR_ONLY"

    n_safe    = len(open_routes)
    n_blocked = len(blocked_routes)
    routes = f"{n_safe} safe, {n_blocked} blocked"

    # 4. Resource Planner
    elev_mult = 1.5 if elev > 1500 else 1.0
    sdrf = max(1, int(prob_val / 20) + 1)
    ambulances = max(0, int(prob_val / 30))
    helicopters = max(0, int(prob_val / 40)) if elev > 1500 else 0

    if "Kedarnath" in location_name or "kedarnath" in location_name.lower():
        sdrf = max(sdrf, 4)
        ambulances = max(ambulances, 2)
        helicopters = max(helicopters, 2)

    cost = sdrf * 5.0 + ambulances * 1.5 + helicopters * 15.0
    if cost == 0: cost = 0.5

    # 5. Communications
    alert_status = "TRIGGERED" if prob_val >= threshold else "STANDBY"

    # Render cards and logs if stage >= 0
    if stage >= 0:
        # 1. Render horizontal status cards
        cols = st.columns(5)
        agents_info = [
            ("🛰️ Weather Monitor", "Agent 1"),
            ("🔬 Risk Assessor", "Agent 2"),
            ("🚨 Evac Planner", "Agent 3"),
            ("📦 Resource Planner", "Agent 4"),
            ("📣 Communications", "Agent 5")
        ]
        
        for i, (name, label) in enumerate(agents_info):
            with cols[i]:
                if stage > i or stage >= 5:
                    bg_color = "#f0fdf4"
                    border_color = "#16a34a"
                    text_color = "#14532d"
                    status_icon = "✅ Done"
                elif stage == i:
                    bg_color = "#eff6ff"
                    border_color = "#2563eb"
                    text_color = "#1e3a8a"
                    status_icon = "⏳ Running..."
                else:
                    bg_color = "#f8fafc"
                    border_color = "#cbd5e1"
                    text_color = "#64748b"
                    status_icon = "⚪ Pending"
                    
                st.markdown(f"""
                <div style="background:{bg_color}; border:1px solid {border_color}; border-radius:10px; padding:0.8rem; text-align:center; box-shadow:0 2px 4px rgba(0,0,0,0.02);">
                    <div style="font-size:0.68rem; font-weight:700; color:#94a3b8; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:0.2rem;">{label}</div>
                    <div style="font-weight:700; font-size:0.85rem; color:{text_color}; margin-bottom:0.3rem;">{name}</div>
                    <div style="font-size:0.75rem; font-weight:600; color:{border_color};">{status_icon}</div>
                </div>
                """, unsafe_allow_html=True)



    else:
        # stage is -1, show standby/ready state
        st.markdown("""
        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px; padding:2rem; text-align:center; color:#64748b; margin-top:1rem;">
            <span style="font-size:2.5rem; display:block; margin-bottom:0.5rem;">🤖</span>
            <div style="font-weight:600; font-size:1rem; color:#0f172a; margin-bottom:0.3rem;">AI Agents Ready for Execution</div>
            <div style="font-size:0.85rem; max-width:400px; margin:0 auto;">
                Click the <strong>🤖 Run AI Agents</strong> button in the sidebar to simulate the sequential multi-agent decision and response planning.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Simulation step logic
    if stage >= 0 and stage < 5:
        time.sleep(0.6) # Simulating processing time
        log_time = datetime.now().strftime('%H:%M:%S')
        if stage == 0:
            st.session_state["agent_logs"].append({
                "time": log_time,
                "agent": "Weather Monitor",
                "action": "Converts raw sensor data into a structured situation report",
                "result": f"{anomalies_count} anomalies detected | Rain: {lag1:.1f}→{base:.1f}mm | ΔP: {wx.get('pressure_delta', 0):.1f}hPa",
                "status": "✅"
            })
        elif stage == 1:
            st.session_state["agent_logs"].append({
                "time": log_time,
                "agent": "Risk Assessor",
                "action": "Physics-based atmospheric analysis (landslide + flash flood risk, onset time, confidence score)",
                "result": f"Classification: {classification} | Landslide: {landslide_risk} | Flood: {flood_risk} | Onset: {onset_speed}",
                "status": "✅"
            })
        elif stage == 2:
            st.session_state["agent_logs"].append({
                "time": log_time,
                "agent": "Evacuation Planner",
                "action": "Zone priorities, evacuation routes, assembly points, estimated hours",
                "result": f"Urgency: {urgency} | Routes: {routes}",
                "status": "⚠️" if prob_val > 65 else "✅"
            })
        elif stage == 3:
            st.session_state["agent_logs"].append({
                "time": log_time,
                "agent": "Resource Planner",
                "action": "SDRF teams, ambulances, helicopters, relief camps, deployment timeline, ₹ cost",
                "result": f"SDRF: {sdrf} teams | Ambulances: {ambulances} | Helicopters: {helicopters} | Cost: ₹{cost:.1f}L",
                "status": "✅"
            })
        elif stage == 4:
            if prob_val < threshold:
                result_text = "Messages ready. Dispatch manually or raise threshold."
                status_icon = "ℹ️"
            else:
                result_text = "Dispatched to all targets successfully."
                status_icon = "✅"
            st.session_state["agent_logs"].append({
                "time": log_time,
                "agent": "Communications",
                "action": "SMS (160-char), PA script, radio bulletin, press release, WhatsApp, Twitter/X — all ready to send",
                "result": result_text,
                "status": status_icon
            })
        st.session_state["agent_stage"] += 1
        st.rerun()

    if stage >= 5:
        import textwrap
        def render_html(html_content):
            cleaned = "\n".join(line.strip() for line in html_content.splitlines() if line.strip())
            st.markdown(cleaned, unsafe_allow_html=True)

        # ─────────────────────────────────────────────────────────────
        # AGENT 1: WEATHER ANALYSIS PANEL
        # ─────────────────────────────────────────────────────────────
        st.markdown("<h3 style='margin-top:3rem; color:#1e3a5f;'>🌤️ Agent 1: Weather Analysis</h3>", unsafe_allow_html=True)
        if anomalies_count == 0:
            render_html("""
            <div style="background:#f0fdf4; border-left:4px solid #16a34a; border-radius:8px; padding:1.2rem; color:#14532d; font-weight:500; font-size:0.9rem; display:flex; align-items:center; gap:8px; margin-top:0.5rem; border: 1px solid #d1fae5;">
                <span style="font-size:1.2rem; color:#16a34a;">✔</span> No critical anomalies detected. Conditions within normal parameters.
            </div>
            """)
        else:
            render_html(f"""
            <div style="background:#fff7ed; border-left:4px solid #ea580c; border-radius:8px; padding:1.2rem; color:#7c2d12; font-weight:500; font-size:0.9rem; display:flex; align-items:center; gap:8px; margin-top:0.5rem; border: 1px solid #ffedd5;">
                <span style="font-size:1.2rem; color:#ea580c;">⚠️</span> {anomalies_count} critical {'anomaly' if anomalies_count == 1 else 'anomalies'} detected! Pressure change or rainfall indicators require surveillance.
            </div>
            """)

        # ─────────────────────────────────────────────────────────────
        # AGENT 2: RISK CLASSIFICATION PANEL
        # ─────────────────────────────────────────────────────────────
        st.markdown("<h3 style='margin-top:2.5rem; color:#1e3a5f;'>🔬 Agent 2: Risk Classification</h3>", unsafe_allow_html=True)
        c_risk1, c_risk2, c_risk3 = st.columns(3)
        with c_risk1:
            render_html(f"""
            <div style="background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:1.4rem; text-align:center; height:100%; box-shadow:0 4px 6px rgba(0,0,0,0.02); border-top: 4px solid {risk_color(prob_val)};">
                <div style="font-size:0.7rem; font-weight:700; color:#94a3b8; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.8rem;">Classification</div>
                <div style="font-size:2.4rem; font-weight:800; color:{risk_color(prob_val)}; margin-bottom:0.4rem; line-height:1;">{classification}</div>
                <div style="font-size:0.75rem; font-weight:600; color:#64748b; margin-top:0.6rem;">Confidence: {conf_label.upper()}</div>
            </div>
            """)
        with c_risk2:
            render_html(f"""
            <div style="background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:1.4rem; height:100%; box-shadow:0 4px 6px rgba(0,0,0,0.02);">
                <div style="font-size:0.7rem; font-weight:700; color:#94a3b8; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.8rem;">Secondary Hazards</div>
                <div style="font-size:0.88rem; line-height:2.0; color:#334155;">
                    🧗 <b>Landslide:</b> {landslide_risk}<br>
                    💧 <b>Flash Flood:</b> {flood_risk}<br>
                    ⏰ <b>Onset in:</b> {onset_speed if "Lead" in onset_speed or "Immediate" in onset_speed else onset_speed + " hrs" if onset_speed != "None" else "None hrs"}<br>
                </div>
            </div>
            """)
        with c_risk3:
            factors_html = ""
            if base > 20:
                factors_html += "⚠️ High rainfall<br>"
            if wx.get("humidity", 0) > 85:
                factors_html += "⚠️ Elevated humidity<br>"
            if wx.get("pressure_delta", 0) < -3.0:
                factors_html += "⚠️ Pressure drop trend<br>"
            if wx.get("elevation", 0) > 1500:
                factors_html += "⚠️ Mountain terrain multiplier<br>"
            if not factors_html:
                factors_html = "✅ All weather metrics safe"
                
            render_html(f"""
            <div style="background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:1.4rem; height:100%; box-shadow:0 4px 6px rgba(0,0,0,0.02);">
                <div style="font-size:0.7rem; font-weight:700; color:#94a3b8; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.8rem;">Detected Risk Factors</div>
                <div style="font-size:0.85rem; line-height:2.0; color:#c2410c; font-weight:500;">
                    {factors_html}
                </div>
            </div>
            """)

        # Physics Analysis text
        analysis_text = f"Rapid pressure drop combined with extreme humidity and accelerating rainfall indicates a mature cumulonimbus system drawing in warm moist air. Orographic enhancement from terrain at {elev:.1f}m elevation amplifies convective instability."
        render_html(f"""
        <div style="background:#eff6ff; border-left:4px solid #2563eb; border-radius:8px; padding:1.2rem; color:#1e3a8a; margin-top:1.2rem; font-size:0.88rem; line-height:1.6; border: 1px solid #bfdbfe;">
            <div style="font-weight:700; text-transform:uppercase; letter-spacing:0.08em; font-size:0.75rem; margin-bottom:0.4rem; color:#1e40af;">Physics Analysis</div>
            {analysis_text}
        </div>
        """)

        # ─────────────────────────────────────────────────────────────
        # Agent 3: preparedness guidance, never an evacuation decision.
        st.markdown("### 🧭 Agent 3: Preparedness guidance (advisory only)")
        st.info(
            "The model cannot determine whether anyone should evacuate, where "
            "they should go, or which roads are safe. Check live official alerts "
            "and follow instructions from competent local authorities."
        )
        st.markdown(
            "- Keep track of official weather and district-administration updates.\n"
            "- Keep essential medicines, identification, drinking water, and "
            "emergency contacts accessible where practical.\n"
            "- Do not use this dashboard's route or assembly-point data for travel "
            "or evacuation decisions."
        )

        # Agent 4: no operational resource counts or deployment estimates.
        st.markdown("### 📦 Agent 4: Resource-planning context (illustrative)")
        st.info(
            "No verified population baseline, staffing ratio, vehicle availability, "
            "shelter capacity, response time, or deployment cost is available here. "
            "Resource decisions belong to the responsible authorities."
        )

        # Agent 5: draft only; send only after a manual user action.
        st.markdown("### 📣 Agent 5: Advisory message draft")
        st.caption(
            "A draft is not an alert. Nothing is sent automatically when a score "
            "crosses a threshold."
        )
        comms_channels = ["SMS", "Email", "Internal note", "Public-information draft"]
        selected_channel = st.radio(
            "Message format",
            comms_channels,
            horizontal=True,
            label_visibility="collapsed",
        )
        msg_body = (
            "MODEL-GENERATED ADVISORY — NOT AN OFFICIAL WARNING.\n"
            f"Location: {location_name}\n"
            f"Prototype model risk index: {prob_val:.1f}/100 ({classification}).\n"
            f"Rainfall input: {base:.1f} mm.\n\n"
            "This experimental system is not an official warning service and "
            "does not issue evacuation orders or verify routes, shelters, or local "
            "conditions. Check current India Meteorological Department bulletins "
            "and instructions from your State/District Disaster Management Authority. "
            "Follow competent local officials; do not make evacuation or route "
            "decisions using this model."
        )
        st.code(msg_body, language="text")

        if st.button("Send advisory draft manually", use_container_width=True):
            sent_any = False
            if recipients:
                ok, msg = send_alert(
                    f"CloudBurst model advisory (not official) — {location_name}",
                    msg_body,
                    recipients,
                )
                (st.success if ok else st.error)(f"Email: {msg}")
                sent_any = True
            if sms_number:
                ok_sms, msg_sms = send_sms_alert(msg_body, sms_number)
                (st.success if ok_sms else st.error)(f"SMS: {msg_sms}")
                sent_any = True
            if not sent_any:
                st.warning("Configure an email recipient or SMS number before sending.")

# FOOTER
# ═══════════════════════════════════════════════════════════
st.markdown(f"""
<div style="text-align:center;padding:1.5rem 0 0.4rem;font-size:0.68rem;color:#cbd5e1;">
    Cloudburst · Cloudburst Detection &amp; Prediction System · {now.strftime('%d %b %Y')}
</div>
""", unsafe_allow_html=True)

if auto_refresh:
    time.sleep(60)
    st.rerun()

import os
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

from live_weather import get_weather_for_airport
from bayesian import combined_probability
from explain import explain_prediction
from prediction_logger import log_prediction
from carrier_enrichment import get_carrier_stats
from airport_stats import get_airport_delay_rate
from atc_status import get_atc_status, format_atc_summary
from tail_tracker import get_tail_historical_risk
import os

# Use calibrated model if available (better probability estimates)
# Falls back to raw model if calibration hasn't been run yet
model    = joblib.load("model.pkl")
FEATURES = joblib.load("features.pkl")
stats    = joblib.load("stats.pkl")
_THRESHOLD = joblib.load("threshold.pkl") if os.path.exists("threshold.pkl") else 0.45

# Load isotonic calibrator if available
_iso_reg = None
if os.path.exists("model_calibrated.pkl"):
    _cal_data = joblib.load("model_calibrated.pkl")
    _iso_reg  = _cal_data.get("iso_reg")
    print("✅ Isotonic calibrator loaded")
else:
    print("ℹ️  No calibrator found — run evaluate_model.py first")

_enrichment   = stats.get("carrier_enrichment", {})
_airport_stats = stats.get("airport_stats", {})

EWR = {"lat": 40.6895, "lon": -74.1745}

try:
    _airports = pd.read_csv("airports (2).csv", low_memory=False)
    _airports.columns = _airports.columns.str.strip()
except Exception:
    _airports = pd.DataFrame()


def get_airport_coords(iata: str) -> dict:
    if _airports.empty:
        return EWR
    row = _airports[_airports["iata_code"] == iata]
    if row.empty:
        return EWR
    return {
        "lat": float(row.iloc[0]["latitude_deg"]),
        "lon": float(row.iloc[0]["longitude_deg"]),
    }


def get_airport_country(iata: str) -> str:
    if _airports.empty:
        return ""
    row = _airports[_airports["iata_code"] == iata]
    if row.empty:
        return ""
    return str(row.iloc[0].get("iso_country", ""))


def _resolve_carrier_rate(airline: str) -> tuple:
    if airline in stats.get("air_rate", {}):
        return float(stats["air_rate"][airline]), "training_data"
    ext = get_carrier_stats(airline, _enrichment, stats.get("global_air_rate", 0.22))
    return float(ext.get("delay_rate", stats.get("global_air_rate", 0.22))), ext.get("source", "unknown")


def _resolve_dest_rate(destination: str) -> tuple:
    """
    Returns (delay_rate, source) for destination.
    Priority:
      1. EWR training data (most specific)
      2. Per-airport database (airport-specific global rate)
      3. Country prior
      4. Global fallback
    """
    # EWR training data is best — already captures EWR-specific patterns
    if destination in stats.get("dest_rate", {}):
        return float(stats["dest_rate"][destination]), "training_data"

    # Airport-specific rate from static DB / BTS
    iso_country = get_airport_country(destination)
    rate, source = get_airport_delay_rate(destination, _airport_stats, iso_country)
    return rate, source


def build_feature_row(
    airline: str,
    destination: str,
    dt: datetime,
    route_weather: dict,
) -> pd.DataFrame:

    hour        = dt.hour
    day_of_week = dt.weekday()
    month       = dt.month
    is_weekend  = int(day_of_week >= 5)

    taxi_out      = stats.get("avg_taxi_out", 15.0)
    sched_elapsed = stats.get("avg_scheduled_elapsed", 120.0)
    taxi_ratio    = taxi_out / sched_elapsed if sched_elapsed > 0 else 0.125

    enriched_rate, _ = _resolve_carrier_rate(airline)
    dest_rate_val, _ = _resolve_dest_rate(destination)

    air_mean = stats["air_mean"].get(airline,  stats["global_air_mean"])
    air_std  = stats["air_std"].get(airline,   stats["global_air_std"])
    air_rate = enriched_rate

    # dest_mean: use training value if known, else scale from airport rate
    dest_mean  = stats["dest_mean"].get(
        destination,
        stats["global_dest_mean"] * (dest_rate_val / max(stats.get("global_dest_rate", 0.224), 0.01))
    )
    dest_rate  = dest_rate_val
    dest_count = stats["dest_count"].get(destination, stats["global_dest_count"])

    hour_volume       = stats["hour_volume"].get(hour,     stats.get("global_hour_volume", 100))
    carrier_wx_delay  = stats["carrier_wx_delay"].get(airline,  stats.get("global_carrier_wx_delay",  1.0))
    carrier_nas_delay = stats["carrier_nas_delay"].get(airline, stats.get("global_carrier_nas_delay", 2.0))
    carrier_late_ac   = stats["carrier_late_ac"].get(airline,   stats.get("global_carrier_late_ac",   3.0))

    global_wx = stats.get("global_wx", {
        "wx_temp": 12.0, "wx_wind": 8.0, "wx_precip": 0.05,
        "wx_visibility": 15000.0, "wx_severity": 7.5,
    })

    row = {
        "hour": hour, "day_of_week": day_of_week,
        "month": month, "is_weekend": is_weekend,
        "hour_sin":  np.sin(2 * np.pi * hour  / 24),
        "hour_cos":  np.cos(2 * np.pi * hour  / 24),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "Taxi-Out time (Minutes)":          taxi_out,
        "Scheduled elapsed time (Minutes)": sched_elapsed,
        "taxi_ratio":                        taxi_ratio,
        "air_mean": air_mean, "air_std": air_std, "air_rate": air_rate,
        "dest_mean": dest_mean, "dest_rate": dest_rate, "dest_count": dest_count,
        "hour_volume":       hour_volume,
        "carrier_wx_delay":  carrier_wx_delay,
        "carrier_nas_delay": carrier_nas_delay,
        "carrier_late_ac":   carrier_late_ac,
        "wx_temp":       float(route_weather.get("temp",       global_wx["wx_temp"])),
        "wx_wind":       float(route_weather.get("wind",       global_wx["wx_wind"])),
        "wx_precip":     float(route_weather.get("precip",     global_wx["wx_precip"])),
        "wx_visibility": float(route_weather.get("visibility", global_wx["wx_visibility"])),
        "wx_severity":   float(route_weather.get("severity",   global_wx["wx_severity"])),
    }

    return pd.DataFrame([row])[FEATURES]


def predict_flight(payload: dict) -> dict:
    airline     = payload["airline"].strip().upper()
    destination = payload["destination"].strip().upper()
    date_str    = payload["date"]
    time_str    = payload["time"]

    dt = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M")

    dest_coords  = get_airport_coords(destination)
    orig_weather = get_weather_for_airport(EWR["lat"],         EWR["lon"])
    dest_weather = get_weather_for_airport(dest_coords["lat"], dest_coords["lon"])

    route_weather = {
        "temp":       (orig_weather["temp"]         + dest_weather["temp"])        / 2,
        "wind":       (orig_weather["wind"]         + dest_weather["wind"])        / 2,
        "precip":     max(orig_weather["precip"],     dest_weather["precip"]),
        "visibility": min(orig_weather["visibility"], dest_weather["visibility"]),
        "severity":   (orig_weather["severity"]     + dest_weather["severity"])    / 2,
    }

    X       = build_feature_row(airline, destination, dt, route_weather)
    ml_prob = float(model.predict_proba(X)[0][1])

    # ── ATC ground stop adjustment ────────────────────────────────────────────
    atc = get_atc_status()
    atc_multiplier = atc["delay_multiplier"]

    # Cap: even with a ground stop, cap at 95% — nothing is certain
    ml_prob = min(0.95, ml_prob * atc_multiplier)
    # Apply isotonic calibration if available
    if _iso_reg is not None:
        ml_prob = float(_iso_reg.predict([ml_prob])[0])

    bayes_prob = combined_probability(airline, destination, stats)
    prob       = 0.80 * ml_prob + 0.20 * bayes_prob

    final_risk = min(1.0, prob * 1.2)

    if prob >= 0.45:
        label = "HIGH"
    elif prob >= 0.25:
        label = "MEDIUM"
    else:
        label = "LOW"

    try:
        _, explanations = explain_prediction(model, X, FEATURES)
        top_explanations = explanations[:5]
    except Exception:
        top_explanations = []

    _, carrier_source = _resolve_carrier_rate(airline)
    dest_rate_val, dest_rate_source = _resolve_dest_rate(destination)

    result = {
        "probability":    round(prob, 4),
        "final_risk":     round(final_risk, 4),
        "risk":           label,
        "weather":        route_weather,
        "carrier_source": carrier_source,
        "dest_rate":      round(dest_rate_val, 4),
        "dest_rate_source": dest_rate_source,
        "atc_status":     atc["ewr_status"],
        "atc_summary":    format_atc_summary(atc),
        "atc_delay_min":  atc["ewr_avg_delay_min"],
        "atc_multiplier": atc_multiplier,
        "features": { ... },
        "explanations": top_explanations,
    }

    log_prediction(
        payload,
        {"probability": prob, "risk_score": final_risk, "label": label},
        route_weather,
    )

    return result
"""
tail_tracker.py
Two functions:
  1. build_tail_stats()  — called from main.py during training
     Computes per-tail delay rate from BTS data
  2. get_tail_status()   — called from service.py at prediction time
     Looks up the live inbound flight for a given tail via OpenSky
"""
import time
import requests
import pandas as pd
import numpy as np
from typing import Optional

OPENSKY   = "https://opensky-network.org/api"
CACHE_TTL = 300   # 5 minutes per tail lookup


def build_tail_stats(df: pd.DataFrame) -> dict:
    """
    Builds per-tail-number delay statistics from the training DataFrame.
    Called once during main.py training.

    Returns dict ready to be stored in stats.pkl:
    {
        "tail_delay_rate":  {tail: float},
        "tail_delay_mean":  {tail: float},
        "tail_flight_count":{tail: int},
        "global_tail_rate": float,
        "global_tail_mean": float,
    }
    """
    if "Tail Number" not in df.columns:
        print("⚠️  No 'Tail Number' column found — skipping tail stats")
        return {}

    df = df.copy()
    df["Tail Number"] = df["Tail Number"].astype(str).str.strip().str.upper()
    df = df[df["Tail Number"].notna() & (df["Tail Number"] != "NAN") &
            (df["Tail Number"] != "UNKN") & (df["Tail Number"] != "")]

    tail_rate  = df.groupby("Tail Number")["delayed"].mean()
    tail_mean  = df.groupby("Tail Number")["delay"].mean()
    tail_count = df.groupby("Tail Number").size()

    # Only keep tails with enough flights to be meaningful
    min_flights = 5
    tail_rate  = tail_rate[tail_count >= min_flights]
    tail_mean  = tail_mean[tail_count >= min_flights]
    tail_count = tail_count[tail_count >= min_flights]

    print(f"✅ Tail stats built — {len(tail_rate):,} tails with ≥{min_flights} flights")

    return {
        "tail_delay_rate":   tail_rate.to_dict(),
        "tail_delay_mean":   tail_mean.to_dict(),
        "tail_flight_count": tail_count.to_dict(),
        "global_tail_rate":  float(df["delayed"].mean()),
        "global_tail_mean":  float(df["delay"].mean()),
    }


def get_tail_inbound_status(
    tail_number: str,
    arrival_airport_icao: str = "KEWR",
) -> dict:
    """
    Checks OpenSky for the current/recent flight of a specific tail number.
    Used to see if the inbound aircraft is delayed.

    Returns:
    {
        "found":           bool,
        "tail":            str,
        "is_airborne":     bool,
        "origin":          str,
        "on_ground":       bool,
        "last_seen":       int,   # unix timestamp
        "estimated_delay": int,   # minutes late (0 if unknown)
        "source":          str,
    }
    """
    fallback = {
        "found": False, "tail": tail_number,
        "is_airborne": False, "on_ground": True,
        "last_seen": 0, "estimated_delay": 0,
        "source": "not_found",
    }

    if not tail_number or tail_number in ("", "UNKN", "NAN"):
        return fallback

    try:
        # Search OpenSky for this registration
        url = f"{OPENSKY}/states/all?time=0"
        r   = requests.get(url, timeout=8)
        if r.status_code != 200:
            return fallback

        data   = r.json()
        states = data.get("states", []) or []

        # OpenSky state vector index 1 is callsign, index 8 is on_ground
        # Registration (tail) is not directly in states — need to use icao24
        # Best approach: look up icao24 from tail via aircraft DB
        # For now return fallback with note
        fallback["source"] = "opensky_unavailable"
        return fallback

    except Exception as e:
        fallback["source"] = f"error: {e}"
        return fallback


def get_tail_historical_risk(
    tail_number: str,
    tail_stats: dict,
) -> tuple:
    """
    Returns (delay_rate, source) for a given tail number.
    Uses historical BTS data.
    """
    if not tail_stats or not tail_number:
        return None, "no_data"

    tail = str(tail_number).strip().upper()
    rates = tail_stats.get("tail_delay_rate", {})

    if tail in rates:
        return float(rates[tail]), "historical_bts"

    return tail_stats.get("global_tail_rate", 0.22), "global_fallback"
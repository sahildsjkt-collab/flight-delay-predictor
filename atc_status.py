"""
atc_status.py
Fetches live FAA ATC advisory status for EWR and major hubs.
Endpoint: https://nasstatus.faa.gov/api/airport-events
Free public API — no key required.
Results cached for 5 minutes.
"""
import time
import requests
from typing import Optional

_CACHE: dict = {}
_CACHE_TTL   = 300   # 5 minutes

EWR_ID = "EWR"

AFFECTED_HUBS = {
    "EWR", "JFK", "LGA",
    "ORD", "ATL", "LAX",
    "SFO", "DFW", "BOS",
    "IAD", "DCA",
}

FAA_URL = "https://nasstatus.faa.gov/api/airport-events"


def _fetch_raw() -> list:
    try:
        r = requests.get(FAA_URL, timeout=8)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"⚠️  FAA NAS status fetch failed: {e}")
        return []


def get_atc_status(force_refresh: bool = False) -> dict:
    """
    Returns structured ATC status for EWR and connected hubs.
    """
    now = time.time()

    if not force_refresh and _CACHE.get("fetched_at", 0) + _CACHE_TTL > now:
        return _CACHE.copy()

    raw = _fetch_raw()

    result = {
        "ewr_status":        "NORMAL",
        "ewr_avg_delay_min": 0,
        "ewr_reason":        "",
        "hub_delays":        {},
        "any_active_gdp":    False,
        "delay_multiplier":  1.0,
        "raw_advisories":    raw,
        "fetched_at":        now,
        "source":            "FAA NASSTATUS" if raw else "fallback",
    }

    if not raw:
        return result

    for item in raw:
        airport = str(item.get("airportId", "")).strip().upper()

        if airport not in AFFECTED_HUBS:
            continue

        ground_stop  = item.get("groundStop")
        ground_delay = item.get("groundDelay")
        closure      = item.get("airportClosure")
        dep_delay    = item.get("departureDelay")

        avg_delay = 0
        reason    = ""

        # Ground stop — most severe
        if ground_stop:
            result["any_active_gdp"] = True
            avg_delay = max(avg_delay, 60)
            reason    = ground_stop.get("impactingCondition", "UNKNOWN").upper()
            if airport == EWR_ID:
                result["ewr_status"] = "GROUND_STOP"
                result["ewr_reason"] = reason

        # Ground delay program
        if ground_delay:
            result["any_active_gdp"] = True
            mins = int(ground_delay.get("avgDelay") or 0)
            avg_delay = max(avg_delay, mins)
            reason    = ground_delay.get("impactingCondition", "UNKNOWN").upper()
            if airport == EWR_ID:
                if result["ewr_status"] == "NORMAL":
                    result["ewr_status"] = "GROUND_DELAY"
                result["ewr_avg_delay_min"] = mins
                result["ewr_reason"]        = reason

        # Closure
        if closure and airport == EWR_ID:
            result["ewr_status"] = "CLOSURE"

        # Departure delay advisory (less severe — informational)
        if dep_delay and airport == EWR_ID and result["ewr_status"] == "NORMAL":
            avg_str = str(dep_delay.get("averageDelay") or "0")
            try:
                dep_mins = int(avg_str)
                if dep_mins >= 15:
                    result["ewr_status"]        = "DEPARTURE_DELAY"
                    result["ewr_avg_delay_min"] = dep_mins
                    result["ewr_reason"]        = dep_delay.get("reason", "")
                    avg_delay = max(avg_delay, dep_mins)
            except ValueError:
                pass

        if avg_delay > 0:
            result["hub_delays"][airport] = avg_delay

    # Compute delay multiplier
    ewr_delay = result["ewr_avg_delay_min"]
    hub_delay = max(result["hub_delays"].values()) if result["hub_delays"] else 0

    if result["ewr_status"] == "GROUND_STOP":
        result["delay_multiplier"] = 3.48
    elif result["ewr_status"] == "CLOSURE":
        result["delay_multiplier"] = 3.48
    elif ewr_delay >= 60:
        result["delay_multiplier"] = 3.48
    elif ewr_delay >= 30:
        result["delay_multiplier"] = 2.34
    elif ewr_delay >= 15:
        result["delay_multiplier"] = 1.74
    elif hub_delay >= 45:
        result["delay_multiplier"] = 1.20
    elif result["any_active_gdp"]:
        result["delay_multiplier"] = 1.1
    else:
        result["delay_multiplier"] = 1.0

    _CACHE.update(result)
    return result


def format_atc_summary(status: dict) -> str:
    if status["ewr_status"] == "GROUND_STOP":
        return (f"🔴 EWR GROUND STOP — "
                f"{status['ewr_reason']} — all departures held")
    elif status["ewr_status"] == "GROUND_DELAY":
        return (f"🟠 EWR Ground Delay Program — "
                f"avg {status['ewr_avg_delay_min']} min — "
                f"{status['ewr_reason']}")
    elif status["ewr_status"] == "DEPARTURE_DELAY":
        return (f"🟡 EWR Departure Delays — "
                f"avg {status['ewr_avg_delay_min']} min — "
                f"{status['ewr_reason']}")
    elif status["ewr_status"] == "CLOSURE":
        return f"🔴 EWR CLOSURE — {status['ewr_reason']}"
    elif status["hub_delays"]:
        worst = max(status["hub_delays"], key=status["hub_delays"].get)
        mins  = status["hub_delays"][worst]
        return (f"🟡 Upstream delays at {worst} "
                f"({mins} min avg) — may affect EWR connections")
    else:
        return "🟢 No active ATC programs — normal EWR operations"
import textwrap
import math
import os
from typing import Optional
import pandas as pd
import joblib

from service import predict_flight, stats, _enrichment
from carrier_enrichment import get_carrier_stats
from aircraft_lookup import get_route_aircraft, haversine_km, EWR_LAT, EWR_LON
from airport_stats import get_airport_delay_rate

# =========================
# THRESHOLD
# =========================
_THRESHOLD: float = (
    joblib.load("threshold.pkl") if os.path.exists("threshold.pkl") else 0.45
)

# =========================
# AIRPORTS CSV
# =========================
try:
    _airports = pd.read_csv("airports (2).csv", low_memory=False)
    _airports.columns = _airports.columns.str.strip()
except Exception:
    _airports = pd.DataFrame()

# =========================
# AIRPORT STATS
# =========================
_airport_stats: dict = stats.get("airport_stats", {})


def get_airport_info(iata: str) -> dict:
    fallback = {
        "name": iata,
        "municipality": "Unknown",
        "iso_country": "??",
        "type": "unknown",
        "lat": None,
        "lon": None,
    }
    if _airports.empty:
        return fallback
    row = _airports[_airports["iata_code"] == iata]
    if row.empty:
        return fallback
    r = row.iloc[0]
    lat = float(r["latitude_deg"])  if pd.notna(r.get("latitude_deg"))  else None
    lon = float(r["longitude_deg"]) if pd.notna(r.get("longitude_deg")) else None
    return {
        "name":         str(r.get("name",         iata)),
        "municipality": str(r.get("municipality", "Unknown")),
        "iso_country":  str(r.get("iso_country",  "??")),
        "type":         str(r.get("type",          "unknown")),
        "lat":          lat,
        "lon":          lon,
    }


def get_airport_country(iata: str) -> str:
    if _airports.empty:
        return ""
    row = _airports[_airports["iata_code"] == iata]
    if row.empty:
        return ""
    return str(row.iloc[0].get("iso_country", ""))


def airport_display(iata: str, info: dict) -> str:
    return (
        f"{iata}  {info['name']}"
        f"  ({info['municipality']}, {info['iso_country']})"
    )


# =========================
# FORMATTING HELPERS
# =========================
W = 60


def divider(char: str = "═") -> None:
    print(char * W)


def section(title: str) -> None:
    print(f"\n{'─' * W}")
    print(f"  {title}")
    print(f"{'─' * W}")


def weather_block(wx: dict) -> None:
    sev = wx.get("severity", 0)
    if sev < 5:
        cond = "☀  Clear / Good"
    elif sev < 12:
        cond = "🌤  Mild"
    elif sev < 20:
        cond = "🌧  Moderate — some impact"
    else:
        cond = "⛈  Severe — significant impact"

    print(f"    Temperature  : {wx.get('temp',       0):>8.1f} °C")
    print(f"    Wind Speed   : {wx.get('wind',       0):>8.1f} m/s")
    print(f"    Precipitation: {wx.get('precip',     0):>8.3f} mm")
    print(f"    Visibility   : {wx.get('visibility', 0):>8.0f} m")
    print(f"    Severity     : {wx.get('severity',   0):>8.2f}")
    print(f"    Conditions   : {cond}")


def risk_bar(prob: float, width: int = 28) -> str:
    filled = int(prob * width)
    return f"[{'█' * filled}{'░' * (width - filled)}] {prob:.1%}"


def shap_bar(impact: float, max_impact: float, width: int = 12) -> str:
    if max_impact == 0:
        return " " * width
    magnitude = min(int(abs(impact) / max_impact * width), width)
    if impact >= 0:
        return "▮" * magnitude + " " * (width - magnitude)
    return "▯" * magnitude + " " * (width - magnitude)


def source_badge(source: str) -> str:
    badges = {
        "training_data":    "🟢 Training data",
        "BTS":              "🔵 BTS verified",
        "category_prior":   "🟡 Category prior",
        "airport_database": "🔵 Airport database",
        "country_prior":    "🟡 Country prior",
        "global_fallback":  "⚪ Global fallback",
    }
    return badges.get(source, f"⚪ {source}")


# =========================
# MAIN
# =========================
def main() -> None:
    divider("═")
    print("  ✈   EWR FLIGHT DELAY RISK ENGINE")
    divider("═")

    airline     = input("\n  Airline code       (e.g. UA) : ").strip().upper()
    destination = input("  Destination IATA   (e.g. LAX): ").strip().upper()
    date_str    = input("  Date               (YYYY-MM-DD): ").strip()
    time_str    = input("  Departure time     (HH:MM, 24h): ").strip()

    if not airline or not destination or not date_str or not time_str:
        print("\n  ❌ All fields are required.")
        return

    payload = {
        "airline":     airline,
        "destination": destination,
        "date":        date_str,
        "time":        time_str,
    }

    print("\n  ⏳ Running prediction...")

    try:
        result = predict_flight(payload)
    except Exception as exc:
        print(f"\n  ❌ Prediction failed: {exc}")
        return

    # ── Lookups ───────────────────────────────────────────────────────────────
    ewr_info  = get_airport_info("EWR")
    dest_info = get_airport_info(destination)

    carrier_ext    = get_carrier_stats(
        airline, _enrichment, stats.get("global_air_rate", 0.22)
    )
    carrier_name   = carrier_ext.get("name", airline)
    carrier_source = result.get("carrier_source", "unknown")

    known_in_training = airline     in stats.get("air_rate",  {})
    known_dest        = destination in stats.get("dest_rate", {})

    dest_lat = dest_info.get("lat")
    dest_lon = dest_info.get("lon")

    dist_km = None  # type: Optional[float]
    if dest_lat is not None and dest_lon is not None:
        dist_km = haversine_km(EWR_LAT, EWR_LON, dest_lat, dest_lon)

    dest_rate_val    = result.get("dest_rate",        0.224)
    dest_rate_source = result.get("dest_rate_source", "global_fallback")

    # ── AIRPORTS ──────────────────────────────────────────────────────────────
    section("✈  AIRPORTS")
    print(f"  ORIGIN : {airport_display('EWR', ewr_info)}")
    print(f"  DEST   : {airport_display(destination, dest_info)}")
    print(f"  Type   : {dest_info['type'].replace('_', ' ').title()}")

    if dist_km is not None:
        if dist_km < 800:
            haul = "Short-haul"
        elif dist_km < 3500:
            haul = "Medium-haul"
        elif dist_km < 6500:
            haul = "Long-haul"
        else:
            haul = "Ultra-long-haul"
        print(f"  Route  : {haul}  ({dist_km:,.0f} km)")

    # ── AIRCRAFT ──────────────────────────────────────────────────────────────
    section("🛩  TYPICAL AIRCRAFT ON THIS ROUTE")

    ac_info = get_route_aircraft(
        dest_iata=destination,
        airline_iata=airline,
        dest_lat=dest_lat,
        dest_lon=dest_lon,
    )
    ac_type = ac_info.get("aircraft_type", "Unknown")
    ac_conf = ac_info.get("confidence",    "low")
    ac_src  = ac_info.get("source",        "none")

    conf_icon = {"high": "🟢", "medium": "🟡", "low": "🟠"}.get(ac_conf, "⚪")
    src_label = {
        "route_database":       "Route database",
        "destination_database": "Destination database",
        "OpenSky":              "OpenSky Network (live)",
        "distance_estimate":    "Distance estimate",
    }.get(ac_src, ac_src)

    print(f"  Aircraft   : {ac_type}")
    print(f"  Confidence : {conf_icon} {ac_conf.title()}  ({src_label})")
    if dist_km is not None:
        print(f"  Distance   : {dist_km:,.0f} km")

    all_types = ac_info.get("all_types", {})
    if isinstance(all_types, dict) and len(all_types) > 1:
        others = [
            (k, v) for k, v in
            sorted(all_types.items(), key=lambda x: -x[1])
            if k != ac_type
        ][:2]
        if others:
            print(
                "  Also seen  : "
                + "  |  ".join(f"{k} ({v}x)" for k, v in others)
            )

    # ── WEATHER ───────────────────────────────────────────────────────────────
    section("🌦  LIVE WEATHER  (Route — blended EWR + Destination)")
    weather_block(result.get("weather", {}))

    # ── CARRIER ───────────────────────────────────────────────────────────────
    section(f"✈  CARRIER — {airline}  {carrier_name}")
    print(f"  Data source  : {source_badge(carrier_source)}")

    if known_in_training:
        total_flights = int(stats.get("air_total", {}).get(airline, 0))
        print(
            f"  Delay rate   : {stats['air_rate'].get(airline, 0):.1%}"
            f"  (from {total_flights:,} EWR flights in training)"
        )
        print(f"  Avg delay    : {stats['air_mean'].get(airline, 0):.1f} min")
        print(
            f"  Weather del  : "
            f"{stats['carrier_wx_delay'].get(airline, 0):.1f} min avg"
        )
        print(
            f"  Late aircraft: "
            f"{stats['carrier_late_ac'].get(airline, 0):.1f} min avg"
        )
        print(
            f"  NAS delay    : "
            f"{stats['carrier_nas_delay'].get(airline, 0):.1f} min avg"
        )
    else:
        ext_rate = carrier_ext.get("delay_rate",  stats.get("global_air_rate", 0.22))
        ext_ot   = carrier_ext.get("on_time_pct", (1.0 - ext_rate) * 100)
        print(f"  On-time %    : {ext_ot:.1f}%")
        print(f"  Delay rate   : {ext_rate:.1%}")
        print(
            f"  ℹ  Not in EWR training data"
            f" — estimate from {source_badge(carrier_source)}"
        )

    # ── DESTINATION ───────────────────────────────────────────────────────────
    section(f"🛬  DESTINATION — {destination}  {dest_info['name']}")

    if known_dest:
        print(
            f"  Delay rate   : "
            f"{stats['dest_rate'].get(destination, 0):.1%}"
            f"  {source_badge('training_data')}"
        )
        print(f"  Avg delay    : {stats['dest_mean'].get(destination, 0):.1f} min")
        print(
            f"  Flights      : "
            f"{int(stats['dest_count'].get(destination, 0)):,}"
            f" in EWR training data"
        )
    else:
        print(
            f"  Delay rate   : {dest_rate_val:.1%}"
            f"  {source_badge(dest_rate_source)}"
        )
        print(f"  On-time %    : {(1.0 - dest_rate_val) * 100:.1f}%")
        print("  ℹ  Not in EWR training data — airport-specific rate used")

        if dest_rate_val < 0.17:
            tier = "🟢 Very punctual airport globally"
        elif dest_rate_val < 0.22:
            tier = "🟡 Average punctuality"
        elif dest_rate_val < 0.26:
            tier = "🟠 Above-average delays"
        else:
            tier = "🔴 High-delay airport"
        print(f"  Profile      : {tier}")

    # ── SHAP ──────────────────────────────────────────────────────────────────
    section("🔍  TOP CONTRIBUTING FACTORS  (SHAP)")
    explanations = result.get("explanations", [])

    if explanations:
        max_impact = max(
            (abs(e["impact"]) for e in explanations), default=1.0
        ) or 1.0
        print(f"  {'Feature':<36} {'Value':>8}   Dir   Impact")
        print(f"  {'─'*36} {'─'*8}   {'─'*3}   {'─'*12}")
        for e in explanations:
            direction = "▲+" if e["impact"] > 0 else "▼-"
            bar = shap_bar(e["impact"], max_impact)
            print(
                f"  {e['feature']:<36} {e['value']:>8.3f}"
                f"   {direction}    {bar}"
            )
    else:
        print("  (install shap for explanations: pip install shap)")

    # ── RESULT ────────────────────────────────────────────────────────────────
    section("📊  PREDICTION RESULT")

    prob       = result.get("probability", 0.0)
    final_risk = result.get("final_risk",  0.0)
    label      = result.get("risk",        "UNKNOWN")
    icons      = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴"}

    print(f"\n  Delay Probability : {risk_bar(prob)}")
    print(f"  Risk Score        : {final_risk:.3f}")
    print(f"  Risk Level        : {icons.get(label, '⚪')}  {label}")
    print(
        f"\n  Risk brackets:"
        f" 🟢 LOW < 25%  |  🟡 MEDIUM 25–45%  |  🔴 HIGH > 45%"
    )

    print()
    if known_in_training and known_dest:
        flights = int(stats["dest_count"].get(destination, 0))
        print(
            f"  ✅ High confidence"
            f" — {flights:,} historical EWR→{destination} flights."
        )
    elif known_in_training:
        print(
            f"  ℹ  Medium confidence — carrier known, using"
            f" {dest_info['name']}"
            f" airport-specific delay rate ({dest_rate_val:.1%})."
        )
    elif carrier_source == "BTS":
        print(
            f"  🔵 Medium confidence — carrier BTS-verified,"
            f" destination airport rate: {dest_rate_val:.1%}."
        )
    elif carrier_source == "category_prior":
        print(
            f"  🟡 Lower confidence — carrier estimated,"
            f" destination airport rate: {dest_rate_val:.1%}."
        )
    else:
        print(f"  ⚪ Estimated — airport delay rate: {dest_rate_val:.1%}.")

    dest_name_short = (
        dest_info["name"]
        .replace(" International Airport", "")
        .replace(" Airport", "")
    )

    print(f"\n  {'─' * 56}")
    if label == "LOW":
        summary = (
            f"This {airline} flight to {dest_name_short} looks low-risk. "
            f"Current conditions and scheduling keep the probability"
            f" at {prob:.0%}."
        )
    elif label == "MEDIUM":
        summary = (
            f"Moderate delay risk for {airline} to {dest_name_short}. "
            f"The {time_str} slot and current conditions give a {prob:.0%}"
            f" delay probability — worth monitoring closer to departure."
        )
    else:
        summary = (
            f"High delay risk flagged for {airline} to {dest_name_short}. "
            f"{prob:.0%} probability — check EWR departure boards and"
            f" consider buffer time before heading to the airport."
        )

    for line in textwrap.wrap(summary, width=56):
        print(f"  {line}")

    divider("═")
    print("  ✔  DONE")
    divider("═")
    print()


if __name__ == "__main__":
    main()
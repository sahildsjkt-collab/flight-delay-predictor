"""
aircraft_lookup.py
Static EWR route → aircraft database (primary)
OpenSky Network lookup (secondary, cached 7 days)
Haversine distance fallback (tertiary)
"""
import json
import os
import time
import math
import requests
from typing import Optional, Dict, Tuple

CACHE_FILE = "aircraft_cache.json"
CACHE_TTL  = 7 * 86400
EWR_ICAO   = "KEWR"
EWR_LAT    = 40.6895
EWR_LON    = -74.1745
OPENSKY    = "https://opensky-network.org/api"

# =========================
# STATIC ROUTE DATABASE
# (airline_iata, dest_iata) -> aircraft type
# =========================
_ROUTE_AIRCRAFT: Dict[Tuple[str, str], str] = {
    # ── United Airlines (UA) ─────────────────────────────────────────────────
    ("UA", "BOS"): "Embraer E175, Boeing 737 900ER/MAX 9",
    ("UA", "DCA"): "Mitsubishi CRJ-550",
    ("UA", "PHL"): "Embraer E175",
    ("UA", "BGR"): "Embraer E175",
    ("UA", "BTV"): "Mitsubishi CRJ-550",
    ("UA", "AVL"): "Mitsubishi CRJ-550",
    ("UA", "PWM"): "Embraer E175",
    ("UA", "ALB"): "Embraer E175",
    ("UA", "SYR"): "Embraer E175",
    ("UA", "BUF"): "Embraer E175",
    ("UA", "ROC"): "Embraer E175",
    ("UA", "PIT"): "Embraer E175",
    ("UA", "CMH"): "Embraer E175",
    ("UA", "IND"): "Embraer E175",
    ("UA", "ORF"): "Embraer E175",
    ("UA", "YUL"): "Embraer E175",
    ("UA", "CHS"): "Embraer E175",
    ("UA", "MSN"): "Embraer E175",
    ("UA", "RDU"): "Boeing 737-700",
    ("UA", "CLT"): "Boeing 737-700",
    ("UA", "DTW"): "Boeing 737 Series/Embraer E175",
    ("UA", "STL"): "Boeing 737-700",
    ("UA", "MKE"): "Boeing 737-700",
    ("UA", "ORD"): "Boeing 737-800/MAX 9, Boeing 737-900ER/MAX 9",
    ("UA", "ATL"): "Boeing 737-800",
    ("UA", "MCI"): "Boeing 737 MAX 8",
    ("UA", "FLL"): "Boeing 737-800",
    ("UA", "TPA"): "Boeing 737 MAX 8/MAX 9",
    ("UA", "MCO"): "Boeing 737 MAX 8, Boeing 737 900ER/MAX 9, Boeing 757-200",
    ("UA", "PBI"): "Boeing 737-800/MAX 8, Boeing 737-900ER/MAX 9, Airbus A319",
    ("UA", "MSP"): "Boeing 737-800",
    ("UA", "MSY"): "Boeing 737-900ER/MAX 9, Airbus A319",
    ("UA", "SLC"): "Boeing 737 MAX 8/MAX 9",
    ("UA", "SAT"): "Boeing 737-800",
    ("UA", "AUS"): "Boeing 737 MAX 9/Airbus A319",
    ("UA", "SJU"): "Boeing 737-900ER/MAX 9, Boeing 767-400ER",
    ("UA", "BQN"): "Boeing 737 MAX 9/MAX 8",
    ("UA", "SAV"): "Boeing 737 MAX 8",
    ("UA", "STT"): "Boeing 737 MAX 8",
    ("UA", "ANC"): "Boeing 737 MAX 8",
    ("UA", "NAS"): "Boeing 737 MAX 8",
    ("UA", "RSW"): "Boeing 737 MAX 8",
    ("UA", "MBJ"): "Boeing 737-900ER/MAX 9",
    ("UA", "GCM"): "Boeing 737 MAX 8",
    ("UA", "CUN"): "Boeing 737-900ER/MAX 9",
    ("UA", "PVR"): "Boeing 737 MAX 9",
    ("UA", "SJD"): "Boeing 737 MAX 9",
    ("UA", "AUA"): "Boeing 737 MAX 9",
    ("UA", "GDL"): "Boeing 737-800/MAX 8",
    ("UA", "MIA"): "Boeing 737-900ER",
    ("UA", "LAX"): "Boeing 787-9/10, Boeing 757, Airbus A321neo",
    ("UA", "DEN"): "Boeing 737-900ER/MAX 9, Airbus A321neo",
    ("UA", "PHX"): "Boeing 737-900ER",
    ("UA", "SAN"): "Boeing 737 MAX 9/MAX 8",
    ("UA", "MEX"): "Boeing 737 MAX 8",
    ("UA", "UIO"): "Boeing 737-900ER",
    ("UA", "SFO"): "Boeing 757-200",
    ("UA", "SEA"): "Boeing 757-200",
    ("UA", "LAS"): "Boeing 737 MAX 8/MAX 9",
    ("UA", "PDX"): "Boeing 757-200",
    ("UA", "IAH"): "Boeing 757-200",
    ("UA", "DUB"): "Boeing 757-200",
    ("UA", "LIR"): "Boeing 737 MAX 8",
    ("UA", "MAN"): "Boeing 757-200",
    ("UA", "HNL"): "Boeing 787-8",
    ("UA", "DEL"): "Boeing 787-9",
    ("UA", "BOM"): "Boeing 787-8",
    ("UA", "SIN"): "Boeing 787-9",
    ("UA", "PTY"): "Boeing 737 MAX 9",
    ("UA", "OGG"): "Boeing 767-300ER",
    ("UA", "KOA"): "Boeing 767-300ER",
    ("UA", "LGW"): "Boeing 767-300ER",
    ("UA", "CDG"): "Boeing 777-200ER",
    ("UA", "AMS"): "Boeing 777-200ER",
    ("UA", "ZRH"): "Boeing 767-300ER",
    ("UA", "VIE"): "Boeing 767-300ER",
    ("UA", "FCO"): "Boeing 777-300ER",
    ("UA", "MXP"): "Boeing 767-300ER",
    ("UA", "BCN"): "Boeing 767-300ER",
    ("UA", "MAD"): "Boeing 767-300ER",
    ("UA", "LIS"): "Boeing 767-300ER",
    ("UA", "IST"): "Boeing 767-300ER",
    ("UA", "ATH"): "Boeing 767-300ER",
    ("UA", "CPH"): "Boeing 767-300ER",
    ("UA", "OSL"): "Boeing 767-300ER",
    ("UA", "ARN"): "Boeing 767-300ER",
    ("UA", "HEL"): "Boeing 767-300ER",
    ("UA", "WAW"): "Boeing 767-300ER",
    ("UA", "GRU"): "Boeing 777-200ER",
    ("UA", "BOG"): "Boeing 737 MAX 8",
    ("UA", "LIM"): "Boeing 767-300ER",
    ("UA", "SCL"): "Boeing 767-300ER",
    ("UA", "EZE"): "Boeing 767-300ER",
    ("UA", "LHR"): "Boeing 767-300ER/400ER, Boeing 787-9, Boeing 777-200ER",
    ("UA", "FRA"): "Boeing 777-200ER",
    ("UA", "NRT"): "Boeing 777-200ER",
    ("UA", "HKG"): "Boeing 777-200ER",
    ("UA", "PEK"): "Boeing 777-200ER",
    ("UA", "PVG"): "Boeing 777-200ER",
    ("UA", "ICN"): "Boeing 777-200ER",
    ("UA", "SNN"): "Boeing 757-200",
    ("UA", "OPO"): "Boeing 757-200",
    ("UA", "VCE"): "Boeing 767-400ER",


    # ── American Airlines (AA) ────────────────────────────────────────────────
    ("AA", "MIA"): "Boeing 737-800/MAX 8, Airbus A320/A321",
    ("AA", "ORD"): "Boeing 737-800/MAX 8, Airbus A320/A321",
    ("AA", "DFW"): "Boeing 737-800/MAX 8, Airbus A320/A321",
    ("AA", "LAX"): "Boeing 737-800/MAX 8, Airbus A320/A321",
    ("AA", "PHX"): "Boeing 737-800/MAX 8, Airbus A320/A321",
    ("AA", "CUN"): "Boeing 737-800/MAX 8, Airbus A320/A321",
    ("AA", "SJU"): "Boeing 737-800/MAX 8, Airbus A320/A321",
    ("AA", "BOG"): "Boeing 737-800/MAX 8, Airbus A320/A321",
    ("AA", "LIM"): "Boeing 737-800/MAX 8, Airbus A320/A321",
    ("AA", "CLT"): "Boeing 737-800/MAX 8, Airbus A320/A321",
    ("AA", "MAD"): "Boeing 787-8",
    ("AA", "FCO"): "Boeing 787-8",
    ("AA", "GRU"): "Boeing 787-8",
    ("AA", "SCL"): "Boeing 787-9",
    ("AA", "EZE"): "Boeing 787-9",
    ("AA", "LHR"): "Boeing 777-200ER",
    ("AA", "CDG"): "Boeing 777-200ER",
    ("AA", "BCN"): "Boeing 777-200ER",

    # ── JetBlue (B6) ──────────────────────────────────────────────────────────
    ("B6", "BOS"): "Airbus A320",
    ("B6", "FLL"): "Airbus A320",
    ("B6", "MCO"): "Airbus A320",
    ("B6", "TPA"): "Airbus A320",
    ("B6", "SJU"): "Airbus A320",
    ("B6", "LGB"): "Airbus A320",
    ("B6", "MIA"): "Airbus A321",
    ("B6", "LAX"): "Airbus A321",
    ("B6", "SFO"): "Airbus A321",
    ("B6", "LHR"): "Airbus A321XLR",
    ("B6", "AMS"): "Airbus A321XLR",
    ("B6", "CDG"): "Airbus A321XLR",
    ("B6", "LGW"): "Airbus A321XLR",
    ("B6", "BCN"): "Airbus A321XLR",
    ("B6", "DUB"): "Airbus A321XLR",
    ("B6", "MAD"): "Airbus A321XLR",

    # ── Delta (DL) ────────────────────────────────────────────────────────────
    ("DL", "ATL"): "Boeing 737-800",
    ("DL", "DTW"): "Boeing 737-800",
    ("DL", "MSP"): "Boeing 737-800",
    ("DL", "SLC"): "Boeing 737-800",
    ("DL", "LAX"): "Boeing 757-200",
    ("DL", "LHR"): "Airbus A330-200",
    ("DL", "FCO"): "Boeing 767-400ER",
    ("DL", "NRT"): "Boeing 767-300ER",
    ("DL", "CDG"): "Airbus A350-900",
    ("DL", "AMS"): "Airbus A330-300",
    ("DL", "ATH"): "Airbus A330-300",
    ("DL", "ICN"): "Airbus A350-900",

    # ── Southwest (WN) ────────────────────────────────────────────────────────
    ("WN", "ORD"): "Boeing 737-800",
    ("WN", "MDW"): "Boeing 737-800",
    ("WN", "DAL"): "Boeing 737-800",
    ("WN", "HOU"): "Boeing 737-800",
    ("WN", "DEN"): "Boeing 737-800",
    ("WN", "MCO"): "Boeing 737-800",
    ("WN", "TPA"): "Boeing 737-800",
    ("WN", "ATL"): "Boeing 737 MAX 8",
    ("WN", "LAX"): "Boeing 737 MAX 8",
    ("WN", "LAS"): "Boeing 737 MAX 8",

    # ── Alaska Airlines (AS) ──────────────────────────────────────────────────
    ("AS", "SEA"): "Boeing 737 MAX 9",
    ("AS", "LAX"): "Boeing 737-900ER",
    ("AS", "SFO"): "Boeing 737-900ER",
    ("AS", "ANC"): "Boeing 737-900ER",
    ("AS", "PDX"): "Boeing 737-800",

    # ── Spirit (NK) ───────────────────────────────────────────────────────────
    ("NK", "MCO"): "Airbus A320neo",
    ("NK", "FLL"): "Airbus A320neo",
    ("NK", "ATL"): "Airbus A320neo",
    ("NK", "ORD"): "Airbus A320neo",
    ("NK", "LAS"): "Airbus A320neo",
    ("NK", "DFW"): "Airbus A320neo",
    ("NK", "MIA"): "Airbus A321",
    ("NK", "LAX"): "Airbus A321",
    ("NK", "SJU"): "Airbus A321",

    # ── Frontier (F9) ─────────────────────────────────────────────────────────
    ("F9", "DEN"): "Airbus A320neo",
    ("F9", "MCO"): "Airbus A320neo",
    ("F9", "TPA"): "Airbus A320neo",
    ("F9", "PHX"): "Airbus A320neo",
    ("F9", "ATL"): "Airbus A320neo",
    ("F9", "ORD"): "Airbus A320neo",
    ("F9", "MIA"): "Airbus A321neo",
    ("F9", "LAS"): "Airbus A321neo",
    ("F9", "LAX"): "Airbus A321neo",

    # ── Hawaiian Airlines (HA) ────────────────────────────────────────────────
    ("HA", "HNL"): "Airbus A330-200",
    ("HA", "OGG"): "Airbus A330-200",

    # ── Allegiant (G4) ────────────────────────────────────────────────────────
    ("G4", "PIE"): "Airbus A320",
    ("G4", "SFB"): "Airbus A320",
    ("G4", "LAS"): "Airbus A320",
    ("G4", "PGD"): "Airbus A319",

    # ── British Airways (BA) ──────────────────────────────────────────────────
    ("BA", "LHR"): "Boeing 777-200ER",
    ("BA", "LGW"): "Boeing 787-9",
    ("BA", "MAN"): "Boeing 787-8",

    # ── Lufthansa (LH) ────────────────────────────────────────────────────────
    ("LH", "FRA"): "Airbus A340-600",
    ("LH", "MUC"): "Airbus A340-300",

    # ── Air France (AF) ───────────────────────────────────────────────────────
    ("AF", "CDG"): "Boeing 777-200ER",

    # ── KLM (KL) ──────────────────────────────────────────────────────────────
    ("KL", "AMS"): "Boeing 787-9",

    # ── Aer Lingus (EI) ───────────────────────────────────────────────────────
    ("EI", "DUB"): "Airbus A330-300",
    ("EI", "SNN"): "Airbus A321",

    # ── Iberia (IB) ───────────────────────────────────────────────────────────
    ("IB", "MAD"): "Airbus A330-200",

    # ── TAP Air Portugal (TP) ─────────────────────────────────────────────────
    ("TP", "LIS"): "Airbus A330-200",
    ("TP", "OPO"): "Airbus A321neo",

    # ── Swiss (LX) ────────────────────────────────────────────────────────────
    ("LX", "ZRH"): "Airbus A330-300",

    # ── Austrian (OS) ─────────────────────────────────────────────────────────
    ("OS", "VIE"): "Boeing 767-300ER",

    # ── Turkish Airlines (TK) ─────────────────────────────────────────────────
    ("TK", "IST"): "Boeing 777-300ER",

    # ── Emirates (EK) ─────────────────────────────────────────────────────────
    ("EK", "DXB"): "Boeing 777-300ER",
    ("EK", "ATH"): "Boeing 777-300ER",

    # ── Qatar Airways (QR) ────────────────────────────────────────────────────
    ("QR", "DOH"): "Boeing 777-300ER",

    # ── Etihad (EY) ───────────────────────────────────────────────────────────
    ("EY", "AUH"): "Boeing 787-9",

    # ── Air India (AI) ────────────────────────────────────────────────────────
    ("AI", "DEL"): "Airbus A350-900",
    ("AI", "BOM"): "Boeing 777-300ER",

    # ── Singapore Airlines (SQ) ───────────────────────────────────────────────
    ("SQ", "SIN"): "Airbus A350-900ULR",

    # ── Cathay Pacific (CX) ───────────────────────────────────────────────────
    ("CX", "HKG"): "Boeing 777-300ER",

    # ── Air Canada (AC) ───────────────────────────────────────────────────────
    ("AC", "YYZ"): "Airbus A320",
    ("AC", "YUL"): "Airbus A319",
    ("AC", "YVR"): "Boeing 787-9",

    # ── WestJet (WS) ──────────────────────────────────────────────────────────
    ("WS", "YYZ"): "Boeing 737-800",
    ("WS", "YYC"): "Boeing 737-800",

    # ── Air Transat (TS) ──────────────────────────────────────────────────────
    ("TS", "YYZ"): "Airbus A321",
    ("TS", "YUL"): "Airbus A330-200",

    # ── Aeromexico (AM) ───────────────────────────────────────────────────────
    ("AM", "MEX"): "Boeing 737 MAX 8",
    ("AM", "GDL"): "Boeing 737-800",
    ("AM", "MTY"): "Boeing 737-800",

    # ── Copa Airlines (CM) ────────────────────────────────────────────────────
    ("CM", "PTY"): "Boeing 737-800",

    # ── Avianca (AV) ──────────────────────────────────────────────────────────
    ("AV", "BOG"): "Airbus A320",
    ("AV", "MDE"): "Airbus A320",

    # ── LATAM (LA) ────────────────────────────────────────────────────────────
    ("LA", "GRU"): "Boeing 767-300ER",
    ("LA", "EZE"): "Boeing 767-300ER",
    ("LA", "SCL"): "Boeing 787-8",
    ("LA", "BOG"): "Airbus A320",
    ("LA", "LIM"): "Airbus A320",

    # ── Ethiopian Airlines (ET) ───────────────────────────────────────────────
    ("ET", "ADD"): "Boeing 787-8",
    ("ET", "LFW"): "Boeing 787-8",

    # ── Royal Air Maroc (AT) ──────────────────────────────────────────────────
    ("AT", "CMN"): "Boeing 787-8",

    # ── Norse Atlantic (N0) ───────────────────────────────────────────────────
    ("N0", "LGW"): "Boeing 787-9",
    ("N0", "OSL"): "Boeing 787-9",
    ("N0", "CDG"): "Boeing 787-9",
    ("N0", "BCN"): "Boeing 787-9",
    ("N0", "AMS"): "Boeing 787-9",
    ("N0", "ATH"): "Boeing 787-9",

    # ── Condor (DE) ───────────────────────────────────────────────────────────
    ("DE", "FRA"): "Boeing 767-300ER",

    # ── Icelandair (FI) ───────────────────────────────────────────────────────
    ("FI", "KEF"): "Boeing 757-200W",

    # ── LOT Polish (LO) ───────────────────────────────────────────────────────
    ("LO", "WAW"): "Boeing 787-8",

    # ── Brussels Airlines (SN) ────────────────────────────────────────────────
    ("SN", "BRU"): "Airbus A330-300",

    # ── Finnair (AY) ──────────────────────────────────────────────────────────
    ("AY", "HEL"): "Airbus A350-900",

    # ── SAS (SK) ──────────────────────────────────────────────────────────────
    ("SK", "CPH"): "Airbus A330-300",
    ("SK", "ARN"): "Airbus A330-300",
    ("SK", "OSL"): "A321NXLR",

    # ── Caribbean Airlines (BW) ───────────────────────────────────────────────
    ("BW", "POS"): "Boeing 737-800",
    ("BW", "BGI"): "Boeing 737-800",

    # ── ITA Airways (AZ) ──────────────────────────────────────────────────────
    ("AZ", "FCO"): "Airbus A330-900neo",
    ("AZ", "MXP"): "Airbus A330-200",

    # ── Sun Country (SY) ──────────────────────────────────────────────────────
    ("SY", "MSP"): "Boeing 737-800",

    # ── Arajet (DM) ──────────────────────────────────────────────────────
    ("DM", "PUJ"): "Boeing 737 MAX 8",
}

# Destination-only fallback (any airline)
_DEST_AIRCRAFT: Dict[str, str] = {
    "LHR": "Boeing 777-200ER",
    "CDG": "Boeing 777-200ER",
    "FRA": "Boeing 767-300ER",
    "AMS": "Boeing 787-9",
    "ZRH": "Boeing 767-300ER",
    "VIE": "Boeing 767-300ER",
    "FCO": "Boeing 767-300ER",
    "MXP": "Boeing 767-300ER",
    "MAD": "Boeing 767-300ER",
    "BCN": "Boeing 767-300ER",
    "LIS": "Boeing 767-300ER",
    "DUB": "Airbus A330-300",
    "IST": "Boeing 777-300ER",
    "ATH": "Boeing 767-300ER",
    "CPH": "Airbus A330-300",
    "ARN": "Airbus A330-300",
    "OSL": "Airbus A330-200",
    "HEL": "Airbus A350-900",
    "WAW": "Boeing 787-8",
    "BRU": "Airbus A330-300",
    "LGW": "Boeing 787-9",
    "MAN": "Boeing 757-200W",
    "EDI": "Boeing 757-200W",
    "DXB": "Boeing 777-300ER",
    "DOH": "Boeing 777-300ER",
    "AUH": "Boeing 787-9",
    "TLV": "Boeing 787-9",
    "CAI": "Boeing 777-300ER",
    "ADD": "Boeing 787-9",
    "CMN": "Boeing 787-8",
    "NRT": "Boeing 777-200ER",
    "HND": "Boeing 777-200ER",
    "ICN": "Boeing 777-200ER",
    "HKG": "Boeing 777-300ER",
    "SIN": "Airbus A350-900ULR",
    "BKK": "Boeing 777-300ER",
    "KUL": "Airbus A350-900",
    "DEL": "Boeing 787-8",
    "BOM": "Boeing 787-8",
    "SYD": "Boeing 787-9",
    "MEL": "Boeing 777-200ER",
    "AKL": "Boeing 787-9",
    "PEK": "Boeing 777-200ER",
    "PVG": "Boeing 777-200ER",
    "GRU": "Boeing 767-300ER",
    "EZE": "Boeing 787-9",
    "SCL": "Boeing 787-8",
    "BOG": "Boeing 767-300ER",
    "LIM": "Boeing 767-300ER",
    "UIO": "Boeing 737-800",
    "MEX": "Boeing 737 MAX 8",
    "CUN": "Boeing 737-800",
    "PTY": "Boeing 737-800",
    "YYZ": "Airbus A320",
    "YUL": "Airbus A319",
    "YVR": "Boeing 787-9",
    "HNL": "Boeing 787-8",
    "OGG": "Boeing 767-300ER",
    "LAX": "Boeing 737-900ER",
    "SFO": "Boeing 757-200",
    "SEA": "Boeing 757-200",
    "DEN": "Boeing 737-900ER",
    "ORD": "Boeing 737-800",
    "MIA": "Boeing 737-900ER",
    "ATL": "Boeing 737-800",
    "LAS": "Boeing 757-200",
    "PHX": "Boeing 737-900ER",
    "IAH": "Boeing 757-200",
    "DFW": "Boeing 737-800",
    "MCO": "Boeing 737-800",
    "FLL": "Boeing 737-800",
    "TPA": "Boeing 737-800",
    "BOS": "Embraer E175",
    "SJU": "Boeing 737-800",
    "NAS": "Boeing 737-800",
    "MBJ": "Boeing 737-800",
    "KEF": "Boeing 757-200W",
}


# =========================
# HAVERSINE DISTANCE
# =========================
def haversine_km(
    lat1: float, lon1: float,
    lat2: float, lon2: float,
) -> float:
    R    = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a    = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def distance_based_aircraft(dist_km: float) -> str:
    if dist_km < 400:
        return "Embraer E175 / Bombardier CRJ-700"
    elif dist_km < 900:
        return "Boeing 737-700 / Airbus A319"
    elif dist_km < 2000:
        return "Boeing 737-800 / Airbus A320"
    elif dist_km < 4000:
        return "Boeing 757-200 / Boeing 737-900ER"
    elif dist_km < 7000:
        return "Boeing 767-300ER / Airbus A330-200"
    else:
        return "Boeing 777-200ER / Boeing 787-9"


# =========================
# CACHE HELPERS
# =========================
def _load_cache() -> dict:
    if not os.path.exists(CACHE_FILE):
        return {}
    try:
        with open(CACHE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_cache(data: dict) -> None:
    try:
        with open(CACHE_FILE, "w") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


# =========================
# OPENSKY LOOKUP
# =========================
def _opensky_aircraft_type(icao24: str) -> str:
    try:
        url = f"{OPENSKY}/metadata/aircraft/icao/{icao24.lower()}"
        r   = requests.get(url, timeout=5)
        if r.status_code == 200:
            data  = r.json()
            model = data.get("model", "")
            manuf = data.get("manufacturerName", "")
            if model:
                return "{} {}".format(manuf, model).strip()
    except Exception:
        pass
    return ""


def _opensky_route_lookup(dest_icao: str, airline_iata: str) -> dict:
    cache     = _load_cache()
    cache_key = "opensky_{}_{}".format(airline_iata, dest_icao)
    entry     = cache.get(cache_key, {})

    if entry and (time.time() - entry.get("_ts", 0)) < CACHE_TTL:
        return entry

    result = {
        "aircraft_type": "",
        "source": "opensky",
        "_ts": time.time(),
    }  # type: dict

    try:
        end_ts   = int(time.time())
        start_ts = end_ts - 7 * 86400
        url      = (
            "{}/flights/departure?airport={}&begin={}&end={}".format(
                OPENSKY, EWR_ICAO, start_ts, end_ts
            )
        )
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            cache[cache_key] = result
            _save_cache(cache)
            return result

        flights      = r.json()
        dest_flights = [
            f for f in flights
            if f.get("estArrivalAirport", "") == dest_icao
        ]

        if not dest_flights:
            cache[cache_key] = result
            _save_cache(cache)
            return result

        type_counts = {}  # type: dict
        checked     = set()

        for flight in dest_flights[:20]:
            icao24 = flight.get("icao24", "")
            if icao24 and icao24 not in checked:
                checked.add(icao24)
                ac_type = _opensky_aircraft_type(icao24)
                if ac_type:
                    type_counts[ac_type] = type_counts.get(ac_type, 0) + 1
                time.sleep(0.15)

        if type_counts:
            best = max(type_counts, key=type_counts.get)
            result["aircraft_type"] = best
            result["all_types"]     = type_counts

    except Exception:
        pass

    cache[cache_key] = result
    _save_cache(cache)
    return result


# =========================
# IATA → ICAO
# =========================
def iata_to_icao(iata: str) -> str:
    _KNOWN = {
        "LHR": "EGLL", "LGW": "EGKK", "MAN": "EGCC", "EDI": "EGPH",
        "DUB": "EIDW", "SNN": "EINN", "CDG": "LFPG", "ORY": "LFPO",
        "AMS": "EHAM", "FRA": "EDDF", "MUC": "EDDM", "ZRH": "LSZH",
        "VIE": "LOWW", "FCO": "LIRF", "MXP": "LIMC", "BCN": "LEBL",
        "MAD": "LEMD", "LIS": "LPPT", "ATH": "LGAV", "IST": "LTFM",
        "CPH": "EKCH", "ARN": "ESSA", "HEL": "EFHK", "OSL": "ENGM",
        "BRU": "EBBR", "WAW": "EPWA", "PRG": "LKPR", "BUD": "LHBP",
        "DXB": "OMDB", "AUH": "OMAA", "DOH": "OTHH", "TLV": "LLBG",
        "CAI": "HECA", "ADD": "HAAB", "CMN": "GMMN", "NBO": "HKJK",
        "SIN": "WSSS", "HKG": "VHHH", "NRT": "RJAA", "HND": "RJTT",
        "ICN": "RKSI", "PEK": "ZBAA", "PVG": "ZSPD", "BKK": "VTBS",
        "KUL": "WMKK", "SYD": "YSSY", "MEL": "YMML", "AKL": "NZAA",
        "DEL": "VIDP", "BOM": "VABB", "CMB": "VCBI", "DAC": "VGHS",
        "NAS": "MYNN", "MBJ": "MKJS", "SJU": "TJSJ", "BGI": "TBPB",
        "POS": "TTPP", "GCM": "MWCR", "ANU": "TAPA", "BQN": "TJBQ",
        "YYZ": "CYYZ", "YUL": "CYUL", "YVR": "CYVR", "YYC": "CYYC",
        "YOW": "CYOW", "YHZ": "CYHZ",
        "MEX": "MMMX", "CUN": "MMUN", "GDL": "MMGL", "MTY": "MMMY",
        "BOG": "SKBO", "GRU": "SBGR", "EZE": "SAEZ", "SCL": "SCEL",
        "LIM": "SPJC", "UIO": "SEQM", "PTY": "MPTO", "KEF": "BIKF",
    }  # type: Dict[str, str]
    if iata in _KNOWN:
        return _KNOWN[iata]
    return "K{}".format(iata) if len(iata) == 3 else iata


# =========================
# PUBLIC API
# =========================
def get_route_aircraft(
    dest_iata: str,
    airline_iata: str = "",
    dest_lat: Optional[float] = None,
    dest_lon: Optional[float] = None,
) -> dict:
    """
    Returns aircraft info dict for EWR → dest_iata.
    Priority: static route DB → destination DB → OpenSky → distance fallback.
    """
    # 1. Static route database
    static_key = (airline_iata.upper(), dest_iata.upper())
    if static_key in _ROUTE_AIRCRAFT:
        return {
            "aircraft_type": _ROUTE_AIRCRAFT[static_key],
            "confidence":    "high",
            "source":        "route_database",
        }

    # 2. Destination-only fallback
    if dest_iata.upper() in _DEST_AIRCRAFT:
        return {
            "aircraft_type": _DEST_AIRCRAFT[dest_iata.upper()],
            "confidence":    "medium",
            "source":        "destination_database",
        }

    # 3. OpenSky live lookup
    dest_icao = iata_to_icao(dest_iata)
    opensky   = _opensky_route_lookup(dest_icao, airline_iata)
    ac_type   = opensky.get("aircraft_type", "")
    if ac_type:
        return {
            "aircraft_type": ac_type,
            "confidence":    "medium",
            "source":        "OpenSky",
            "all_types":     opensky.get("all_types", {}),
        }

    # 4. Distance-based fallback
    dist_km = None  # type: Optional[float]
    if dest_lat is not None and dest_lon is not None:
        dist_km = haversine_km(EWR_LAT, EWR_LON, dest_lat, dest_lon)

    return {
        "aircraft_type": (
            distance_based_aircraft(dist_km)
            if dist_km is not None
            else "Unknown"
        ),
        "confidence":  "low",
        "source":      "distance_estimate",
        "distance_km": dist_km,
    }
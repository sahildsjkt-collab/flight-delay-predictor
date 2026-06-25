"""
airport_stats.py
Per-airport departure delay rates sourced from BTS/OAG data.
Used as destination-specific priors when a destination isn't
in the EWR training data.
"""
import json
import os
import time
import requests
import pandas as pd
from io import StringIO

CACHE_FILE = "airport_stats_cache.json"
CACHE_TTL  = 30 * 86400

_AIRPORT_DELAY_RATES: dict = {
    # ── US Major Hubs ─────────────────────────────────────────────
    "EWR": 0.272, "ORD": 0.265, "LGA": 0.258, "JFK": 0.240,
    "SFO": 0.236, "BOS": 0.223, "ATL": 0.215, "LAX": 0.213,
    "DFW": 0.208, "IAH": 0.207, "MIA": 0.204, "DEN": 0.201,
    "SEA": 0.198, "MCO": 0.196, "CLT": 0.194, "DTW": 0.190,
    "PHX": 0.186, "MSP": 0.185, "LAS": 0.184, "PHL": 0.231,
    "IAD": 0.228, "DCA": 0.224, "MDW": 0.210, "FLL": 0.193,
    "TPA": 0.181, "PBI": 0.178, "SLC": 0.172, "PDX": 0.170,
    "SAN": 0.165, "STL": 0.162, "RDU": 0.168, "AUS": 0.175,
    "MSY": 0.187, "CHS": 0.160, "SAT": 0.163, "MKE": 0.158,
    "BUF": 0.175, "PIT": 0.171, "CMH": 0.165, "IND": 0.162,
    "OMA": 0.155, "BNA": 0.173, "JAX": 0.166, "RSW": 0.172,
    "HNL": 0.142, "OGG": 0.138, "KOA": 0.135,
    # ── US Secondary ──────────────────────────────────────────────
    "ABQ": 0.152, "ALB": 0.168, "SYR": 0.172, "ROC": 0.170,
    "BTV": 0.175, "PWM": 0.172, "ORF": 0.165, "RIC": 0.163,
    "SJU": 0.189, "BQN": 0.178, "STT": 0.181, "STX": 0.175,
    "NAS": 0.155, "MBJ": 0.162, "GCM": 0.148, "CUN": 0.171,
    "PVR": 0.165, "SJD": 0.158, "MEX": 0.224, "GDL": 0.192,
    "MTY": 0.188,
    # ── Canada ────────────────────────────────────────────────────
    "YYZ": 0.235, "YUL": 0.198, "YVR": 0.187, "YYC": 0.172,
    "YOW": 0.165, "YHZ": 0.170, "YWG": 0.162,
    # ── UK / Ireland ──────────────────────────────────────────────
    "LHR": 0.268, "LGW": 0.232, "MAN": 0.218, "EDI": 0.195,
    "GLA": 0.188, "BHX": 0.201, "BRS": 0.192, "NCL": 0.185,
    "DUB": 0.221, "SNN": 0.168, "ORK": 0.175,
    # ── Western Europe ────────────────────────────────────────────
    "CDG": 0.258, "ORY": 0.242, "AMS": 0.231, "FRA": 0.245,
    "MUC": 0.198, "ZRH": 0.188, "VIE": 0.195, "BCN": 0.228,
    "MAD": 0.218, "LIS": 0.205, "FCO": 0.235, "MXP": 0.221,
    "BRU": 0.212, "CPH": 0.192, "ARN": 0.188, "OSL": 0.185,
    "HEL": 0.178, "ATH": 0.225, "LCA": 0.195, "OPO": 0.198,
    # ── Eastern Europe ────────────────────────────────────────────
    "WAW": 0.202, "PRG": 0.195, "BUD": 0.198, "OTP": 0.208,
    "SOF": 0.212, "BEG": 0.205, "IST": 0.231, "SAW": 0.218,
    # ── Middle East ───────────────────────────────────────────────
    "DXB": 0.178, "AUH": 0.165, "DOH": 0.162, "TLV": 0.185,
    "CAI": 0.248, "AMM": 0.198, "BEY": 0.221, "KWI": 0.192,
    "BAH": 0.178, "MCT": 0.168, "RUH": 0.195, "JED": 0.202,
    # ── Africa ────────────────────────────────────────────────────
    "ADD": 0.215, "JNB": 0.235, "CPT": 0.221, "NBO": 0.228,
    "CMN": 0.218, "LOS": 0.285, "ABV": 0.271, "ACC": 0.248,
    "DKR": 0.231, "ALG": 0.238,
    # ── South Asia ────────────────────────────────────────────────
    "DEL": 0.285, "BOM": 0.271, "BLR": 0.258, "MAA": 0.252,
    "HYD": 0.245, "CCU": 0.261, "CMB": 0.195, "DAC": 0.248,
    "KHI": 0.255, "LHE": 0.248, "ISB": 0.238, "KTM": 0.225,
    # ── East Asia ─────────────────────────────────────────────────
    "NRT": 0.152, "HND": 0.148, "KIX": 0.155, "ICN": 0.158,
    "GMP": 0.162, "PEK": 0.318, "PKX": 0.298, "PVG": 0.285,
    "SHA": 0.278, "CAN": 0.271, "SZX": 0.265, "CTU": 0.268,
    "HKG": 0.175,
    # ── Southeast Asia ────────────────────────────────────────────
    "SIN": 0.142, "KUL": 0.165, "BKK": 0.185, "DMK": 0.198,
    "CGK": 0.258, "SUB": 0.248, "MNL": 0.271, "SGN": 0.225,
    "HAN": 0.218, "RGN": 0.208, "PNH": 0.195,
    # ── Oceania ───────────────────────────────────────────────────
    "SYD": 0.185, "MEL": 0.192, "BNE": 0.178, "PER": 0.168,
    "AKL": 0.172, "CHC": 0.165, "NAN": 0.155, "PPT": 0.158,
    # ── Caribbean / LATAM ─────────────────────────────────────────
    "SJO": 0.185, "PTY": 0.198, "BOG": 0.231, "MDE": 0.218,
    "CLO": 0.225, "GYE": 0.208, "UIO": 0.215, "LIM": 0.221,
    "GRU": 0.248, "CGH": 0.235, "GIG": 0.241, "SDU": 0.228,
    "BSB": 0.218, "SSA": 0.225, "FOR": 0.221, "REC": 0.218,
    "EZE": 0.238, "AEP": 0.231, "SCL": 0.208, "MVD": 0.215,
    "ASU": 0.221, "LPB": 0.228, "CCS": 0.241, "HAV": 0.245,
    "SDQ": 0.205, "POP": 0.198, "BGI": 0.168, "POS": 0.175,
    "ANU": 0.162, "SXM": 0.168, "GND": 0.162,
    # ── Iceland ───────────────────────────────────────────────────
    "KEF": 0.178,
}

_COUNTRY_RATES: dict = {
    "US": 0.220, "CA": 0.205, "MX": 0.210,
    "GB": 0.238, "IE": 0.210, "FR": 0.250, "DE": 0.228,
    "NL": 0.225, "BE": 0.215, "CH": 0.192, "AT": 0.198,
    "ES": 0.222, "PT": 0.208, "IT": 0.232, "GR": 0.225,
    "DK": 0.195, "SE": 0.190, "NO": 0.188, "FI": 0.182,
    "PL": 0.205, "CZ": 0.198, "HU": 0.201, "RO": 0.210,
    "TR": 0.228, "IL": 0.188, "AE": 0.172, "QA": 0.162,
    "SA": 0.198, "KW": 0.192, "BH": 0.180, "OM": 0.170,
    "EG": 0.248, "MA": 0.220, "NG": 0.280, "GH": 0.248,
    "KE": 0.230, "ET": 0.218, "ZA": 0.235, "SN": 0.232,
    "IN": 0.272, "PK": 0.252, "BD": 0.248, "LK": 0.198,
    "CN": 0.290, "JP": 0.152, "KR": 0.160, "HK": 0.178,
    "SG": 0.142, "MY": 0.168, "TH": 0.190, "ID": 0.255,
    "PH": 0.268, "VN": 0.222, "AU": 0.188, "NZ": 0.172,
    "BR": 0.238, "AR": 0.235, "CL": 0.210, "CO": 0.228,
    "PE": 0.222, "EC": 0.212, "VE": 0.241, "PA": 0.200,
    "CR": 0.188, "CU": 0.245, "DO": 0.205, "JM": 0.165,
    "TT": 0.178, "BB": 0.168,
}

_GLOBAL_FALLBACK = 0.224


def _load_cache() -> dict:
    if not os.path.exists(CACHE_FILE):
        return {}
    try:
        with open(CACHE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_cache(data: dict):
    data["_fetched_at"] = time.time()
    with open(CACHE_FILE, "w") as f:
        json.dump(data, f, indent=2)


def _cache_fresh(cache: dict) -> bool:
    return (time.time() - cache.get("_fetched_at", 0)) < CACHE_TTL


def _fetch_bts_airport_stats() -> dict:
    results = {}
    try:
        url = "https://www.transtats.bts.gov/OT_Delay/OT_DelayCause1.asp?pn=1"
        r   = requests.get(url, timeout=15)
        r.raise_for_status()
        tables = pd.read_html(StringIO(r.text))
        for t in tables:
            cols_lower = [str(c).lower() for c in t.columns]
            has_airport = any("airport" in c for c in cols_lower)
            has_ot      = any("on-time" in c or "on time" in c for c in cols_lower)
            if not (has_airport and has_ot):
                continue
            airport_idx = next(i for i, c in enumerate(cols_lower) if "airport" in c)
            ot_idx      = next(i for i, c in enumerate(cols_lower)
                               if "on-time" in c or "on time" in c)
            for _, row in t.iterrows():
                code = str(row[t.columns[airport_idx]]).strip()
                if not (2 <= len(code) <= 4):
                    continue
                try:
                    ot_pct = float(str(row[t.columns[ot_idx]]).replace("%", "").strip())
                    results[code] = round(1.0 - ot_pct / 100.0, 4)
                except (ValueError, TypeError):
                    pass
        if results:
            print(f"    ✅ BTS airport stats fetched — {len(results)} airports")
    except Exception as e:
        print(f"    ⚠  BTS airport fetch failed: {e} — using static table")
    return results


def load_airport_stats(airports_df: pd.DataFrame = None) -> dict:
    cache = _load_cache()
    if _cache_fresh(cache) and len(cache) > 50:
        print(f"✅ Airport stats loaded from cache ({len(cache)-1} airports)")
        return cache

    print("🔄 Building airport delay stats...")

    bts_live = _fetch_bts_airport_stats()
    stats    = dict(_AIRPORT_DELAY_RATES)

    for code, rate in bts_live.items():
        if 0.02 < rate < 0.80:
            stats[code] = rate

    if airports_df is not None and not airports_df.empty:
        for _, row in airports_df.iterrows():
            iata    = str(row.get("iata_code", "")).strip()
            country = str(row.get("iso_country", "")).strip()
            if len(iata) == 3 and iata not in stats:
                stats[iata] = _COUNTRY_RATES.get(country, _GLOBAL_FALLBACK)

    _save_cache(stats)
    print(f"✅ Airport stats built — {len(stats)} airports")
    return stats


def get_airport_delay_rate(
    iata: str,
    airport_stats: dict,
    iso_country: str = None,
) -> tuple:
    iata = iata.upper()

    if iata in airport_stats:
        rate   = airport_stats[iata]
        source = "airport_database" if iata in _AIRPORT_DELAY_RATES else "country_prior"
        return rate, source

    if iso_country:
        country = iso_country.upper().replace("US-", "")[:2]
        if country in _COUNTRY_RATES:
            return _COUNTRY_RATES[country], "country_prior"

    return _GLOBAL_FALLBACK, "global_fallback"
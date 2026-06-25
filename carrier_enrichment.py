"""
carrier_enrichment.py
Fetches BTS carrier on-time statistics for ALL carriers operating US routes,
including foreign flag carriers. Caches to carrier_stats_cache.json.
"""
import json
import os
import time
import requests
import pandas as pd
from io import StringIO

CACHE_FILE = "carrier_stats_cache.json"
CACHE_TTL  = 30 * 86400

BTS_NAME_URL = "https://www.transtats.bts.gov/Download_Lookup.asp?Lookup=L_UNIQUE_CARRIERS"
BTS_OT_URL   = "https://www.transtats.bts.gov/OT_Delay/OT_DelayCause1.asp?pn=1"

# ─────────────────────────────────────────────────────────────────────────────
# CACHE
# ─────────────────────────────────────────────────────────────────────────────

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

# ─────────────────────────────────────────────────────────────────────────────
# BTS CARRIER NAMES
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_carrier_names() -> dict:
    try:
        r = requests.get(BTS_NAME_URL, timeout=10)
        r.raise_for_status()
        lines = r.text.splitlines()
        start = 0
        for i, line in enumerate(lines):
            stripped = line.strip().strip('"')
            if "Code" in stripped or "Description" in stripped:
                start = i
                break
        clean_csv = "\n".join(lines[start:])
        df = pd.read_csv(
            StringIO(clean_csv),
            on_bad_lines="skip",
            quotechar='"',
            encoding="utf-8",
        )
        df.columns = df.columns.str.strip().str.replace('"', '')
        code_col = next((c for c in df.columns if "code" in c.lower()), None)
        desc_col = next((c for c in df.columns
                         if "desc" in c.lower() or "name" in c.lower()), None)
        if code_col and desc_col:
            result = {}
            for _, row in df.iterrows():
                code = str(row[code_col]).strip().strip('"')
                name = str(row[desc_col]).strip().strip('"')
                if 1 < len(code) <= 3 and name and name != "nan":
                    result[code] = name
            print(f"    ✅ BTS carrier names fetched — {len(result)} entries")
            return result
    except Exception as e:
        print(f"    ⚠  BTS carrier name lookup failed: {e}")
    return {}

# ─────────────────────────────────────────────────────────────────────────────
# BTS ON-TIME STATS
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_bts_ontime() -> dict:
    results = {}
    try:
        try:
            tables = pd.read_html(BTS_OT_URL, flavor="html5lib")
        except Exception:
            r = requests.get(BTS_OT_URL, timeout=15)
            r.raise_for_status()
            tables = pd.read_html(StringIO(r.text))

        for t in tables:
            cols_lower = [str(c).lower() for c in t.columns]
            has_carrier = any("carrier" in c for c in cols_lower)
            has_ot      = any("on-time" in c or "on time" in c for c in cols_lower)
            if not (has_carrier and has_ot):
                continue
            carrier_idx = next(i for i, c in enumerate(cols_lower) if "carrier" in c)
            ot_idx      = next(i for i, c in enumerate(cols_lower)
                               if "on-time" in c or "on time" in c)
            carrier_col = t.columns[carrier_idx]
            ot_col      = t.columns[ot_idx]
            for _, row in t.iterrows():
                code = str(row[carrier_col]).strip()
                if not (1 < len(code) <= 3):
                    continue
                try:
                    ot_pct = float(str(row[ot_col]).replace("%", "").strip())
                    results[code] = {
                        "delay_rate":  round(1.0 - ot_pct / 100.0, 4),
                        "on_time_pct": round(ot_pct, 2),
                        "source":      "BTS",
                    }
                except (ValueError, TypeError):
                    pass
        if results:
            print(f"    ✅ BTS on-time stats fetched — {len(results)} carriers")
    except Exception as e:
        print(f"    ⚠  BTS on-time table scrape failed: {e}")
    return results

# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY SETS  (used for delay rate priors)
# ─────────────────────────────────────────────────────────────────────────────

_US_MAJOR = {
    "AA","DL","UA","WN","AS","B6","NK","F9","G4","SY","HA","VX","3K",
}
_US_REGIONAL = {
    "OO","YX","MQ","OH","9E","YV","CP","ZW","C5","PT","KS","3M","9X",
}
_EU_FLAG = {
    "BA","LH","AF","KL","IB","AZ","SK","AY","OS","LO","TP","SN","EI",
    "FR","U2","VY","W6","LX","DE","EW","BT","RO","FB","JP","JU","A3",
    "OA","FI","TF","DY","D8","VT","HV","HY",
}
_MIDDLE_EAST = {
    "EK","QR","EY","MS","TK","GF","SV","RJ","ME","WY","PC","XY","J9",
    "KU","OD","G9",
}
_AFRICA = {
    "ET","SA","AT","KQ","MS","RB","SW","TC","HM","WB","WT","4Z","TM",
    "HC","7T","2J","DT","FN",
}
_ASIA_PAC = {
    "CX","SQ","NH","JL","KE","OZ","CA","MU","CI","BR","TG","VN","MH",
    "GA","PR","NZ","QF","AI","IX","6E","SG","G8","UK","VB","PK","PX",
    "FJ","BI","MF","HO","SC","ZH","GS","8M","D7","TR","TZ","UO","HX",
    "OD","AK","QZ","XJ","FD","WE","PG","DD","SL","NX","IO","3U",
}
_LATAM = {
    "AM","LA","AR","AV","CM","G3","AD","JJ","H2","4M","P9","2Z","5Z",
    "UC","TA","BW","8J","XL","T0","A3",
}
_CANADIAN = {
    "AC","WS","TS","PD","F8","WJ","3H","ZX",
}

# ─────────────────────────────────────────────────────────────────────────────
# COMPREHENSIVE KNOWN NAMES  (covers all EWR-operating carriers + major globals)
# ─────────────────────────────────────────────────────────────────────────────

_KNOWN_NAMES: dict = {
    # ── US Majors ──────────────────────────────────────────────────────────
    "AA": "American Airlines",
    "DL": "Delta Air Lines",
    "UA": "United Airlines",
    "WN": "Southwest Airlines",
    "AS": "Alaska Airlines",
    "B6": "JetBlue Airways",
    "NK": "Spirit Airlines",
    "F9": "Frontier Airlines",
    "G4": "Allegiant Air",
    "HA": "Hawaiian Airlines",
    "SY": "Sun Country Airlines",
    "VX": "Virgin America",

    # ── US Regional ────────────────────────────────────────────────────────
    "OO": "SkyWest Airlines",
    "YX": "Republic Airways",
    "MQ": "Envoy Air",
    "OH": "PSA Airlines",
    "9E": "Endeavor Air",
    "YV": "Mesa Airlines",
    "CP": "Compass Airlines",
    "ZW": "Air Wisconsin",
    "C5": "CommutAir",
    "3M": "Silver Airways",

    # ── Canada ─────────────────────────────────────────────────────────────
    "AC": "Air Canada",
    "WS": "WestJet",
    "TS": "Air Transat",
    "PD": "Porter Airlines",
    "F8": "Flair Airlines",

    # ── UK / Ireland ───────────────────────────────────────────────────────
    "BA": "British Airways",
    "EI": "Aer Lingus",
    "VS": "Virgin Atlantic",
    "BE": "Flybe",
    "LS": "Jet2",
    "MT": "Thomas Cook Airlines",
    "BY": "TUI Airways",

    # ── Western Europe ─────────────────────────────────────────────────────
    "LH": "Lufthansa",
    "AF": "Air France",
    "KL": "KLM Royal Dutch Airlines",
    "IB": "Iberia",
    "AZ": "ITA Airways",
    "SK": "SAS Scandinavian Airlines",
    "AY": "Finnair",
    "OS": "Austrian Airlines",
    "LX": "Swiss International Air Lines",
    "SN": "Brussels Airlines",
    "TP": "TAP Air Portugal",
    "VY": "Vueling",
    "U2": "easyJet",
    "FR": "Ryanair",
    "W6": "Wizz Air",
    "DE": "Condor",
    "EW": "Eurowings",
    "HV": "Transavia",
    "DY": "Norwegian Air Shuttle",
    "D8": "Norwegian Air International",
    "FI": "Icelandair",
    "TF": "Primera Air",
    "N0": "Norse Atlantic Airways",
    "BT": "Air Baltic",
    "A3": "Aegean Airlines",
    "OA": "Olympic Air",

    # ── Eastern Europe ─────────────────────────────────────────────────────
    "LO": "LOT Polish Airlines",
    "RO": "TAROM",
    "OK": "Czech Airlines",
    "FB": "Bulgaria Air",
    "JP": "Adria Airways",
    "JU": "Air Serbia",
    "HY": "Uzbekistan Airways",

    # ── Middle East ────────────────────────────────────────────────────────
    "EK": "Emirates",
    "QR": "Qatar Airways",
    "EY": "Etihad Airways",
    "TK": "Turkish Airlines",
    "SV": "Saudia",
    "GF": "Gulf Air",
    "MS": "EgyptAir",
    "RJ": "Royal Jordanian",
    "ME": "Middle East Airlines",
    "WY": "Oman Air",
    "KU": "Kuwait Airways",
    "G9": "Air Arabia",
    "PC": "Pegasus Airlines",
    "XY": "flynas",

    # ── Africa ─────────────────────────────────────────────────────────────
    "ET": "Ethiopian Airlines",
    "SA": "South African Airways",
    "AT": "Royal Air Maroc",
    "KQ": "Kenya Airways",
    "RB": "Syrian Arab Airlines",
    "SW": "Air Namibia",
    "TC": "Air Tanzania",
    "DT": "TAAG Angola Airlines",
    "HM": "Air Seychelles",
    "4Z": "Airlink",
    "TM": "LAM Mozambique Airlines",

    # ── South Asia ─────────────────────────────────────────────────────────
    "AI": "Air India",
    "IX": "Air India Express",
    "6E": "IndiGo",
    "SG": "SpiceJet",
    "G8": "GoFirst",
    "UK": "Vistara",
    "PK": "Pakistan International Airlines",
    "UL": "SriLankan Airlines",
    "BG": "Biman Bangladesh Airlines",
    "RQ": "Kam Air",

    # ── East Asia ──────────────────────────────────────────────────────────
    "CX": "Cathay Pacific",
    "SQ": "Singapore Airlines",
    "NH": "All Nippon Airways",
    "JL": "Japan Airlines",
    "KE": "Korean Air",
    "OZ": "Asiana Airlines",
    "CA": "Air China",
    "MU": "China Eastern Airlines",
    "CI": "China Airlines",
    "BR": "EVA Air",
    "HO": "Juneyao Airlines",
    "SC": "Shandong Airlines",
    "ZH": "Shenzhen Airlines",
    "3U": "Sichuan Airlines",
    "MF": "Xiamen Airlines",
    "NX": "Air Macau",
    "OM": "MIAT Mongolian Airlines",

    # ── Southeast Asia ─────────────────────────────────────────────────────
    "TG": "Thai Airways",
    "VN": "Vietnam Airlines",
    "MH": "Malaysia Airlines",
    "GA": "Garuda Indonesia",
    "PR": "Philippine Airlines",
    "AK": "AirAsia",
    "D7": "AirAsia X",
    "QZ": "Indonesia AirAsia",
    "FD": "Thai AirAsia",
    "TR": "Scoot",
    "SL": "Thai Lion Air",
    "TZ": "Scoot (old)",
    "OD": "Malindo Air",
    "VB": "VivaAerobus",
    "PX": "Air Niugini",
    "UO": "Hong Kong Express",

    # ── Oceania ────────────────────────────────────────────────────────────
    "QF": "Qantas",
    "NZ": "Air New Zealand",
    "VA": "Virgin Australia",
    "FJ": "Fiji Airways",

    # ── Caribbean / Central America ────────────────────────────────────────
    "BW": "Caribbean Airlines",
    "CM": "Copa Airlines",
    "AV": "Avianca",
    "AG": "Aruba Airlines",
    "8J": "Eco Jet",
    "TA": "TACA Airlines",

    # ── Latin America ──────────────────────────────────────────────────────
    "AM": "Aeromexico",
    "LA": "LATAM Airlines",
    "AR": "Aerolíneas Argentinas",
    "G3": "Gol Transportes Aéreos",
    "AD": "Azul Brazilian Airlines",
    "JJ": "LATAM Brasil",
    "H2": "Sky Airline",
    "4M": "LATAM Argentina",
    "XL": "LATAM Ecuador",
    "UC": "LAN Cargo",
    "P9": "Peruvian Airlines",

    # ── Cargo (sometimes displayed) ────────────────────────────────────────
    "FX": "FedEx Express",
    "5X": "UPS Airlines",
    "PO": "Polar Air Cargo",
    "CV": "Cargolux",
}

# ─────────────────────────────────────────────────────────────────────────────
# CATEGORY PRIOR
# ─────────────────────────────────────────────────────────────────────────────

def _carrier_type_prior(iata: str, global_rate: float) -> dict:
    if iata in _US_MAJOR:
        rate = global_rate * 1.05
    elif iata in _US_REGIONAL:
        rate = global_rate * 0.95
    elif iata in _EU_FLAG:
        rate = global_rate * 0.85
    elif iata in _MIDDLE_EAST:
        rate = global_rate * 0.75
    elif iata in _AFRICA:
        rate = global_rate * 1.10
    elif iata in _ASIA_PAC:
        rate = global_rate * 0.80
    elif iata in _LATAM:
        rate = global_rate * 1.10
    elif iata in _CANADIAN:
        rate = global_rate * 1.00
    else:
        rate = global_rate

    return {
        "delay_rate":  round(min(max(rate, 0.05), 0.60), 4),
        "on_time_pct": round((1 - rate) * 100, 2),
        "source":      "category_prior",
    }

# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def load_carrier_enrichment(global_delay_rate: float = 0.22) -> dict:
    cache = _load_cache()

    if _cache_fresh(cache) and len(cache) > 10:
        print(f"✅ Carrier enrichment loaded from cache ({len(cache)-1} carriers)")
        return cache

    print("🔄 Refreshing carrier enrichment data...")

    names    = _fetch_carrier_names()
    bts_data = _fetch_bts_ontime()

    # Always supplement with static names so UI never shows raw codes
    for code, name in _KNOWN_NAMES.items():
        if code not in names:
            names[code] = name

    enriched = {}

    all_codes = set(names.keys()) | set(bts_data.keys()) | set(_KNOWN_NAMES.keys())
    for code in all_codes:
        entry = bts_data.get(code, _carrier_type_prior(code, global_delay_rate))
        entry["name"] = names.get(code, _KNOWN_NAMES.get(code, code))
        enriched[code] = entry

    # Sweep all category sets to make sure nothing is missed
    for cat_set in [_US_MAJOR, _US_REGIONAL, _EU_FLAG, _MIDDLE_EAST,
                    _AFRICA, _ASIA_PAC, _LATAM, _CANADIAN]:
        for code in cat_set:
            if code not in enriched:
                entry = _carrier_type_prior(code, global_delay_rate)
                entry["name"] = _KNOWN_NAMES.get(code, code)
                enriched[code] = entry

    _save_cache(enriched)
    print(f"✅ Carrier enrichment built — {len(enriched)} carriers")
    return enriched


def get_carrier_stats(
    iata: str,
    enrichment: dict,
    global_delay_rate: float = 0.22,
) -> dict:
    if iata in enrichment:
        return enrichment[iata]
    prior = _carrier_type_prior(iata, global_delay_rate)
    prior["name"] = _KNOWN_NAMES.get(iata, iata)
    return prior
# live_weather.py  ── FIXED: real Open-Meteo API (free, no key needed)
#                           uses both lat AND lon, graceful fallback
import requests

_FALLBACK = {
    "temp": 15.0,
    "wind": 10.0,
    "precip": 0.0,
    "visibility": 10000.0,
    "severity": 7.0,
}

def get_weather_for_airport(lat: float, lon: float) -> dict:
    """
    Fetches current conditions from Open-Meteo.
    Falls back to sensible defaults on any network / parse error.
    """
    try:
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,wind_speed_10m,precipitation,visibility"
            "&wind_speed_unit=ms"       # metres per second → consistent with severity calc
            "&timezone=auto"
        )
        resp = requests.get(url, timeout=6)
        resp.raise_for_status()
        current = resp.json()["current"]

        temp       = float(current.get("temperature_2m",  15.0))
        wind       = float(current.get("wind_speed_10m",  10.0))
        precip     = float(current.get("precipitation",    0.0))
        visibility = float(current.get("visibility",   10000.0))

        # severity: weighted combination (same formula as original, now with real data)
        severity = (wind * 0.7) + (precip * 80) + ((30000 - min(visibility, 30000)) / 10000)

        return {
            "temp":       round(temp, 2),
            "wind":       round(wind, 2),
            "precip":     round(precip, 3),
            "visibility": round(visibility, 2),
            "severity":   round(max(0.0, severity), 2),
        }

    except Exception as exc:
        print(f"⚠️  Weather fetch failed ({lat}, {lon}): {exc} — using fallback")
        return _FALLBACK.copy()
import pandas as pd

# Load CSV once
_airports_df = pd.read_csv("airports (2).csv")

# Clean column names
_airports_df.columns = [c.strip() for c in _airports_df.columns]

def get_airport_coords(iata_code: str):
    """
    Returns airport lat/lon/name safely.
    NEVER crashes — always returns fallback.
    """

    iata_code = str(iata_code).upper().strip()

    # Primary match (correct column from your CSV)
    match = _airports_df[_airports_df["iata_code"] == iata_code]

    # fallback 1
    if match.empty:
        match = _airports_df[_airports_df["ident"] == iata_code]

    # fallback 2 (last resort safety)
    if match.empty:
        return {
            "lat": 40.6413,   # JFK fallback
            "lon": -73.7781,
            "name": "UNKNOWN AIRPORT (FALLBACK)"
        }

    row = match.iloc[0]

    return {
        "lat": float(row["latitude_deg"]),
        "lon": float(row["longitude_deg"]),
        "name": str(row["name"])
    }
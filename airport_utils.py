
import pandas as pd

AIRPORTS_FILE = "airports (2).csv"

_airports_df = pd.read_csv(AIRPORTS_FILE)


def get_airport(iata):
    """
    Clean airport lookup from dataset (NO hardcoding)
    """
    row = _airports_df[_airports_df["iata_code"] == iata]

    if row.empty:
        return {
            "name": iata,
            "lat": 0,
            "lon": 0
        }

    return {
        "name": row.iloc[0]["name"],
        "lat": row.iloc[0]["latitude_deg"],
        "lon": row.iloc[0]["longitude_deg"]
    }
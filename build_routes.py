import pandas as pd
import joblib

files = [
    "Detailed_Statistics_Departures.csv",
    "Detailed_Statistics_Departures(1).csv",
    "Detailed_Statistics_Departures(2).csv",
    "Detailed_Statistics_Departures(3).csv",
    "Detailed_Statistics_Departures(4).csv"
]

df = pd.concat([pd.read_csv(f) for f in files])

route_map = {}

for _,r in df.iterrows():
    key = str(r["Carrier Code"]) + str(r["Flight Number"])
    route_map[key] = {
        "origin":"EWR",
        "destination":r["Destination Airport"]
    }

joblib.dump(route_map,"route_map.pkl")
print("✅ routes built")
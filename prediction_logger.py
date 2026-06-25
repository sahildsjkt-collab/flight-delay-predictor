# prediction_logger.py  ── FIXED: consistent field names, header guard
import os
import pandas as pd
from datetime import datetime

LOG_FILE = "live_predictions.csv"

def log_prediction(input_data: dict, result: dict, weather: dict) -> None:
    row = {
        "timestamp":   datetime.now().isoformat(),
        "airline":     input_data.get("airline"),
        "destination": input_data.get("destination"),
        "date":        input_data.get("date"),
        "time":        input_data.get("time"),

        # result keys normalised (service.py uses risk_score; keep both)
        "probability":        result.get("probability"),
        "risk_score":         result.get("risk_score") or result.get("final_risk"),
        "label":              result.get("label")  or result.get("risk"),

        # weather
        "weather_severity": weather.get("severity"),
        "temp":             weather.get("temp"),
        "wind":             weather.get("wind"),
        "precip":           weather.get("precip"),
        "visibility":       weather.get("visibility"),

        # placeholder: fill in later for live evaluation
        "actual_delay": None,
    }

    df         = pd.DataFrame([row])
    file_exists = os.path.isfile(LOG_FILE)
    df.to_csv(LOG_FILE, mode="a", header=not file_exists, index=False)

    print(f"✔ Prediction logged → {LOG_FILE}")
from flask import Flask, render_template, request
import joblib
import pandas as pd
from live_weather import get_weather

app = Flask(__name__)

model = joblib.load("model.pkl")
airline_risk = joblib.load("airline_risk.pkl")
dest_freq = joblib.load("dest_freq.pkl")
route_map = joblib.load("route_map.pkl")


def predict(airline, dest, time):

    h, m = map(int, time.split(":"))
    dep_minutes = h * 60 + m

    X = pd.DataFrame([{
        "dep_minutes": dep_minutes,
        "airline_risk": airline_risk.get(airline, 1.0),
        "DEST_RISK": dest_freq.get(dest, 1),
        "Scheduled elapsed time (Minutes)": 120,
        "Taxi-Out time (Minutes)": 15
    }])

    prob = model.predict_proba(X)[0][1]

    if prob > 0.55:
        pred = "DELAYED"
    elif prob > 0.35:
        pred = "POSSIBLE DELAY"
    else:
        pred = "ON TIME"

    return {
        "airline": airline,
        "destination": dest,
        "probability": float(prob),
        "prediction": pred,
        "origin_weather": get_weather("EWR"),
        "destination_weather": get_weather(dest)
    }


@app.route("/", methods=["GET", "POST"])
def home():

    result = None

    if request.method == "POST":

        flight = request.form.get("flight")
        airline = request.form.get("airline")
        dest = request.form.get("destination")
        time = request.form.get("time")

        if flight:
            flight = flight.upper()
            airline = flight[:2]

            if flight in route_map:
                dest = route_map[flight]["destination"]

        result = predict(airline, dest, time)

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
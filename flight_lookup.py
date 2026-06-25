import joblib

route_map = joblib.load("route_map.pkl")

def lookup(flight):
    flight = flight.upper().replace(" ","")
    return route_map.get(flight, None)
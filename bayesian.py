# bayesian.py  ── FIXED: wired into stats.pkl, proper smoothing
import joblib

# k controls how strongly we pull toward the global rate.
# Higher k → slower to deviate from the prior (safe for rare carriers/routes).
_K = 500

def bayesian_probability(delay_count: float, total: int, global_rate: float) -> float:
    """Bayesian shrinkage toward the global delay rate."""
    return (delay_count + _K * global_rate) / (total + _K)


def airline_probability(airline: str, stats: dict) -> float:
    global_rate = stats.get("global_air_rate", 0.18)
    rate  = stats["air_rate"].get(airline)
    total = stats["air_total"].get(airline, 0)

    if rate is None or total == 0:
        return global_rate

    delay_count = rate * total
    return bayesian_probability(delay_count, total, global_rate)


def destination_probability(destination: str, stats: dict) -> float:
    global_rate = stats.get("global_dest_rate", 0.18)
    rate  = stats["dest_rate"].get(destination)
    total = stats["dest_total"].get(destination, 0)

    if rate is None or total == 0:
        return global_rate

    delay_count = rate * total
    return bayesian_probability(delay_count, total, global_rate)


def combined_probability(airline: str, destination: str, stats: dict) -> float:
    """Blend airline and destination bayesian estimates equally."""
    air_p  = airline_probability(airline, stats)
    dest_p = destination_probability(destination, stats)
    return 0.5 * air_p + 0.5 * dest_p


# Convenience: load stats once if called standalone
if __name__ == "__main__":
    stats = joblib.load("stats.pkl")
    print("UA :", airline_probability("UA", stats))
    print("LAX:", destination_probability("LAX", stats))
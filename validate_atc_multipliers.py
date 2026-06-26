import pandas as pd
import numpy as np

files = [
    "Detailed_Statistics_Departures.csv",
    "Detailed_Statistics_Departures(1).csv",
    "Detailed_Statistics_Departures(2).csv",
    "Detailed_Statistics_Departures(3).csv",
    "Detailed_Statistics_Departures(4).csv",
]

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df.columns = df.columns.str.strip()

df["delay"]     = pd.to_numeric(df["Departure delay (Minutes)"], errors="coerce")
df["nas_delay"] = pd.to_numeric(df["Delay National Aviation System (Minutes)"], errors="coerce").fillna(0)
df["delayed"]   = (df["delay"] > 15).astype(int)
df = df.dropna(subset=["delay"])

# Baseline — flights with no meaningful NAS delay
normal = df[df["nas_delay"] < 5]

# Proxy tiers for ground stop severity
mild    = df[(df["nas_delay"] >= 15) & (df["nas_delay"] < 30)]
moderate= df[(df["nas_delay"] >= 30) & (df["nas_delay"] < 60)]
severe  = df[df["nas_delay"] >= 60]

baseline_rate = normal["delayed"].mean()

print("\n📊 NAS DELAY VALIDATION — EWR 2025")
print("=" * 55)
print(f"Total flights          : {len(df):,}")
print(f"Baseline delay rate    : {baseline_rate:.1%}  ({len(normal):,} flights, NAS < 5 min)")
print()
print(f"{'NAS Tier':<30} {'Flights':>8} {'Delay Rate':>12} {'Multiplier':>12}")
print("─" * 65)

for label, subset in [
    ("Mild NAS (15–29 min)",   mild),
    ("Moderate NAS (30–59 min)", moderate),
    ("Severe NAS (60+ min)",   severe),
]:
    if len(subset) == 0:
        print(f"{label:<30} {'0':>8} {'N/A':>12} {'N/A':>12}")
        continue
    rate       = subset["delayed"].mean()
    multiplier = rate / baseline_rate if baseline_rate > 0 else 1.0
    print(f"{label:<30} {len(subset):>8,} {rate:>11.1%} {multiplier:>11.2f}x")

print()
print("These multipliers are what atc_status.py should use.")
print("Current values in code vs data-derived:")
print()

# Current hardcoded values
current = {
    "Mild NAS (15–29 min)":     1.3,
    "Moderate NAS (30–59 min)": 1.6,
    "Severe NAS (60+ min)":     2.0,
}
for label, val in current.items():
    print(f"  {label:<30} coded={val:.1f}x")
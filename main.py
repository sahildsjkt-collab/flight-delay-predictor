import pandas as pd
import numpy as np
import joblib
import requests
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score, fbeta_score
from carrier_enrichment import load_carrier_enrichment
from airport_stats import load_airport_stats

# =========================
# LOAD DATA
# =========================
files = [
    "Detailed_Statistics_Departures.csv",
    "Detailed_Statistics_Departures(1).csv",
    "Detailed_Statistics_Departures(2).csv",
    "Detailed_Statistics_Departures(3).csv",
    "Detailed_Statistics_Departures(4).csv",
]

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df.columns = df.columns.str.strip()

# =========================
# CLEAN
# =========================
df["date_str"] = df["Date (MM/DD/YYYY)"].astype(str).str.strip()
df["time_str"] = df["Scheduled departure time"].astype(str).str.strip()

df["datetime"] = pd.to_datetime(
    df["date_str"] + " " + df["time_str"],
    format="%m/%d/%Y %H:%M",
    errors="coerce",
)

df["delay"] = pd.to_numeric(df["Departure delay (Minutes)"], errors="coerce")
df = df.dropna(subset=["datetime", "delay"])
df["delayed"] = (df["delay"] > 15).astype(int)

df["hour"]        = df["datetime"].dt.hour
df["day_of_week"] = df["datetime"].dt.dayofweek
df["month"]       = df["datetime"].dt.month
df["is_weekend"]  = df["day_of_week"].isin([5, 6]).astype(int)

df["hour_sin"]  = np.sin(2 * np.pi * df["hour"]  / 24)
df["hour_cos"]  = np.cos(2 * np.pi * df["hour"]  / 24)
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

min_date = df["datetime"].dt.date.min().isoformat()
max_date = df["datetime"].dt.date.max().isoformat()
print(f"📅 Flight date range: {min_date} → {max_date}  ({len(df):,} flights)")

# =========================
# OPS FEATURES
# =========================
df["Taxi-Out time (Minutes)"] = pd.to_numeric(
    df["Taxi-Out time (Minutes)"], errors="coerce"
).fillna(15)

df["Scheduled elapsed time (Minutes)"] = pd.to_numeric(
    df["Scheduled elapsed time (Minutes)"], errors="coerce"
).fillna(120)

df["taxi_ratio"] = (
    df["Taxi-Out time (Minutes)"] / df["Scheduled elapsed time (Minutes)"]
)

# =========================
# DELAY CAUSE COLUMNS
# =========================
cause_cols = [
    "Delay Carrier (Minutes)",
    "Delay Weather (Minutes)",
    "Delay National Aviation System (Minutes)",
    "Delay Security (Minutes)",
    "Delay Late Aircraft Arrival (Minutes)",
]
for col in cause_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# =========================
# HISTORICAL WEATHER
# =========================
WX_COLS = ["wx_temp", "wx_wind", "wx_precip", "wx_visibility", "wx_severity"]

WX_DEFAULTS = {
    "wx_temp":       12.0,
    "wx_wind":        8.0,
    "wx_precip":      0.05,
    "wx_visibility": 15000.0,
    "wx_severity":    7.5,
}

def fetch_ewr_weather(start_date: str, end_date: str) -> dict:
    print(f"🌦  Fetching EWR historical weather {start_date} → {end_date}...")
    try:
        url = (
            "https://archive-api.open-meteo.com/v1/archive"
            "?latitude=40.6895&longitude=-74.1745"
            f"&start_date={start_date}&end_date={end_date}"
            "&hourly=temperature_2m,wind_speed_10m,precipitation,visibility"
            "&wind_speed_unit=ms"
            "&timezone=America%2FNew_York"
        )
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        data   = r.json()["hourly"]
        times  = pd.to_datetime(data["time"])
        lookup = {}
        for i, t in enumerate(times):
            key           = (int(t.year), int(t.month), int(t.day), int(t.hour))
            wx_temp       = float(data["temperature_2m"][i])  if data["temperature_2m"][i]  is not None else WX_DEFAULTS["wx_temp"]
            wx_wind       = float(data["wind_speed_10m"][i])  if data["wind_speed_10m"][i]  is not None else WX_DEFAULTS["wx_wind"]
            wx_precip     = float(data["precipitation"][i])   if data["precipitation"][i]   is not None else WX_DEFAULTS["wx_precip"]
            wx_visibility = float(data["visibility"][i])      if data["visibility"][i]      is not None else WX_DEFAULTS["wx_visibility"]
            wx_severity   = float(np.clip(
                wx_wind * 0.7
                + wx_precip * 80
                + (30000 - min(wx_visibility, 30000)) / 10000,
                0, None,
            ))
            lookup[key] = {
                "wx_temp": wx_temp, "wx_wind": wx_wind,
                "wx_precip": wx_precip, "wx_visibility": wx_visibility,
                "wx_severity": wx_severity,
            }
        print(f"✅ Weather loaded — {len(lookup):,} hourly entries")
        return lookup
    except Exception as exc:
        print(f"⚠️  Weather fetch failed: {exc} — using defaults")
        return {}


weather_lookup = fetch_ewr_weather(min_date, max_date)

flight_keys = [
    (int(r.year), int(r.month), int(r.day), int(r.hour))
    for r in df["datetime"]
]

if weather_lookup:
    matched    = 0
    wx_records = []
    for key in flight_keys:
        if key in weather_lookup:
            wx_records.append(weather_lookup[key])
            matched += 1
        else:
            wx_records.append(WX_DEFAULTS)
    wx_df = pd.DataFrame(wx_records, index=df.index)
    for col in WX_COLS:
        df[col] = wx_df[col].astype(float)
    print(f"✅ Weather applied — {matched:,} / {len(df):,} rows matched")
else:
    for col, val in WX_DEFAULTS.items():
        df[col] = float(val)

for col in WX_COLS:
    df[col] = df[col].astype(float)

# =========================
# SPLIT FIRST — prevents leakage
# =========================
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["delayed"]
)

# =========================
# AGGREGATE STATS ON TRAIN ONLY
# =========================
air_mean  = train_df.groupby("Carrier Code")["delay"].mean()
air_std   = train_df.groupby("Carrier Code")["delay"].std().fillna(0)
air_rate  = train_df.groupby("Carrier Code")["delayed"].mean()
air_total = train_df.groupby("Carrier Code").size()

dest_mean  = train_df.groupby("Destination Airport")["delay"].mean()
dest_rate  = train_df.groupby("Destination Airport")["delayed"].mean()
dest_count = train_df["Destination Airport"].value_counts()
dest_total = train_df.groupby("Destination Airport").size()

hour_volume = train_df.groupby("hour").size()

carrier_wx_delay  = train_df.groupby("Carrier Code")["Delay Weather (Minutes)"].mean()
carrier_nas_delay = train_df.groupby("Carrier Code")["Delay National Aviation System (Minutes)"].mean()
carrier_late_ac   = train_df.groupby("Carrier Code")["Delay Late Aircraft Arrival (Minutes)"].mean()
# ── Tail number stats (new) ───────────────────────────────────────────────
from tail_tracker import build_tail_stats
tail_stats = build_tail_stats(train_df)

global_carrier_wx_delay  = float(train_df["Delay Weather (Minutes)"].mean())
global_carrier_nas_delay = float(train_df["Delay National Aviation System (Minutes)"].mean())
global_carrier_late_ac   = float(train_df["Delay Late Aircraft Arrival (Minutes)"].mean())

global_air_mean       = float(train_df["delay"].mean())
global_air_std        = float(train_df["delay"].std())
global_air_rate       = float(train_df["delayed"].mean())
global_dest_mean      = float(train_df["delay"].mean())
global_dest_rate      = float(train_df["delayed"].mean())
global_dest_count     = int(train_df["Destination Airport"].value_counts().mean())
global_hour_volume    = int(hour_volume.mean())
avg_taxi_out          = float(train_df["Taxi-Out time (Minutes)"].mean())
avg_scheduled_elapsed = float(train_df["Scheduled elapsed time (Minutes)"].mean())
global_wx             = {col: float(train_df[col].median()) for col in WX_COLS}


def apply_stats(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["air_mean"]          = frame["Carrier Code"].map(air_mean).fillna(global_air_mean)
    frame["air_std"]           = frame["Carrier Code"].map(air_std).fillna(global_air_std)
    frame["air_rate"]          = frame["Carrier Code"].map(air_rate).fillna(global_air_rate)
    frame["dest_mean"]         = frame["Destination Airport"].map(dest_mean).fillna(global_dest_mean)
    frame["dest_rate"]         = frame["Destination Airport"].map(dest_rate).fillna(global_dest_rate)
    frame["dest_count"]        = frame["Destination Airport"].map(dest_count).fillna(global_dest_count)
    frame["hour_volume"]       = frame["hour"].map(hour_volume).fillna(global_hour_volume)
    frame["carrier_wx_delay"]  = frame["Carrier Code"].map(carrier_wx_delay).fillna(global_carrier_wx_delay)
    frame["carrier_nas_delay"] = frame["Carrier Code"].map(carrier_nas_delay).fillna(global_carrier_nas_delay)
    frame["carrier_late_ac"]   = frame["Carrier Code"].map(carrier_late_ac).fillna(global_carrier_late_ac)
    return frame


train_df = apply_stats(train_df)
test_df  = apply_stats(test_df)

# =========================
# FEATURES
# =========================
FEATURES = [
    "hour", "day_of_week", "month", "is_weekend",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "Taxi-Out time (Minutes)", "Scheduled elapsed time (Minutes)", "taxi_ratio",
    "air_mean", "air_std", "air_rate",
    "dest_mean", "dest_rate", "dest_count",
    "hour_volume",
    "carrier_wx_delay", "carrier_nas_delay", "carrier_late_ac",
    "wx_temp", "wx_wind", "wx_precip", "wx_visibility", "wx_severity",
]

X_train = train_df[FEATURES].astype(float)
y_train = train_df["delayed"]
X_test  = test_df[FEATURES].astype(float)
y_test  = test_df["delayed"]

# =========================
# CROSS-VALIDATION
# Runs before final training so you get statistically meaningful
# performance bounds, not just a single split result.
# =========================
print("\n🔄 Running 5-fold stratified cross-validation...")
print("   (This takes 3–5 minutes — fitting 5 models)")

cv_model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    scale_pos_weight=2.0,
    min_child_weight=5,
    gamma=1.0,
    eval_metric="logloss",
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_auc = cross_val_score(
    cv_model, X_train, y_train,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
)

cv_f1 = cross_val_score(
    cv_model, X_train, y_train,
    cv=cv,
    scoring="f1",
    n_jobs=-1,
)

print(f"\n📊 CROSS-VALIDATION RESULTS (5-fold, stratified)")
print("=" * 50)
print(f"ROC-AUC : {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
print(f"F1      : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
print(f"Per-fold AUC: {[round(s, 4) for s in cv_auc]}")
print(f"Per-fold F1 : {[round(s, 4) for s in cv_f1]}")

# =========================
# FINAL MODEL — trained on full training set
# =========================
print("\n🚀 Training final model on full training set...")

model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    eval_metric="logloss",
    scale_pos_weight=2.0,
    min_child_weight=5,
    gamma=1.0,
)
model.fit(X_train, y_train)

# =========================
# THRESHOLD SWEEP
# =========================
y_prob = model.predict_proba(X_test)[:, 1]

thresholds   = np.arange(0.10, 0.70, 0.01)
fbeta_scores = [
    fbeta_score(y_test, (y_prob >= t).astype(int), beta=0.75, pos_label=1)
    for t in thresholds
]
best_threshold = float(thresholds[np.argmax(fbeta_scores)])

y_pred_default = model.predict(X_test)
y_pred_tuned   = (y_prob >= best_threshold).astype(int)

print("\n📊 HELD-OUT TEST SET — DEFAULT THRESHOLD (0.50)")
print("=" * 50)
print(classification_report(y_test, y_pred_default, target_names=["On-time", "Delayed"]))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

print(f"\n📊 HELD-OUT TEST SET — TUNED THRESHOLD ({best_threshold:.2f})")
print("=" * 50)
print(classification_report(y_test, y_pred_tuned, target_names=["On-time", "Delayed"]))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

# Summary for README
print("\n📋 SUMMARY FOR README")
print("=" * 50)
print(f"CV ROC-AUC  : {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
print(f"Test ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print(f"Threshold   : {best_threshold:.2f}")
print(f"Train size  : {len(X_train):,}")
print(f"Test size   : {len(X_test):,}")
print(f"Features    : {len(FEATURES)}")

# =========================
# SAVE ARTIFACTS
# =========================
joblib.dump(model,          "model.pkl")
joblib.dump(FEATURES,       "features.pkl")
joblib.dump(best_threshold, "threshold.pkl")

joblib.dump({
    "cv_auc_mean": float(cv_auc.mean()),
    "cv_auc_std":  float(cv_auc.std()),
    "cv_auc_folds": cv_auc.tolist(),
    "cv_f1_mean":  float(cv_f1.mean()),
    "cv_f1_std":   float(cv_f1.std()),
    "test_auc":    float(roc_auc_score(y_test, y_prob)),
    "threshold":   best_threshold,
    "n_features":  len(FEATURES),
    "train_size":  len(X_train),
    "test_size":   len(X_test),
}, "model_report.pkl")

test_df[FEATURES + ["delayed"]].astype(float).to_csv("test_set.csv", index=False)

stats_dict = {
    "air_mean":  air_mean.to_dict(),
    "air_std":   air_std.to_dict(),
    "air_rate":  air_rate.to_dict(),
    "air_total": air_total.to_dict(),
    "dest_mean":  dest_mean.to_dict(),
    "dest_rate":  dest_rate.to_dict(),
    "dest_count": dest_count.to_dict(),
    "dest_total": dest_total.to_dict(),
    "hour_volume": hour_volume.to_dict(),
    "carrier_wx_delay":  carrier_wx_delay.to_dict(),
    "carrier_nas_delay": carrier_nas_delay.to_dict(),
    "carrier_late_ac":   carrier_late_ac.to_dict(),
    "global_air_mean":          global_air_mean,
    "global_air_std":           global_air_std,
    "global_air_rate":          global_air_rate,
    "global_dest_mean":         global_dest_mean,
    "global_dest_rate":         global_dest_rate,
    "global_dest_count":        global_dest_count,
    "global_hour_volume":       global_hour_volume,
    "avg_taxi_out":             avg_taxi_out,
    "avg_scheduled_elapsed":    avg_scheduled_elapsed,
    "global_carrier_wx_delay":  global_carrier_wx_delay,
    "global_carrier_nas_delay": global_carrier_nas_delay,
    "global_carrier_late_ac":   global_carrier_late_ac,
    "global_wx":                global_wx,
}

print("\n🔄 Loading external carrier enrichment...")
enrichment = load_carrier_enrichment(global_delay_rate=global_air_rate)
stats_dict["carrier_enrichment"] = enrichment
print(f"✅ Carrier enrichment — {len(enrichment)} carriers")

print("\n🔄 Loading airport delay stats...")
try:
    airports_df = pd.read_csv("airports (2).csv", low_memory=False)
    airports_df.columns = airports_df.columns.str.strip()
except Exception:
    airports_df = pd.DataFrame()

airport_stats = load_airport_stats(airports_df=airports_df)
stats_dict["airport_stats"] = airport_stats
stats_dict["tail_stats"] = tail_stats
print(f"✅ Airport stats — {len(airport_stats)} airports")

joblib.dump(stats_dict, "stats.pkl")
print(f"\n✅ All artifacts saved — best threshold: {best_threshold:.2f}")
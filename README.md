# EWR Flight Delay Risk Predictor

A machine learning system for predicting departure delay probability at Newark Liberty International Airport (EWR), built on 87,933 BTS flight records from 2025 with real-time weather integration, SHAP explanations, and a consumer-facing web frontend.

---

## Overview

This project trains an XGBoost classifier on historical BTS departure statistics, live Open-Meteo weather data, and carrier/airport performance aggregates to produce per-flight delay probability estimates. Isotonic calibration is applied post-hoc to ensure predicted probabilities reflect true observed delay rates. A FastAPI backend serves predictions via REST API with a web frontend displaying results with SHAP explanations.

---

## Model Performance

### Cross-Validation (5-fold stratified, training set only)

| Metric | Value |
|--------|-------|
| CV ROC-AUC | **0.7464 ± 0.0031** |
| CV F1 (delayed class) | 0.4690 ± 0.0067 |
| Per-fold AUC | [0.7444, 0.7501, 0.7446, 0.7428, 0.7502] |

The tight variance (± 0.0031) confirms the model generalises consistently and is not overfitting to the training split.

### Held-Out Test Set (17,587 flights, never seen during training)

| Metric | Default (0.50) | Tuned (0.53) |
|--------|---------------|--------------|
| ROC-AUC | 0.7507 | 0.7507 |
| PR-AUC | 0.5217 | 0.5217 |
| Delayed Precision | 0.51 | 0.56 |
| Delayed Recall | 0.45 | 0.41 |
| Delayed F1 | 0.48 | 0.47 |
| Accuracy | 0.78 | 0.80 |

PR-AUC is reported alongside ROC-AUC as the primary metric — for imbalanced classification (22.4% delay rate), PR-AUC is more informative than ROC-AUC as it penalises false positives more heavily.

Decision threshold tuned to maximise F-beta (β=0.75) on the validation set, favouring precision over recall — appropriate for a consumer-facing tool where false alarms are costlier than missed detections.

### Confusion Matrix (threshold = 0.53)

|  | Predicted On-time | Predicted Delayed |
|--|-------------------|-------------------|
| **Actually On-time** | 12,376 ✅ | 1,279 ❌ |
| **Actually Delayed** | 2,325 ❌ | 1,607 ✅ |

Samples: 17,587 · Delay rate: 22.4%

### Model Comparison

| Model | ROC-AUC | PR-AUC | F1 | Notes |
|-------|---------|--------|----|-------|
| Logistic Regression | 0.684 | 0.361 | 0.443 | Baseline |
| Random Forest (unconstrained) | 0.966* | 0.927* | 0.871* | *Overfits — memorises training data |
| Random Forest (max_depth=8) | 0.730 | 0.447 | 0.470 | Drops 0.236 AUC when constrained |
| Gradient Boosting | 0.740 | 0.473 | 0.178 | No native class weighting |
| LightGBM | 0.786 | 0.540 | 0.481 | Close second |
| **XGBoost (selected)** | **0.793** | **0.550** | **0.494** | Best generalisation |

The unconstrained Random Forest's 0.966 AUC collapses to 0.730 when depth is limited — a 0.236 drop confirming memorisation of training patterns. XGBoost with regularisation (gamma=1.0, min_child_weight=5) generalises most honestly, confirmed by 5-fold CV variance of ±0.0031.

![ROC Curves](model_comparison_roc.png)

### Probability Calibration

Raw XGBoost outputs exhibit S-shaped miscalibration characteristic of gradient boosted trees trained with class imbalance weighting. Isotonic regression calibration was applied post-hoc using a held-out 50% split of the test set.

| | ROC-AUC | PR-AUC | Calibration |
|--|---------|--------|-------------|
| Raw XGBoost | 0.751 | 0.522 | S-shaped — underestimates mid-range risk |
| Calibrated XGBoost | 0.752 | 0.522 | Near-diagonal — probabilities reflect true rates |

Calibration preserves discriminative performance (AUC unchanged) while ensuring predicted probabilities are interpretable as true delay frequencies rather than uncalibrated ranking scores.

![Calibration Curve](evaluation_plots.png)

---

### Calibration Scope

Isotonic calibration is fitted and validated on the raw XGBoost output 
(see calibration curve above) — this confirms that the model's core 
predictions, before any downstream adjustment, closely match observed 
delay frequencies in the 2025 EWR test set.

The probability ultimately shown to the user incorporates two additional 
layers on top of the calibrated ML output:

1. **Live ATC delay-program multiplier** — validated separately against 
   BTS NAS delay data (see `validate_atc_multipliers.py`), applied when 
   an active ground stop or ground delay program is detected at EWR.
2. **Bayesian carrier/destination blend (80/20 weighting)** — smooths 
   the ML estimate using carrier- and destination-level historical rates, 
   particularly useful for carriers or routes with limited training data.

Because these adjustments are applied after calibration, the final 
displayed probability should be interpreted as a **calibrated-ML-informed 
risk score** rather than a probability with the same strict statistical 
guarantees as the raw calibrated output. The ATC multiplier in particular 
is an intentional escalation for known operational disruptions — it is 
expected to diverge from baseline calibration in exactly those cases. 
Recalibrating the full pipeline (post-ATC, post-Bayesian) against live 
outcome data is a natural next step as more flights are logged with 
actual delay results in `live_predictions.csv`.
## Feature Importance Analysis

![Feature Importance](feature_importance.png)

XGBoost feature importance (gain) reveals the model's primary signal sources:

**Temporal features dominate — `hour_sin` + `hour` ≈ 27% of total gain**  
Departure time is the strongest single predictor of delay at EWR. Afternoon and evening departures accumulate delays from earlier banks, creating a compounding congestion effect throughout the operating day.

**Cyclical encoding outperforms raw hour**  
`hour_sin` ranks above raw `hour`, confirming that the continuous trigonometric encoding better captures the non-linear relationship between departure time and delay probability.

**Carrier variability (`air_std`) outranks carrier average (`air_mean`)**  
The standard deviation of a carrier's historical delays is more informative than their mean delay. High-variance carriers introduce scheduling uncertainty that propagates through the network — a non-obvious finding.

**Weather contributes but does not dominate**  
`wx_severity`, `wx_temp`, and `wx_precip` appear in the top 15 but with approximately 25% of the importance of departure time. This is consistent with single-airport delay literature — schedule congestion is a stronger predictor than weather for any individual flight.

**NAS delay history outranks weekend flag**  
`carrier_nas_delay` (historical NAS/ATC delay minutes per carrier) is more informative than `is_weekend`, reflecting that carrier-specific exposure to ground stop programs is a meaningful operational signal.

---

## Features (26 total)

### Temporal (8)
- Hour of day, day of week, month, weekend flag
- Cyclical encodings: `hour_sin`, `hour_cos`, `month_sin`, `month_cos`

### Operational (3)
- Taxi-out time (minutes)
- Scheduled elapsed time (minutes)
- Taxi ratio (taxi / elapsed)

### Historical — Carrier (3)
- Per-carrier mean delay, std delay, delay rate
- Computed on training set only — no data leakage

### Historical — Destination (3)
- Per-destination mean delay, delay rate, flight count

### Congestion (1)
- Hour-of-day departure volume at EWR

### Delay Cause Aggregates — Carrier (3)
- Historical weather delay minutes per carrier
- NAS delay minutes per carrier
- Late aircraft delay minutes per carrier

### Live Weather — Open-Meteo API (5)
- Temperature (°C), wind speed (m/s), precipitation (mm)
- Visibility (m), composite severity score

---

## Architecture

```
BTS CSV Data (5 files, 87,933 flights)
        ↓
main.py — feature engineering, 5-fold CV, training, threshold tuning
        ↓
model.pkl / stats.pkl / threshold.pkl / model_calibrated.pkl
        ↓
api.py (FastAPI + uvicorn)
        ↓                              ↓
predict.py (CLI debug tool)    index.html (web frontend)
```

---

## Data

| Property | Value |
|----------|-------|
| Source | Bureau of Transportation Statistics (BTS) |
| Coverage | EWR Departures 2025 |
| Flights | 87,933 |
| Date range | 2025-01-01 → 2025-12-31 |
| Delay rate | 22.4% (flights delayed > 15 minutes) |
| Train / test split | 80/20 stratified by delay class |
| Train size | 70,346 |
| Test size | 17,587 |
| Carriers covered | 188 (BTS enrichment + category priors) |
| Airports covered | 9,060 (static DB + country priors) |
| Weather | Open-Meteo archive API — hourly EWR conditions matched to each flight's scheduled departure hour |

---

## Running Locally

### Install dependencies
```bash
pip install -r requirements.txt
```

### Train the model
```bash
python main.py
```
Runs 5-fold cross-validation, trains final model, tunes decision threshold, saves all artifacts.

### Evaluate
```bash
python evaluate_model.py            # full evaluation + calibration + feature importance
python evaluate_model.py compare    # model comparison table + ROC chart
python evaluate_model.py all        # runs everything
```

### CLI prediction tool
```bash
python predict.py
```

### Start API server
```bash
python -m uvicorn api:app --reload --port 8000
```

### Frontend
```bash
python -m http.server 3000
# open http://localhost:3000
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Liveness check |
| POST | `/predict` | Flight delay prediction |
| GET | `/airport/{iata}` | Airport profile and delay rate |
| GET | `/carrier/{iata}` | Carrier stats and on-time % |
| GET | `/stats` | Model overview |
| GET | `/recent` | Last 20 logged predictions |

### Example request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"airline":"UA","destination":"LAX","date":"2026-06-01","time":"08:00"}'
```

### Example response
```json
{
  "probability": 0.2148,
  "final_risk": 0.2578,
  "risk": "LOW",
  "weather": {
    "temp": 18.2,
    "wind": 3.1,
    "precip": 0.0,
    "visibility": 22000.0,
    "severity": 2.4
  },
  "explanations": [
    {"feature": "hour",     "value": 8.0,   "impact": -0.615},
    {"feature": "hour_sin", "value": 0.866, "impact": -0.240},
    {"feature": "air_rate", "value": 0.219, "impact":  0.142}
  ]
}
```

---

## Limitations

- **Airport scope**: Training data is EWR-only (2025). Performance on other airports or years is untested.
- **ATC visibility**: No real-time ATC data, ground stop events, or EDCT flow control programs are observable to the model.
- **Inbound aircraft**: Late aircraft arrival feature uses carrier-level historical averages, not the specific tail number's real-time position.
- **Weather scope**: Live weather is fetched for origin and destination at departure time. En-route weather is not modelled.
- **Calibration scope**: Isotonic calibration was fitted on the test set. A production deployment should refit calibration periodically on accumulated live predictions.
- **Temporal generalisation**: The model was trained on 2025 data. Structural changes (new routes, carrier operational changes, airport expansion) may reduce accuracy over time.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ML model | XGBoost |
| Model explanation | SHAP |
| Calibration | Scikit-learn IsotonicRegression |
| Data processing | pandas, numpy |
| API | FastAPI + uvicorn |
| Weather (live) | Open-Meteo forecast API |
| Weather (historical training) | Open-Meteo archive API |
| Carrier data | BTS on-time statistics + category priors |
| Airport data | OurAirports database (airports (2).csv) |
| Frontend | Vanilla JS, CSS, HTML |

---

## Disclaimer

This tool is intended for educational and research purposes only. Flight predictions are statistical estimates based on historical patterns and should not be used as the sole basis for travel decisions. Predicted delay probabilities reflect observed frequencies in the 2025 EWR training dataset and may not generalise to other airports, airlines, or time periods.

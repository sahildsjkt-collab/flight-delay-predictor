"""
evaluate_model.py

Usage:
  python evaluate_model.py           # full evaluation on test_set.csv
  python evaluate_model.py compare   # model comparison table
  python evaluate_model.py live      # evaluate live_predictions.csv
  python evaluate_model.py all       # runs all three
"""
import sys
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no display needed
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    fbeta_score,
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score


# =========================
# HELPERS
# =========================
def load_test_data():
    try:
        features = joblib.load("features.pkl")
        df       = pd.read_csv("test_set.csv")
        X        = df[features].astype(float)
        y        = df["delayed"].astype(int)
        return X, y, features
    except FileNotFoundError as e:
        print(f"❌ Missing file: {e}")
        print("   Run main.py first to generate artifacts.")
        sys.exit(1)


def load_model():
    try:
        return joblib.load("model.pkl")
    except FileNotFoundError:
        print("❌ model.pkl not found — run main.py first.")
        sys.exit(1)


# =========================
# MODE 1 — FULL EVALUATION
# =========================
def evaluate_on_test_set():
    print("\n📊 FULL EVALUATION ON HELD-OUT TEST SET")
    print("=" * 60)

    model          = load_model()
    X, y_true, features = load_test_data()
    threshold      = joblib.load("threshold.pkl") if __import__("os").path.exists("threshold.pkl") else 0.45

    y_pred_default = model.predict(X)
    y_prob         = model.predict_proba(X)[:, 1]
    y_pred_tuned   = (y_prob >= threshold).astype(int)

    # ── Default threshold ─────────────────────────────────────────────────────
    print(f"\n── Default threshold (0.50) ──")
    print(classification_report(
        y_true, y_pred_default,
        target_names=["On-time", "Delayed"],
    ))

    # ── Tuned threshold ───────────────────────────────────────────────────────
    print(f"── Tuned threshold ({threshold:.2f}) ──")
    print(classification_report(
        y_true, y_pred_tuned,
        target_names=["On-time", "Delayed"],
    ))

    # ── Summary metrics ───────────────────────────────────────────────────────
    auc    = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    print(f"ROC-AUC  : {auc:.4f}")
    print(f"PR-AUC   : {pr_auc:.4f}   (better metric for imbalanced data)")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred_tuned)
    print(f"\nConfusion Matrix (threshold={threshold:.2f}):")
    print(f"  True Negatives  (on-time, correct) : {cm[0,0]:>6,}")
    print(f"  False Positives (false alarm)       : {cm[0,1]:>6,}")
    print(f"  False Negatives (missed delay)      : {cm[1,0]:>6,}")
    print(f"  True Positives  (delay, correct)    : {cm[1,1]:>6,}")
    print(f"\n  Samples: {len(y_true):,}  |  Delay rate: {y_true.mean():.1%}")

    # ── CV report if available ────────────────────────────────────────────────
    if __import__("os").path.exists("model_report.pkl"):
        report = joblib.load("model_report.pkl")
        print(f"\n── Cross-Validation (from training run) ──")
        print(f"  CV ROC-AUC : {report['cv_auc_mean']:.4f} ± {report['cv_auc_std']:.4f}")
        print(f"  CV F1      : {report['cv_f1_mean']:.4f} ± {report['cv_f1_std']:.4f}")
        print(f"  Per-fold   : {[round(s,4) for s in report['cv_auc_folds']]}")

    # ── Isotonic calibration ──────────────────────────────────────────────────
    print("\n🔧 Fitting isotonic calibration...")
    from sklearn.isotonic import IsotonicRegression

    y_true_arr = np.array(y_true)
    rng        = np.random.RandomState(42)
    cal_mask   = rng.rand(len(y_true_arr)) < 0.5

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(y_prob[cal_mask], y_true_arr[cal_mask])
    y_prob_cal = iso.predict(y_prob)

    joblib.dump({"iso_reg": iso}, "model_calibrated.pkl")

    auc_cal    = roc_auc_score(y_true, y_prob_cal)
    pr_auc_cal = average_precision_score(y_true, y_prob_cal)
    print(f"  Raw        ROC-AUC: {auc:.4f}   PR-AUC: {pr_auc:.4f}")
    print(f"  Calibrated ROC-AUC: {auc_cal:.4f}   PR-AUC: {pr_auc_cal:.4f}")
    print("✅ Saved → model_calibrated.pkl")

    # ── Calibration plot ──────────────────────────────────────────────────────
    prob_true_raw, prob_pred_raw = calibration_curve(y_true, y_prob,     n_bins=10)
    prob_true_cal, prob_pred_cal = calibration_curve(y_true, y_prob_cal, n_bins=10)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot([0,1],[0,1], "k--", lw=1.5, label="Perfectly calibrated")
    axes[0].plot(prob_pred_raw, prob_true_raw, "o-", color="#1B3D8F",
                 lw=2, label=f"XGBoost raw (AUC={auc:.3f})")
    axes[0].plot(prob_pred_cal, prob_true_cal, "s-", color="#C8102E",
                 lw=2, label=f"XGBoost calibrated (AUC={auc_cal:.3f})")
    axes[0].fill_between(prob_pred_raw, prob_true_raw, prob_pred_raw,
                         alpha=0.08, color="#1B3D8F")
    axes[0].set_xlabel("Mean predicted probability", fontsize=11)
    axes[0].set_ylabel("Fraction of positives (actual delay rate)", fontsize=11)
    axes[0].set_title("Calibration Curve — Before vs After", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)

    axes[1].hist(y_prob[y_true == 0], bins=40, alpha=0.6,
                 color="#3db87a", label="On-time", density=True)
    axes[1].hist(y_prob[y_true == 1], bins=40, alpha=0.6,
                 color="#d94f4f", label="Delayed",  density=True)
    axes[1].axvline(threshold, color="black", lw=1.5, linestyle="--",
                    label=f"Threshold ({threshold:.2f})")
    axes[1].set_xlabel("Predicted delay probability", fontsize=11)
    axes[1].set_ylabel("Density", fontsize=11)
    axes[1].set_title("Probability Distribution by Class", fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3)

    plt.suptitle("EWR Flight Delay Predictor — Model Evaluation",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig("evaluation_plots.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ Saved → evaluation_plots.png")

    # ── Feature importance ────────────────────────────────────────────────────
    print("\n📈 Generating feature importance chart...")
    importances = model.feature_importances_
    feat_df = pd.DataFrame({
        "feature":    features,
        "importance": importances,
    }).sort_values("importance", ascending=True).tail(15)

    plt.figure(figsize=(8, 6))
    plt.barh(feat_df["feature"], feat_df["importance"], color="#1B3D8F")
    plt.xlabel("XGBoost Feature Importance (gain)", fontsize=11)
    plt.title("Top 15 Features — EWR Delay Predictor", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()
    print("✅ Saved → feature_importance.png")


# =========================
# MODE 2 — MODEL COMPARISON
# =========================
def compare_models():
    print("\n📊 MODEL COMPARISON")
    print("=" * 60)
    print("Training 5 models on the same features and split...")
    print("(This takes 5-10 minutes)\n")

    X, y_true, features = load_test_data()

    # Rebuild X_train / y_train from the full dataset
    # We use the same random_state so the split is identical to main.py
    import os
    import glob

    csv_files = sorted(glob.glob("Detailed_Statistics_Departures*.csv"))
    if not csv_files:
        print("❌ Source CSVs not found — run from your project folder.")
        return

    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df.columns = df.columns.str.strip()
    df["delay"]   = pd.to_numeric(df["Departure delay (Minutes)"], errors="coerce")
    df["delayed"] = (df["delay"] > 15).astype(int)
    df = df.dropna(subset=["delay"])

    # Load pre-built test set to get X_train complement
    test_df  = pd.read_csv("test_set.csv")
    X_test   = test_df[features].astype(float)
    y_test   = test_df["delayed"].astype(int)

    # Re-derive X_train from stats (already encoded in test_set)
    # Simplest approach: use test_set features, just need train features
    # Load from the full processed set saved during training
    stats    = joblib.load("stats.pkl")

    # Rebuild minimal train feature matrix from scratch
    df["date_str"] = df["Date (MM/DD/YYYY)"].astype(str).str.strip()
    df["time_str"] = df["Scheduled departure time"].astype(str).str.strip()
    df["datetime"] = pd.to_datetime(
        df["date_str"] + " " + df["time_str"],
        format="%m/%d/%Y %H:%M", errors="coerce",
    )
    df = df.dropna(subset=["datetime"])
    df["hour"]        = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["month"]       = df["datetime"].dt.month
    df["is_weekend"]  = df["day_of_week"].isin([5, 6]).astype(int)
    df["hour_sin"]    = np.sin(2 * np.pi * df["hour"]  / 24)
    df["hour_cos"]    = np.cos(2 * np.pi * df["hour"]  / 24)
    df["month_sin"]   = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]   = np.cos(2 * np.pi * df["month"] / 12)

    df["Taxi-Out time (Minutes)"] = pd.to_numeric(
        df["Taxi-Out time (Minutes)"], errors="coerce").fillna(15)
    df["Scheduled elapsed time (Minutes)"] = pd.to_numeric(
        df["Scheduled elapsed time (Minutes)"], errors="coerce").fillna(120)
    df["taxi_ratio"] = df["Taxi-Out time (Minutes)"] / df["Scheduled elapsed time (Minutes)"]

    for col in ["Delay Carrier (Minutes)","Delay Weather (Minutes)",
                "Delay National Aviation System (Minutes)",
                "Delay Security (Minutes)","Delay Late Aircraft Arrival (Minutes)"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    air_mean  = pd.Series(stats["air_mean"])
    air_std   = pd.Series(stats["air_std"])
    air_rate  = pd.Series(stats["air_rate"])
    dest_mean = pd.Series(stats["dest_mean"])
    dest_rate = pd.Series(stats["dest_rate"])
    dest_count= pd.Series(stats["dest_count"])
    hour_vol  = pd.Series(stats["hour_volume"])
    cw        = pd.Series(stats["carrier_wx_delay"])
    cn        = pd.Series(stats["carrier_nas_delay"])
    cl        = pd.Series(stats["carrier_late_ac"])

    df["air_mean"]          = df["Carrier Code"].map(air_mean).fillna(stats["global_air_mean"])
    df["air_std"]           = df["Carrier Code"].map(air_std).fillna(stats["global_air_std"])
    df["air_rate"]          = df["Carrier Code"].map(air_rate).fillna(stats["global_air_rate"])
    df["dest_mean"]         = df["Destination Airport"].map(dest_mean).fillna(stats["global_dest_mean"])
    df["dest_rate"]         = df["Destination Airport"].map(dest_rate).fillna(stats["global_dest_rate"])
    df["dest_count"]        = df["Destination Airport"].map(dest_count).fillna(stats["global_dest_count"])
    df["hour_volume"]       = df["hour"].map(hour_vol).fillna(stats.get("global_hour_volume", 100))
    df["carrier_wx_delay"]  = df["Carrier Code"].map(cw).fillna(stats.get("global_carrier_wx_delay", 1.0))
    df["carrier_nas_delay"] = df["Carrier Code"].map(cn).fillna(stats.get("global_carrier_nas_delay", 2.0))
    df["carrier_late_ac"]   = df["Carrier Code"].map(cl).fillna(stats.get("global_carrier_late_ac", 3.0))

    for col in ["wx_temp","wx_wind","wx_precip","wx_visibility","wx_severity"]:
        df[col] = stats["global_wx"].get(col, 0.0)

    available = [f for f in features if f in df.columns]
    missing   = [f for f in features if f not in df.columns]
    if missing:
        print(f"⚠️  Missing features (will use 0): {missing}")
        for f in missing:
            df[f] = 0.0

    from sklearn.model_selection import train_test_split
    train_df, _ = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["delayed"]
    )
    X_train = train_df[features].astype(float)
    y_train = train_df["delayed"].astype(int)

    # ── Model definitions ─────────────────────────────────────────────────────
    from xgboost import XGBClassifier
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    MODELS = {
        "Logistic Regression (baseline)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=42
            )),
        ]),
        "Random Forest (unconstrained)": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=42, n_jobs=-1,
        ),
        "Random Forest (max_depth=8)": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            max_depth=8, random_state=42, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1,
            max_depth=4, random_state=42,
        ),
        "XGBoost (selected)": XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85,
            scale_pos_weight=2.0, min_child_weight=5, gamma=1.0,
            eval_metric="logloss",
        ),
    }

    # Add LightGBM if installed
    try:
        from lightgbm import LGBMClassifier
        MODELS["LightGBM"] = LGBMClassifier(
            n_estimators=500, learning_rate=0.05,
            scale_pos_weight=2.0, min_child_leaves=20,
            random_state=42, verbose=-1, n_jobs=-1,
        )
    except ImportError:
        print("ℹ️  LightGBM not installed — skipping (pip install lightgbm)")

    # ── Evaluation loop ───────────────────────────────────────────────────────
    threshold = joblib.load("threshold.pkl") if os.path.exists("threshold.pkl") else 0.45

    header = (
        f"{'Model':<35} {'ROC-AUC':>9} {'PR-AUC':>8} "
        f"{'F1':>7} {'Precision':>10} {'Recall':>8} {'Fbeta(0.75)':>12}"
    )
    print(header)
    print("─" * len(header))

    results = []

    for name, model in MODELS.items():
        print(f"  Training {name}...", end=" ", flush=True)
        try:
            model.fit(X_train, y_train)
            y_prob = model.predict_proba(X_test)[:, 1]
            y_pred = (y_prob >= threshold).astype(int)

            auc    = roc_auc_score(y_test, y_prob)
            pr_auc = average_precision_score(y_test, y_prob)
            f1     = f1_score(y_test, y_pred, zero_division=0)
            prec   = precision_score(y_test, y_pred, zero_division=0)
            rec    = recall_score(y_test, y_pred, zero_division=0)
            fb     = fbeta_score(y_test, y_pred, beta=0.75, zero_division=0)

            marker = " ✅" if "selected" in name else ""
            print(
                f"\r  {name:<35} {auc:>9.4f} {pr_auc:>8.4f} "
                f"{f1:>7.4f} {prec:>10.4f} {rec:>8.4f} {fb:>12.4f}{marker}"
            )
            results.append({
                "model": name, "auc": auc, "pr_auc": pr_auc,
                "f1": f1, "precision": prec, "recall": rec, "fbeta": fb,
                "y_prob": y_prob,
            })
        except Exception as e:
            print(f"\r  {name:<35} ERROR: {e}")

    # ── ROC curve chart ───────────────────────────────────────────────────────
    if results:
        from sklearn.metrics import roc_curve
        plt.figure(figsize=(8, 6))
        colors = ["#1B3D8F","#C8102E","#3db87a","#C8A96E","#8b2fc9"]

        for i, r in enumerate(results):
            fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
            lbl = f"{r['model']} (AUC={r['auc']:.3f})"
            lw  = 2.5 if "selected" in r["model"] else 1.5
            ls  = "-"  if "selected" in r["model"] else "--"
            plt.plot(fpr, tpr, lw=lw, ls=ls,
                     color=colors[i % len(colors)], label=lbl)

        plt.plot([0,1],[0,1],"k:",lw=1, label="Random classifier")
        plt.xlabel("False Positive Rate", fontsize=11)
        plt.ylabel("True Positive Rate", fontsize=11)
        plt.title("ROC Curves — Model Comparison", fontsize=13, fontweight="bold")
        plt.legend(fontsize=9, loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("model_comparison_roc.png", dpi=150)
        plt.close()
        print("\n✅ Saved → model_comparison_roc.png")

        # Save results table
        results_df = pd.DataFrame([
            {k: v for k, v in r.items() if k != "y_prob"}
            for r in results
        ])
        results_df.to_csv("model_comparison.csv", index=False)
        print("✅ Saved → model_comparison.csv")


# =========================
# MODE 3 — LIVE LOG
# =========================
def evaluate_on_live_log():
    print("\n📊 LIVE PREDICTIONS LOG EVALUATION")
    print("=" * 60)

    try:
        df = pd.read_csv("live_predictions.csv", on_bad_lines="skip")
    except FileNotFoundError:
        print("❌ live_predictions.csv not found — make some predictions first.")
        return

    df = df.dropna(subset=["actual_delay", "probability"])

    if len(df) < 20:
        print(f"⚠️  Only {len(df)} labeled samples.")
        print("   Fill the 'actual_delay' column in live_predictions.csv.")
        return

    y_true = df["actual_delay"].astype(int)
    y_prob = df["probability"].astype(float)
    y_pred = (y_prob >= 0.5).astype(int)

    print(classification_report(y_true, y_pred, target_names=["On-time", "Delayed"]))
    print(f"ROC-AUC  : {roc_auc_score(y_true, y_prob):.4f}")
    print(f"PR-AUC   : {average_precision_score(y_true, y_prob):.4f}")
    print(f"Samples  : {len(df)}")


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"

    if mode == "all":
        evaluate_on_test_set()
        compare_models()
        evaluate_on_live_log()
    elif mode == "compare":
        compare_models()
    elif mode == "live":
        evaluate_on_live_log()
    else:
        evaluate_on_test_set()
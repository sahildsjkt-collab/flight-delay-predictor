# run_update.py  ── FIXED: standalone, no missing-module crash
import subprocess
import sys
import os


def retrain():
    print("🔄 Re-training model on latest data...")
    result = subprocess.run(
        [sys.executable, "main.py"],
        capture_output=False,
    )
    if result.returncode != 0:
        print("❌ Training failed — check main.py output above.")
        sys.exit(1)
    print("✅ Model retrained and artifacts updated.")


def evaluate():
    print("\n📊 Running evaluation on held-out test set...")
    result = subprocess.run(
        [sys.executable, "evaluate_model.py", "test"],
        capture_output=False,
    )
    if result.returncode != 0:
        print("⚠️  Evaluation step failed — continuing anyway.")


if __name__ == "__main__":
    if not os.path.exists("Detailed_Statistics_Departures.csv"):
        print("❌ Source CSV files not found in working directory.")
        sys.exit(1)

    retrain()
    evaluate()
    print("\n✔ Update pipeline complete.")
import pandas as pd

INPUT_FILE = "live_predictions.csv"


def prepare():
    """
    Reads live predictions and prepares dataset for evaluation.
    Ensures consistency + handles missing values.
    """

    df = pd.read_csv(INPUT_FILE)

    # -------------------------------
    # CLEAN DATA
    # -------------------------------

    # Drop rows without labels
    df = df.dropna(subset=["label"])

    # Convert label → binary
    df["actual_delay"] = df["label"].map({
        "LOW": 0,
        "MEDIUM": 0,
        "HIGH": 1
    })

    # Ensure probability exists
    df["probability"] = df["probability"].astype(float)

    # Fill missing weather safely
    for col in ["weather_severity", "temp", "wind", "precip", "visibility"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # -------------------------------
    # SPLIT (simple deterministic split)
    # -------------------------------

    df = df.sort_values("timestamp")

    split_idx = int(len(df) * 0.7)

    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]

    train.to_csv("train_set.csv", index=False)
    test.to_csv("test_set.csv", index=False)

    print("✔ Dataset prepared successfully")
    print(f"Train size: {len(train)}")
    print(f"Test size: {len(test)}")


if __name__ == "__main__":
    prepare()
import pandas as pd

LOG_FILE = "live_predictions.csv"


def update_labels(simulation_function):
    """
    Automatically fills actual_delay AFTER flights "complete".
    For now, we simulate it.
    """

    df = pd.read_csv(LOG_FILE)

    for i in range(len(df)):
        if pd.isna(df.loc[i, "actual_delay"]):
            airline = df.loc[i, "airline"]
            dest = df.loc[i, "destination"]

            # simulate "real outcome"
            df.loc[i, "actual_delay"] = simulation_function(airline, dest)

    df.to_csv(LOG_FILE, index=False)
    print("✔ Labels updated successfully")
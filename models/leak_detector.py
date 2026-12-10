
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)


FEATURES = [
    "flow_rate_lpm",
    "pressure_bar",
    "temperature_c"
]


def train_leak_detector(data):

    X = data[FEATURES].copy()

    model = IsolationForest(
        n_estimators=200,
        contamination=0.01,
        random_state=42
    )

    model.fit(X)

    return model


def detect_leaks(data, model):

    results = data.copy()

    X = results[FEATURES]

    predictions = model.predict(X)

    results["ai_anomaly"] = predictions == -1

    results["anomaly_score"] = (
        -model.score_samples(X)
    )

    results["alert_level"] = "Normal"

    results.loc[
        results["ai_anomaly"],
        "alert_level"
    ] = "Medium"

    results.loc[
        results["ai_anomaly"]
        & (results["pressure_bar"] < 2.5),
        "alert_level"
    ] = "High"

    return results


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[1]

    input_file = (
        project_root / "data" / "water_readings.csv"
    )

    output_file = (
        project_root / "data" / "leak_detection_results.csv"
    )

    model_directory = project_root / "models"

    model_directory.mkdir(exist_ok=True)

    model_file = (
        model_directory / "leak_detection_model.pkl"
    )

    print("Loading water-monitoring data...")

    data = pd.read_csv(input_file)

    data["timestamp"] = pd.to_datetime(
        data["timestamp"]
    )

    data = data.sort_values(
        "timestamp"
    ).reset_index(drop=True)

    # Chronological 80/20 training and testing split.
    split_index = int(len(data) * 0.8)

    train_data = data.iloc[:split_index].copy()
    test_data = data.iloc[split_index:].copy()

    print("\nTRAINING AND TESTING")
    print("------------------------------")

    print("Training readings:", len(train_data))
    print("Testing readings:", len(test_data))

    print("\nTraining Isolation Forest...")

    test_model = train_leak_detector(train_data)

    print("Evaluating on unseen test readings...")

    test_results = detect_leaks(
        test_data,
        test_model
    )

    actual = (
        test_results["synthetic_anomaly"]
        .astype(int)
    )

    predicted = (
        test_results["ai_anomaly"]
        .astype(int)
    )

    print("\nMODEL EVALUATION")
    print("------------------------------")

    print("Confusion Matrix:")

    print(
        confusion_matrix(actual, predicted)
    )

    print("\nClassification Report:")

    print(
        classification_report(
            actual,
            predicted,
            zero_division=0
        )
    )

    # Train the final model using all available readings.
    print("\nTraining final model on all available readings...")

    final_model = train_leak_detector(data)

    print("Detecting potential anomalies...")

    results = detect_leaks(
        data,
        final_model
    )

    joblib.dump(
        final_model,
        model_file
    )

    results.to_csv(
        output_file,
        index=False
    )

    print("\nFINAL DETECTION SUMMARY")
    print("------------------------------")

    print("Total readings:", len(results))

    print(
        "AI-detected anomalies:",
        int(results["ai_anomaly"].sum())
    )

    print(
        "Simulated anomalies:",
        int(data["synthetic_anomaly"].sum())
    )

    print("\nAlert breakdown:")

    print(
        results["alert_level"].value_counts().to_string()
    )

    print("\nFiles saved successfully:")

    print(output_file)
    print(model_file)

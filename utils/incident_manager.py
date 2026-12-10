
from pathlib import Path

import pandas as pd


PRIORITY_ORDER = {
    "High": 1,
    "Medium": 2,
    "Low": 3
}


def generate_incidents(detection_results):

    df = detection_results.copy()

    incidents = df[df["ai_anomaly"]].copy()

    columns = [
        "incident_id",
        "timestamp",
        "zone_id",
        "flow_rate_lpm",
        "pressure_bar",
        "anomaly_score",
        "priority",
        "status",
        "review_notes"
    ]

    if incidents.empty:
        return pd.DataFrame(columns=columns)

    incidents["timestamp"] = pd.to_datetime(
        incidents["timestamp"]
    )

    incidents["incident_id"] = [
        f"INC-{number:05d}"
        for number in range(1, len(incidents) + 1)
    ]

    incidents["priority"] = incidents["alert_level"]
    incidents["status"] = "Open"
    incidents["review_notes"] = ""

    incidents = incidents[columns]

    incidents["priority_rank"] = (
        incidents["priority"].map(PRIORITY_ORDER)
    )

    incidents = incidents.sort_values(
        by=["priority_rank", "anomaly_score"],
        ascending=[True, False]
    )

    return (
        incidents
        .drop(columns=["priority_rank"])
        .reset_index(drop=True)
    )


def save_incidents(incidents, output_file):

    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    incidents.to_csv(
        output_file,
        index=False
    )


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[1]

    detection_file = (
        project_root / "data" / "leak_detection_results.csv"
    )

    output_file = (
        project_root / "data" / "incidents.csv"
    )

    print("Loading AI leak-detection results...")

    detections = pd.read_csv(detection_file)

    print("Generating incident records...")

    incidents = generate_incidents(detections)

    save_incidents(incidents, output_file)

    print("\nINCIDENT SUMMARY")
    print("------------------------------")

    print("Total incidents:", len(incidents))

    if not incidents.empty:
        print("\nPriority breakdown:")
        print(incidents["priority"].value_counts().to_string())

        print("\nLatest incidents:")
        print(incidents.head(10).to_string(index=False))

    print("\nIncident records saved to:")
    print(output_file)

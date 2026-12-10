
from pathlib import Path

import numpy as np
import pandas as pd


def generate_water_readings(days=30, zones=10, seed=42):
    """
    Generate synthetic municipal water-monitoring readings.

    The dataset includes normal operating patterns and
    simulated anomalies for prototype testing.
    """

    rng = np.random.default_rng(seed)

    periods = days * 24

    timestamps = pd.date_range(
        end=pd.Timestamp.now().floor("h"),
        periods=periods,
        freq="h"
    )

    all_readings = []

    for zone_number in range(1, zones + 1):

        zone_id = f"ZONE-{zone_number:02d}"

        base_flow = rng.uniform(35, 90)

        hour = timestamps.hour.to_numpy()
        day_of_week = timestamps.dayofweek.to_numpy()

        # Simulate normal daily water-demand patterns.
        morning_peak = 0.25 * np.exp(
            -((hour - 7) / 2.5) ** 2
        )

        evening_peak = 0.35 * np.exp(
            -((hour - 19) / 3) ** 2
        )

        daily_pattern = (
            0.75 + morning_peak + evening_peak
        )

        weekend_factor = np.where(
            day_of_week >= 5,
            0.92,
            1.0
        )

        noise = rng.normal(
            loc=1.0,
            scale=0.06,
            size=periods
        )

        flow = (
            base_flow
            * daily_pattern
            * weekend_factor
            * noise
        )

        # Simulate normal water pressure.
        pressure = (
            rng.normal(3.5, 0.15, periods)
            - (flow - base_flow) * 0.003
        )

        # Simulate environmental temperature.
        temperature = (
            22
            + 5 * np.sin(
                2 * np.pi * (hour - 6) / 24
            )
            + rng.normal(0, 1.5, periods)
        )

        # Create simulated abnormal flow events.
        anomaly_flags = np.zeros(periods, dtype=bool)

        anomaly_count = max(2, int(periods * 0.008))

        anomaly_indices = rng.choice(
            periods,
            size=anomaly_count,
            replace=False
        )

        anomaly_flags[anomaly_indices] = True

        flow[anomaly_indices] *= rng.uniform(
            1.7,
            2.2,
            anomaly_count
        )

        pressure[anomaly_indices] -= rng.uniform(
            0.4,
            0.9,
            anomaly_count
        )

        zone_data = pd.DataFrame({
            "timestamp": timestamps,
            "zone_id": zone_id,
            "flow_rate_lpm": np.round(flow, 2),
            "pressure_bar": np.round(pressure, 2),
            "temperature_c": np.round(temperature, 2),
            "synthetic_anomaly": anomaly_flags
        })

        all_readings.append(zone_data)

    readings = pd.concat(
        all_readings,
        ignore_index=True
    )

    return readings.sort_values(
        by=["timestamp", "zone_id"]
    ).reset_index(drop=True)


if __name__ == "__main__":

    readings = generate_water_readings()

    project_root = Path(__file__).resolve().parents[1]

    output_directory = project_root / "data"
    output_directory.mkdir(exist_ok=True)

    output_file = output_directory / "water_readings.csv"

    readings.to_csv(
        output_file,
        index=False
    )

    print("HydroWatch SA synthetic dataset created!")
    print(f"Total readings: {len(readings):,}")
    print(f"Monitoring zones: {readings['zone_id'].nunique()}")
    print(f"Simulated anomalies: {readings['synthetic_anomaly'].sum()}")
    print(f"Saved to: {output_file}")

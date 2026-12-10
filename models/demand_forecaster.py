
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


FEATURES = [
    "hour",
    "day_of_week",
    "day_of_year",
    "is_weekend",
    "lag_1",
    "lag_24",
    "lag_168",
    "rolling_mean_24"
]


def aggregate_hourly_demand(data):

    df = data.copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    hourly = (
        df.groupby("timestamp")["flow_rate_lpm"]
        .sum()
        .sort_index()
        .reset_index()
    )

    return hourly


def prepare_features(data):

    # Combine all monitoring zones into total hourly demand.
    df = aggregate_hourly_demand(data)

    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["day_of_year"] = df["timestamp"].dt.dayofyear

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # Historical demand features.
    df["lag_1"] = df["flow_rate_lpm"].shift(1)
    df["lag_24"] = df["flow_rate_lpm"].shift(24)
    df["lag_168"] = df["flow_rate_lpm"].shift(168)

    df["rolling_mean_24"] = (
        df["flow_rate_lpm"]
        .shift(1)
        .rolling(window=24)
        .mean()
    )

    return df.dropna().reset_index(drop=True)


def train_forecasting_model(data):

    prepared = prepare_features(data)

    if len(prepared) < 2:
        raise ValueError(
            "Not enough historical readings to train the forecasting model."
        )

    # Chronological 80/20 train-test split.
    split_index = int(len(prepared) * 0.8)

    train = prepared.iloc[:split_index]
    test = prepared.iloc[split_index:]

    X_train = train[FEATURES]
    y_train = train["flow_rate_lpm"]

    X_test = test[FEATURES]
    y_test = test["flow_rate_lpm"]

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    # Evaluate on unseen later observations.
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    # Retrain using all available historical observations.
    model.fit(
        prepared[FEATURES],
        prepared["flow_rate_lpm"]
    )

    return model, mae, rmse


def forecast_demand(data, model, hours=72):

    if hours < 1:
        raise ValueError("Forecast hours must be at least 1.")

    hourly = aggregate_hourly_demand(data)

    history = list(hourly["flow_rate_lpm"].values)

    if len(history) < 168:
        raise ValueError(
            "At least 168 hours of historical readings are required."
        )

    last_timestamp = hourly["timestamp"].iloc[-1]

    forecasts = []

    for step in range(1, hours + 1):

        timestamp = last_timestamp + pd.Timedelta(
            hours=step
        )

        values = {
            "hour": timestamp.hour,
            "day_of_week": timestamp.dayofweek,
            "day_of_year": timestamp.dayofyear,
            "is_weekend": int(timestamp.dayofweek >= 5),
            "lag_1": history[-1],
            "lag_24": history[-24],
            "lag_168": history[-168],
            "rolling_mean_24": np.mean(history[-24:])
        }

        input_data = pd.DataFrame(
            [values],
            columns=FEATURES
        )

        prediction = float(
            model.predict(input_data)[0]
        )

        prediction = max(0, prediction)

        forecasts.append({
            "timestamp": timestamp,
            "forecast_flow_lpm": round(prediction, 2)
        })

        # Use each prediction as input for the next forecast.
        history.append(prediction)

    return pd.DataFrame(forecasts)


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[1]

    input_file = (
        project_root / "data" / "water_readings.csv"
    )

    output_file = (
        project_root / "data" / "demand_forecast.csv"
    )

    model_file = (
        project_root / "models" / "demand_model.pkl"
    )

    print("Loading water-monitoring readings...")

    data = pd.read_csv(input_file)

    print("Aggregating monitoring zones...")

    hourly = aggregate_hourly_demand(data)

    print("Total hourly observations:", len(hourly))

    print("\nPreparing forecasting features...")

    print("Training Random Forest forecasting model...")

    model, mae, rmse = train_forecasting_model(data)

    print("\nMODEL EVALUATION")
    print("------------------------------")

    print(f"Mean Absolute Error: {mae:.2f} L/min")
    print(f"Root Mean Squared Error: {rmse:.2f} L/min")

    print("\nGenerating 72-hour demand forecast...")

    forecast = forecast_demand(
        data,
        model,
        hours=72
    )

    forecast.to_csv(
        output_file,
        index=False
    )

    joblib.dump(
        model,
        model_file
    )

    print("\nFORECAST PREVIEW")
    print("------------------------------")

    print(
        forecast.head(10).to_string(index=False)
    )

    print("\nForecast records:", len(forecast))

    print("\nSaved successfully:")
    print(output_file)
    print(model_file)

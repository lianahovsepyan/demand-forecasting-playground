import pandas as pd

from demand_forecasting.features.time_features import create_time_features

FEATURE_COLUMNS = [
    "day_of_week",
    "day_of_month",
    "month",
    "day_of_year",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_28",
]


def predict_future(model, historical_data, horizon=28):

    # 1. Validate the forecast horizon
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0:
        raise ValueError("Horizon must be a positive integer.")

    # 2. Validate historical data
    required_columns = {"date", "value"}

    if not required_columns.issubset(historical_data.columns):
        raise ValueError("Historical data must contain 'date' and 'value' columns.")

    if historical_data.empty:
        raise ValueError("Historical data cannot be empty.")

    data = historical_data[["date", "value"]].copy()

    data["date"] = pd.to_datetime(data["date"])
    data["value"] = pd.to_numeric(data["value"], errors="coerce")

    if data["date"].isna().any() or data["value"].isna().any():
        raise ValueError("Historical data contains missing or invalid values.")

    if not data["date"].is_monotonic_increasing:
        raise ValueError("Historical dates must be sorted in ascending order.")

    if data["date"].duplicated().any():
        raise ValueError("Historical data contains duplicate dates.")

    if len(data) < 28:
        raise ValueError("At least 28 historical observations are required.")

    if not data["date"].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Historical data must contain consecutive daily dates.")

    # 3. Initialize historical values
    history = data["value"].tolist()

    # 4. Generate future dates
    last_date = data["date"].iloc[-1]

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D"
    )

    predictions = []

    # 5. Perform recursive forecasting
    for current_date in future_dates:
        date_data = pd.DataFrame({"date": [current_date]})

        date_features = create_time_features(date_data)

        date_features["lag_1"] = history[-1]
        date_features["lag_7"] = history[-7]
        date_features["lag_28"] = history[-28]

        X = date_features[FEATURE_COLUMNS]

        prediction = model.predict(X)[0]

        predictions.append(prediction)

        # Add prediction to history for future steps
        history.append(prediction)

    # 6. Return forecast as a DataFrame
    forecast = pd.DataFrame({"date": future_dates, "predicted_value": predictions})

    return forecast

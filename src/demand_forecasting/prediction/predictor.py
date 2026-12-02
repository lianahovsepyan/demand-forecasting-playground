import pandas as pd


def predict_future(model, scaler, historical_data, horizon=28, window_size=28):
    """
    Generate recursive forecasts using a normalized sliding window.
    """

    # 1. Validate forecast horizon
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0:
        raise ValueError("Horizon must be a positive integer.")

    # 2. Validate window size
    if (
        not isinstance(window_size, int)
        or isinstance(window_size, bool)
        or window_size <= 0
    ):
        raise ValueError("Window size must be a positive integer.")

    # 3. Validate historical data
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

    if len(data) < window_size:
        raise ValueError(
            f"At least {window_size} historical observations are required."
        )

    if not data["date"].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Historical data must contain consecutive daily dates.")

    # 4. Initialize historical values
    history = data["value"].tolist()

    # 5. Generate future dates
    last_date = data["date"].iloc[-1]

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon,
        freq="D",
    )

    predictions = []

    # 6. Perform recursive forecasting
    for current_date in future_dates:
        # Use the most recent 28 historical values
        window = history[-window_size:]

        X = pd.DataFrame(
            [window],
            columns=[f"lag_{i}" for i in range(window_size, 0, -1)],
        )

        # Apply the scaler fitted during training
        # Apply the fitted scaler and preserve feature names
        X_scaled = pd.DataFrame(
            scaler.transform(X),
            columns=X.columns,
            index=X.index,
        )

        # Predict the next day's demand
        prediction = model.predict(X_scaled)[0]

        predictions.append(prediction)

        # Add prediction to history
        history.append(prediction)

    # 7. Return forecast DataFrame
    forecast = pd.DataFrame(
        {
            "date": future_dates,
            "predicted_value": predictions,
        }
    )

    return forecast

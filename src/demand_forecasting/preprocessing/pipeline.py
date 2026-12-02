from demand_forecasting.features.time_features import create_time_features


def prepare_training_data(df):
    """
    Prepare training data with time and lag features.
    """

    data = create_time_features(df)

    # Create historical demand features
    data["lag_1"] = data["value"].shift(1)
    data["lag_7"] = data["value"].shift(7)
    data["lag_28"] = data["value"].shift(28)

    # Remove rows without sufficient historical information
    data = data.dropna().copy()

    feature_columns = [
        "day_of_week",
        "day_of_month",
        "month",
        "day_of_year",
        "is_weekend",
        "lag_1",
        "lag_7",
        "lag_28",
    ]

    X = data[feature_columns]
    y = data["value"]

    return X, y

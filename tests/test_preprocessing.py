import pandas as pd

from demand_forecasting.preprocessing.pipeline import prepare_training_data


def test_prepare_training_data_shapes():
    dates = pd.date_range(start="2024-01-01", periods=35, freq="D")

    df = pd.DataFrame({"date": dates, "value": range(35)})

    X, y = prepare_training_data(df)

    assert X.shape == (7, 8)
    assert y.shape == (7,)


def test_prepare_training_data_feature_columns():
    dates = pd.date_range(start="2024-01-01", periods=35, freq="D")

    df = pd.DataFrame({"date": dates, "value": range(35)})

    X, y = prepare_training_data(df)

    expected_columns = [
        "day_of_week",
        "day_of_month",
        "month",
        "day_of_year",
        "is_weekend",
        "lag_1",
        "lag_7",
        "lag_28",
    ]

    assert X.columns.tolist() == expected_columns


def test_prepare_training_data_target_values():
    dates = pd.date_range(start="2024-01-01", periods=35, freq="D")

    df = pd.DataFrame({"date": dates, "value": range(35)})

    X, y = prepare_training_data(df)

    expected_y = df["value"].iloc[28:]

    assert y.tolist() == expected_y.tolist()


def test_prepare_training_data_has_no_missing_values():
    dates = pd.date_range(start="2024-01-01", periods=35, freq="D")

    df = pd.DataFrame({"date": dates, "value": range(35)})

    X, y = prepare_training_data(df)

    assert X.isna().sum().sum() == 0
    assert y.isna().sum() == 0

from pathlib import Path

import joblib
import pandas as pd

from demand_forecasting.data.loader import load_dataset
from demand_forecasting.features.time_features import create_time_features

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_val.csv"

MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "random_forest.joblib"

PREDICTIONS_PATH = (
    PROJECT_ROOT / "artifacts" / "metrics" / "random_forest_predictions.csv"
)


# 2. Define feature columns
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


# 3. Recursive forecasting function
def predict_recursive(model, historical_values, future_dates):

    history = list(historical_values)
    predictions = []

    for current_date in future_dates:
        # Create time features for the current date
        date_data = pd.DataFrame({"date": [current_date]})

        date_features = create_time_features(date_data)

        # Create lag features using historical values
        date_features["lag_1"] = history[-1]
        date_features["lag_7"] = history[-7]
        date_features["lag_28"] = history[-28]

        # Select the exact features used during training
        X = date_features[FEATURE_COLUMNS]

        # Predict demand for the current date
        prediction = model.predict(X)[0]

        # Store prediction
        predictions.append(prediction)

        # Add prediction to history for future forecasting
        history.append(prediction)

    return predictions


# 4. Main function
def main():

    # Load training data
    train_data = load_dataset(TRAIN_PATH)

    # Load only dates from validation data
    validation_dates = pd.read_csv(VAL_PATH, usecols=["date"], parse_dates=["date"])

    # Load trained model
    model = joblib.load(MODEL_PATH)

    print("Trained model loaded successfully.")

    # Get historical target values
    historical_values = train_data["value"].tolist()

    # Get future dates
    future_dates = validation_dates["date"].tolist()

    # Generate recursive predictions
    predictions = predict_recursive(model, historical_values, future_dates)

    # Create predictions dataframe
    results = pd.DataFrame({"date": future_dates, "predicted_value": predictions})

    # Save predictions
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(PREDICTIONS_PATH, index=False)

    print("\nForecasting completed successfully.")
    print(f"Number of predictions: {len(predictions)}")
    print("\nFirst 10 predictions:")
    print(results.head(10))

    print(f"\nPredictions saved to: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()

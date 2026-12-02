from pathlib import Path

import joblib

from demand_forecasting.data.loader import load_dataset
from demand_forecasting.prediction.predictor import predict_future

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"

MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "random_forest_tuned.joblib"

OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "future_forecast.csv"


def main():

    # 2. Load historical data
    historical_data = load_dataset(TRAIN_PATH)

    print("Historical data loaded successfully.")
    print(f"Historical observations: {len(historical_data)}")

    # 3. Load the trained model
    model = joblib.load(MODEL_PATH)

    print("Tuned Random Forest model loaded successfully.")

    # 4. Generate a 28-day forecast
    forecast = predict_future(model=model, historical_data=historical_data, horizon=28)

    # 5. Save forecast results
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    forecast.to_csv(OUTPUT_PATH, index=False)

    # 6. Display results
    print("\nFuture demand forecast:")
    print(forecast.to_string(index=False))

    print(f"\nForecast saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

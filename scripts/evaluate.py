from pathlib import Path

import joblib
import pandas as pd

from demand_forecasting.data.loader import load_dataset
from demand_forecasting.evaluation.metrics import (
    calculate_all_metrics,
)

# NEW: Import our own evaluation modules
from demand_forecasting.evaluation.validation import (
    validate_predictions,
)
from demand_forecasting.features.time_features import create_time_features
from demand_forecasting.models.baselines import (
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
)
from demand_forecasting.visualization.plots import (
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_residual_analysis,
)

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_train.csv"
VAL_PATH = PROJECT_ROOT / "data" / "raw" / "dataset_E_val.csv"

OLD_MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "random_forest.joblib"

TUNED_MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "random_forest_tuned.joblib"

FIGURES_PATH = PROJECT_ROOT / "reports" / "figures"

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


# 2. Generate recursive predictions
def predict_recursive(model, historical_values, future_dates):

    history = list(historical_values)
    predictions = []

    for current_date in future_dates:
        date_data = pd.DataFrame({"date": [current_date]})

        date_features = create_time_features(date_data)

        date_features["lag_1"] = history[-1]
        date_features["lag_7"] = history[-7]
        date_features["lag_28"] = history[-28]

        X = date_features[FEATURE_COLUMNS]

        prediction = model.predict(X)[0]

        predictions.append(prediction)
        history.append(prediction)

    return predictions


# 3. Calculate evaluation metrics
def calculate_metrics(actual, predicted):

    # Validate data before calculating metrics
    validate_predictions(actual, predicted)

    # Calculate metrics using our own module
    metrics = calculate_all_metrics(actual, predicted)

    return (
        metrics["MAE"],
        metrics["RMSE"],
        metrics["MAPE (%)"],
    )


# 4. Evaluate all models
def evaluate_models(train, val, old_model, tuned_model):

    historical_values = train["value"].tolist()
    actual_values = val["value"].to_numpy()

    horizon = len(val)

    # Generate predictions from both Random Forest models
    old_rf_predictions = predict_recursive(
        old_model, historical_values, val["date"].tolist()
    )

    tuned_rf_predictions = predict_recursive(
        tuned_model, historical_values, val["date"].tolist()
    )

    # Generate baseline predictions
    predictions = {
        "Naive": naive_forecast(historical_values, horizon),
        "Seasonal Naive": seasonal_naive_forecast(
            historical_values, horizon, seasonal_period=7
        ),
        "Moving Average": moving_average_forecast(historical_values, horizon, window=7),
        "Random Forest": old_rf_predictions,
        "Tuned Random Forest": tuned_rf_predictions,
    }

    results = []

    for model_name, predicted_values in predictions.items():
        mae, rmse, mape = calculate_metrics(actual_values, predicted_values)

        results.append(
            {
                "Model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "MAPE (%)": mape,
            }
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(by="MAE").reset_index(drop=True)

    return results_df, old_rf_predictions, tuned_rf_predictions


# 5. Main function
def main():

    # Load datasets
    train = load_dataset(TRAIN_PATH)
    val = load_dataset(VAL_PATH)

    print("Training observations:", len(train))
    print("Validation observations:", len(val))

    # Load both trained models
    old_model = joblib.load(OLD_MODEL_PATH)
    tuned_model = joblib.load(TUNED_MODEL_PATH)

    print("\nBoth Random Forest models loaded successfully.")

    # Evaluate models
    print("\nEvaluating all models...\n")

    results, old_predictions, tuned_predictions = evaluate_models(
        train, val, old_model, tuned_model
    )

    print("=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(results.to_string(index=False))

    # Create prediction DataFrame for the tuned model
    tuned_predictions_df = pd.DataFrame(
        {"date": val["date"], "predicted_value": tuned_predictions}
    )

    # Save comparison results
    metrics_path = PROJECT_ROOT / "artifacts" / "metrics" / "final_model_comparison.csv"

    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(metrics_path, index=False)

    print(f"\nComparison results saved to: {metrics_path}")

    # Create figures directory
    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    # Plot tuned model predictions
    plot_actual_vs_predicted(
        actual_data=val,
        predictions=tuned_predictions_df,
        save_path=FIGURES_PATH / "actual_vs_predicted_tuned.png",
    )

    plot_residual_analysis(
        actual_data=val,
        predictions=tuned_predictions_df,
        save_path=FIGURES_PATH / "residual_analysis_tuned.png",
    )

    plot_feature_importance(
        model=tuned_model,
        feature_names=tuned_model.feature_names_in_,
        save_path=FIGURES_PATH / "feature_importance_tuned.png",
    )

    print("\nTuned model visualizations saved successfully.")


if __name__ == "__main__":
    main()

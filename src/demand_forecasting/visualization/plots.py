from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_actual_vs_predicted(
    actual_data: pd.DataFrame, predictions: pd.DataFrame, save_path: str | Path
):
    """
    Plot actual and predicted demand values.

    Parameters
    ----------
    actual_data : pd.DataFrame
        DataFrame containing date and actual value columns.

    predictions : pd.DataFrame
        DataFrame containing date and predicted_value columns.

    save_path : str or Path
        Path where the plot will be saved.
    """

    # 1. Create a copy of the input data
    actual = actual_data.copy()
    predicted = predictions.copy()
    actual["date"] = pd.to_datetime(actual["date"])
    predicted["date"] = pd.to_datetime(predicted["date"])

    # 2. Convert dates to datetime
    actual["date"] = pd.to_datetime(actual["date"])
    predicted["date"] = pd.to_datetime(predicted["date"])

    # 3. Merge actual and predicted values by date
    comparison = pd.merge(
        actual[["date", "value"]],
        predicted[["date", "predicted_value"]],
        on="date",
        how="inner",
    )

    # 4. Check that data is available
    if comparison.empty:
        raise ValueError("No matching dates found.")

    # 5. Create the figure
    plt.figure(figsize=(14, 6))

    # 6. Plot actual values
    plt.plot(
        comparison["date"],
        comparison["value"],
        label="Actual Demand",
        marker="o",
        markersize=3,
    )

    # 7. Plot predicted values
    plt.plot(
        comparison["date"],
        comparison["predicted_value"],
        label="Random Forest Prediction",
        marker="o",
        markersize=3,
    )

    # 8. Add title and axis labels
    plt.title("Actual vs Predicted Demand", fontsize=16)

    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Demand", fontsize=12)

    # 9. Add legend and grid
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 10. Format dates
    plt.xticks(rotation=45)
    plt.tight_layout()

    # 11. Save the figure
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.close()

    print(f"Plot saved to: {save_path}")


def plot_residual_analysis(
    actual_data: pd.DataFrame, predictions: pd.DataFrame, save_path: str | Path
):
    """
    Analyze prediction errors (residuals).
    """

    # 1. Copy input data
    actual = actual_data.copy()
    predicted = predictions.copy()

    # 2. Merge actual and predicted values by date
    comparison = pd.merge(
        actual[["date", "value"]],
        predicted[["date", "predicted_value"]],
        on="date",
        how="inner",
    )

    if comparison.empty:
        raise ValueError("No matching dates found.")

    # 3. Calculate residuals
    comparison["residual"] = comparison["value"] - comparison["predicted_value"]

    # 4. Calculate residual statistics
    residuals = comparison["residual"]

    print("\nResidual Analysis:")
    print(f"Mean residual: {residuals.mean():.4f}")
    print(f"Residual standard deviation: {residuals.std():.4f}")
    print(f"Maximum residual: {residuals.max():.4f}")
    print(f"Minimum residual: {residuals.min():.4f}")
    print(f"Mean absolute residual: {residuals.abs().mean():.4f}")

    # 5. Create two plots
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    # Plot 1: Residuals over time
    axes[0].plot(comparison["date"], residuals, marker="o", markersize=3)

    axes[0].axhline(y=0, linestyle="--", label="Zero Error")

    axes[0].set_title("Residuals Over Time")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Residual")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Residual distribution
    axes[1].hist(residuals, bins=20, edgecolor="black")

    axes[1].axvline(x=0, linestyle="--", label="Zero Error")

    axes[1].set_title("Residual Distribution")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # 6. Format and save figure
    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.close()

    print(f"\nResidual plot saved to: {save_path}")


def plot_feature_importance(model, feature_names, save_path: str | Path):
    """
    Visualize Random Forest feature importance.
    """

    # 1. Extract feature importance values
    importance = model.feature_importances_

    # 2. Create a DataFrame
    importance_df = pd.DataFrame({"Feature": feature_names, "Importance": importance})

    # 3. Sort features by importance
    importance_df = importance_df.sort_values(by="Importance", ascending=True)

    # 4. Create the plot
    plt.figure(figsize=(10, 6))

    plt.barh(importance_df["Feature"], importance_df["Importance"])

    # 5. Add labels and title
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Feature")

    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    # 6. Save the plot
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.close()

    print(f"Feature importance plot saved to: {save_path}")

    # 7. Print importance values
    print("\nFeature Importance:")
    print(
        importance_df.sort_values(by="Importance", ascending=False).to_string(
            index=False
        )
    )

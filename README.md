# Demand Forecasting Playground

A machine learning project for analyzing historical demand data and generating multi-step time series forecasts using Python.

## Project Overview

**Demand Forecasting Playground** explores time series analysis, feature engineering, machine learning model development, and recursive forecasting.

The project implements multiple forecasting approaches, compares their performance against baseline methods, and investigates two Random Forest forecasting strategies:

- A feature-based model using calendar and lag features.
- A sliding-window model using the previous 28 observations.

## Objectives

- Load and validate historical time series data.
- Explore demand trends, weekly patterns, and autocorrelation.
- Prepare time series data for machine learning.
- Build baseline and machine learning forecasting models.
- Perform time series cross-validation.
- Optimize model hyperparameters.
- Implement recursive multi-step forecasting.
- Evaluate models using regression metrics.
- Visualize forecasts and residuals.
- Save trained models and preprocessing components.

## Dataset

The project uses two CSV datasets stored in `data/raw/`:

| Dataset | File | Observations | Period | Download |
|---|---|---:|---|---|
| Training | `dataset_E_train.csv` | 336 | 2024-01-01 to 2024-12-01 | [Google Drive](https://drive.google.com/file/d/1NCqqLj3fCy2zXk4a83I6jut3Dt1hYq_H/view?usp=drive_link) |
| Validation/Test | `dataset_E_val.csv` | 84 | 2024-12-02 to 2025-02-23 | [Google Drive](https://drive.google.com/file/d/13i3g6L_YswO2oI8swDr84whjVxjbfgn8/view) |

### Dataset Columns

| Column | Description |
|---|---|
| `date` | Daily observation date, with no missing days |
| `value` | Numerical target variable representing demand |
| `feature_1` | Numerical feature with values between 0 and 1 |
| `feature_2` | Numerical feature containing positive and negative values |

### Descriptive Statistics

| Statistic | Training | Validation/Test |
|---|---:|---:|
| Minimum `value` | 32.238 | 52.694 |
| Maximum `value` | 88.207 | 90.805 |
| Mean `value` | ~62.7 | 72.9465 |
| `feature_1` range | 0.0065–0.9997 | 0.0098–0.9911 |
| `feature_2` range | -2.7048–2.6847 | -2.2452–2.9818 |

Both datasets contain no missing values. The validation/test dataset contains 84 consecutive daily observations.

### Observed Data Patterns

- **Upward trend:** Demand generally increases over the observed period.
- **Weekly seasonality:** A recurring 7-day pattern is visible, with higher values around Tuesday and Wednesday and lower values during weekends.
- **Missing values:** No missing values were found in either dataset.

The additional numerical features were explored during data analysis. They were excluded from the forecasting models because their future availability at prediction time was not established.

## Exploratory Data Analysis

The exploratory analysis investigates:

- Demand distribution and descriptive statistics.
- Long-term trend.
- Weekly patterns.
- Autocorrelation at different time lags.
- Missing values and duplicate observations.
- Relationships between additional numerical features and demand.

## Methodology

### 1. Data Validation

The data validation process checks:

- Missing values.
- Duplicate dates.
- Chronological ordering.
- Daily frequency.
- Invalid numerical values.

### 2. Feature Engineering

The feature-based forecasting pipeline creates eight features:

- `day_of_week`
- `day_of_month`
- `month`
- `day_of_year`
- `is_weekend`
- `lag_1`
- `lag_7`
- `lag_28`

Calendar features represent temporal information, while lag features provide historical demand information.

### 3. Forecasting Approaches

The project implements the following methods.

**Baseline models**
- Naive Forecast.
- Seasonal Naive Forecast.
- Moving Average Forecast.

**Machine learning models**
- Random Forest Regressor.
- Gradient Boosting Regressor.

**Sliding-window approach**
- A separate Random Forest model trained using the previous 28 demand observations as input.
- StandardScaler fitted on training windows and reused during prediction.
- `scripts/train_windowed_old.py` preserves an experimental earlier version using `n_estimators=200`, `max_depth=10`, and `min_samples_leaf=4`; it achieved approximately 4.92 validation MAE and is retained for historical comparison.
- `scripts/train_windowed_old.py` preserves an experimental earlier version using `n_estimators=200`, `max_depth=10`, and `min_samples_leaf=4`; it achieved approximately 4.92 validation MAE and is retained for historical comparison.
- `scripts/train_windowed_old.py` preserves an experimental earlier version using `n_estimators=200`, `max_depth=10`, and `min_samples_leaf=4`; it achieved approximately 4.92 validation MAE and is retained for historical comparison.

### 4. Hyperparameter Optimization

The feature-based Random Forest model was optimized using a custom time series cross-validation procedure with recursive multi-step forecasting.

Selected parameters:

| Parameter | Value |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 10 |
| `min_samples_leaf` | 4 |
| `random_state` | 42 |

These parameters were selected for the feature-based model and are not claimed to be optimal for the sliding-window model.

### 5. Model Evaluation

The following regression metrics are used:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Mean Absolute Percentage Error (MAPE).

Time series cross-validation uses three expanding-window folds with 28-day validation periods.

An ablation study investigates the contribution of different feature groups.

## Results

### Feature-Based Model Comparison

Results on the 84-observation validation period:

| Model | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|
| Tuned Random Forest | **4.3956** | **5.2570** | **5.9518** |
| Random Forest | 4.9439 | 5.8521 | 6.6700 |
| Seasonal Naive | 6.9080 | 8.7175 | 9.7326 |
| Moving Average | 7.4685 | 8.8132 | 10.6861 |
| Naive | 8.1551 | 9.8479 | 10.8726 |

The tuned feature-based Random Forest achieved the lowest validation error among these models.

### Sliding-Window Model Evaluation

The separate 28-observation sliding-window Random Forest was evaluated on the same validation period.

| Model | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|
| Windowed Random Forest | 5.2039 | 6.2644 | 7.0259 |
| Seasonal Naive | 6.9080 | 8.7175 | 9.7326 |
| Moving Average | 7.5753 | 8.9299 | 10.9023 |
| Naive | 8.1551 | 9.8479 | 10.8726 |

The sliding-window model outperformed the baseline methods, but did not outperform the tuned feature-based Random Forest.

### Time Series Cross-Validation

The tuned feature-based Random Forest achieved an average MAE of approximately **4.0116** during hyperparameter tuning.

The original Random Forest achieved an average MAE of approximately **4.1398** in the corresponding cross-validation comparison.

### Feature Importance

The most influential feature in the tuned feature-based Random Forest was `lag_28`, with approximately 77.70% feature importance.

This suggests that demand observed 28 days earlier was particularly informative for this model.

## Future Forecasting

The project supports recursive multi-step forecasting.

At each prediction step, the model uses historical observations and, where applicable, its own previous predictions to generate the next forecast.

The sliding-window forecast uses the most recent 28 observations as input.

Generated forecasts and evaluation results are stored in `artifacts/metrics/`.

## Saved Model Artifacts

Trained models and preprocessing components are stored in `artifacts/models/`.

| Artifact | Description |
|---|---|
| `random_forest.joblib` | Original Random Forest model used for evaluation comparisons |
| `random_forest_tuned.joblib` | Tuned feature-based Random Forest model |
| `random_forest_windowed.joblib` | Random Forest model trained on 28-observation sliding windows |
| `window_scaler.joblib` | StandardScaler fitted on training windows and reused during prediction |

The feature-based model is saved by `scripts/train.py`.
The sliding-window model and its fitted scaler are saved by `scripts/train_windowed.py`.

To recreate the tuned feature-based model and the sliding-window model, run `python scripts/train.py` and `python scripts/train_windowed.py`. The original `random_forest.joblib` artifact is retained as a baseline for model comparisons and is loaded by `scripts/evaluate.py`.

The training scripts save the resulting artifacts in `artifacts/models/`.
The saved models and scaler are loaded by the corresponding evaluation and prediction scripts.

## Visualizations

The project includes visualizations for:

- Historical demand patterns.
- Weekly seasonality.
- Autocorrelation.
- Relationships between additional numerical features and demand.
- Actual vs. predicted demand.
- Residual analysis.
- Feature importance.
- Future demand forecasts.

Figures are stored in `reports/figures/`.

## Project Structure

```text
demand-forecasting-playground/
├── configs/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── artifacts/
│   ├── metrics/
│   └── models/
├── reports/
│   └── figures/
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── predict_future.py
│   ├── train_windowed.py
│   ├── train_windowed_old.py
│   ├── evaluate_windowed.py
│   ├── explore_data.py
│   ├── inspect_data.py
│   ├── compare_all_models.py
│   ├── compare_models.py
│   ├── compare_models_cv.py
│   ├── time_series_cv.py
│   ├── hyperparameter_tuning.py
│   ├── tune_windowed.py
│   ├── ablation.py
│   └── plot_forecast.py
├── src/
│   └── demand_forecasting/
│       ├── data/
│       ├── evaluation/
│       ├── features/
│       ├── models/
│       ├── prediction/
│       ├── preprocessing/
│       ├── utils/
│       └── visualization/
├── tests/
├── README.md
├── requirements.txt
└── pyproject.toml
```

## Installation

Clone the repository:

```bash
git clone https://github.com/lianahovsepyan/demand-forecasting-playground.git
cd demand-forecasting-playground
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

Place the training and validation CSV files in `data/raw/`.

## Usage

Train the feature-based Random Forest model:

```bash
python scripts/train.py
```

Evaluate the feature-based models:

```bash
python scripts/evaluate.py
```

Train the sliding-window model:

```bash
python scripts/train_windowed.py
```

Evaluate the sliding-window model:

```bash
python scripts/evaluate_windowed.py
```

Generate a future forecast:

```bash
python scripts/predict_future.py
```

Run the test suite:

```bash
pytest
```

Check code quality and formatting:

```bash
ruff check .
ruff format --check .
```

## Testing

The project verification process completed successfully:

- **133 tests passed.**
- **100% test coverage** (481 statements, 0 missed).

## Limitations

- The training dataset covers approximately one year of observations.
- Forecasting performance may change under different demand patterns.
- Recursive forecasting can accumulate prediction errors over longer horizons.
- Validation results do not guarantee future forecasting performance.
- Additional numerical features require known future values before they can be safely incorporated into future predictions.
- The sliding-window model has not been shown to outperform the tuned feature-based model.

## Technologies

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Joblib · Pytest · Ruff

## Keywords

Time Series Forecasting · Machine Learning · Demand Prediction

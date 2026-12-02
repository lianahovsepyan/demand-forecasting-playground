# Demand Forecasting Playground

A time series forecasting project that uses machine learning to predict future demand based on historical observations.

## Project Overview

**Demand Forecasting Playground** explores time series analysis, feature engineering, machine learning model development, and multi-step forecasting.

The project focuses on understanding demand patterns and evaluating different forecasting approaches using historical daily data.

## Objectives

- Load and validate time series datasets.
- Explore demand trends, seasonality, and autocorrelation.
- Investigate relationships between additional numerical features and demand.
- Prepare data for machine learning.
- Build and compare forecasting models.
- Perform time series cross-validation.
- Optimize model hyperparameters.
- Generate future demand predictions.
- Evaluate and visualize forecasting performance.

## Dataset

The project uses two CSV datasets:

- `dataset_E_train.csv` — 336 daily observations.
- `dataset_E_val.csv` — 84 daily observations.

The training dataset covers January 1, 2024, to December 1, 2024.

The validation dataset covers December 2, 2024, to February 23, 2025.

### Dataset Columns

| Column | Description |
|---|---|
| `date` | Observation date |
| `value` | Demand value (target variable) |
| `feature_1` | Additional numerical feature |
| `feature_2` | Additional numerical feature |

The additional features were explored during data analysis. They were not included in the final forecasting model because their future availability at prediction time was not established.

## Exploratory Data Analysis

The exploratory analysis includes:

- Demand distribution and descriptive statistics.
- Trend analysis.
- Weekly seasonality analysis.
- Autocorrelation analysis.
- Missing value and duplicate checks.
- Relationships between additional numerical features and demand.

## Methodology

### 1. Data Validation

The datasets are checked for:

- Missing values.
- Duplicate dates.
- Chronological ordering.
- Daily frequency.
- Invalid numerical values.

### 2. Feature Engineering

The forecasting pipeline creates the following features:

- Day of week.
- Day of month.
- Month.
- Day of year.
- Weekend indicator.
- Lag 1.
- Lag 7.
- Lag 28.

Lag features capture historical demand information and help the model learn temporal patterns.

### 3. Forecasting Models

The project implements and compares:

- Naive Forecast.
- Seasonal Naive Forecast.
- Moving Average Forecast.
- Random Forest Regressor.
- Gradient Boosting Regressor.

### 4. Hyperparameter Optimization

Random Forest hyperparameters were evaluated using a custom time series cross-validation procedure with recursive multi-step forecasting.

Selected parameters:

| Parameter | Value |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 10 |
| `min_samples_leaf` | 4 |
| `random_state` | 42 |

### 5. Model Evaluation

The following regression metrics are used:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Mean Absolute Percentage Error (MAPE).

TimeSeriesSplit with three expanding-window folds and 28-day validation periods is used for cross-validation.

An ablation study is also performed to investigate the contribution of different feature groups.

## Results

### Final Model Comparison

Results on the 84-day validation period:

| Model | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|
| Tuned Random Forest | **4.3956** | **5.2570** | **5.9518** |
| Random Forest | 4.9439 | 5.8521 | 6.6700 |
| Seasonal Naive | 6.9080 | 8.7175 | 9.7326 |
| Moving Average | 7.4685 | 8.8132 | 10.6861 |
| Naive | 8.1551 | 9.8479 | 10.8726 |

The tuned Random Forest achieved the lowest error among the evaluated models on this validation period.

### Time Series Cross-Validation

The tuned Random Forest achieved an average MAE of approximately **4.0116** during hyperparameter tuning.

The original Random Forest achieved an average MAE of approximately **4.1398** in the corresponding cross-validation comparison.

### Feature Importance

The most influential feature in the tuned Random Forest was `lag_28`, with approximately 77.70% feature importance.

This indicates that demand observed 28 days earlier played a particularly important role in the model's predictions.

## Future Forecasting

The project includes a recursive forecasting pipeline that generates predictions for the next 28 days.

The model uses historical observations and its own previous predictions to generate subsequent forecast values.

The generated forecast is saved to:

`artifacts/metrics/future_forecast.csv`

## Visualizations

The project generates visualizations for:

- Historical demand and time series patterns.
- Weekly seasonality.
- Autocorrelation.
- Additional feature relationships.
- Actual vs. predicted demand.
- Residual analysis.
- Feature importance.
- Future demand forecasts.

Figures are stored in `reports/figures/`.

## Project Structure

```text
demand-forecasting-playground/
│
├── configs/
├── data/
│   └── raw/
├── artifacts/
│   ├── metrics/
│   └── models/
├── notebooks/
├── reports/
│   └── figures/
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── predict_future.py
│   ├── explore_data.py
│   ├── inspect_data.py
│   ├── compare_models.py
│   ├── compare_models_cv.py
│   ├── time_series_cv.py
│   ├── hyperparameter_tuning.py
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
git clone <repository-url>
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

Train the optimized Random Forest model:

```bash
python scripts/train.py
```

Evaluate the models:

```bash
python scripts/evaluate.py
```

Generate a 28-day future forecast:

```bash
python scripts/predict_future.py
```

Visualize the forecast:

```bash
python scripts/plot_forecast.py
```

## Limitations

- The dataset covers a single year of training observations.
- Forecasting performance may change with different demand patterns.
- Recursive forecasting can accumulate prediction errors over longer horizons.
- Validation results should not be interpreted as a guarantee of future performance.
- Additional numerical features require known future values before they can safely be used in future forecasting.

## Technologies

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Joblib

## Keywords

Time Series Forecasting · Machine Learning · Demand Prediction
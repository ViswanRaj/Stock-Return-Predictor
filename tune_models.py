import os
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge

from sklearn.metrics import mean_absolute_error, mean_squared_error
from config import FEATURES, TARGET

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SPLIT_DIR = os.path.join(BASE_DIR, "data", "splits")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)

SYMBOLS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "BTC_USD",
    "ETH_USD",
    "EUR_USD",
    "GBP_USD",
    "XAU_USD"
]


# Define models and parameter ranges

MODEL_CONFIGS = {
    "Ridge": {
        "pipeline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge())
        ]),
        "params": {
            "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]
        },
        "n_iter": 5,
    },

    "Random Forest": {
        "pipeline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(random_state=42, n_jobs=1)),
        ]),
        "params": {
            "model__n_estimators": [100, 200, 300, 500],
            "model__max_depth": [None, 3, 5, 8, 12],
            "model__min_samples_split": [2, 5, 10, 20],
            "model__min_samples_leaf": [1, 2, 4, 8],
            "model__max_features": [0.7, 1.0]
        },
        "n_iter": 20,
    },

    "Gradient Boosting": {
        "pipeline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(random_state=42)),
        ]),
        "params": {
            "model__n_estimators": [50, 100, 200, 300],
            "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
            "model__max_depth": [1, 2, 3, 4],
            "model__min_samples_leaf": [2, 5, 10],
            "model__subsample": [0.7, 0.85, 1.0]
        },
        "n_iter": 20,
    },
}

# Evaluation function

def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # ignore predictions where the actual return is exactly zero.
    # this avoids assigning an arbitrary direction to zero returns.

    nonzero = np.asarray(y_true) != 0

    if nonzero.any():
        direction_accuracy = np.mean(
            np.sign(np.asarray(y_true)[nonzero])
            == np.sign(np.asarray(y_pred)[nonzero])
        ) * 100
    else:
        direction_accuracy = np.nan

    return mae, rmse, direction_accuracy


# Tune models for each instrument

results = []

for symbol in SYMBOLS:

    print(f"\n{'=' * 60}")
    print(f"Tuning models for {symbol}")
    print(f"{'=' * 60}")

    train_path = os.path.join(
        SPLIT_DIR, f"{symbol}_train.csv"
    )

    test_path = os.path.join(
        SPLIT_DIR, f"{symbol}_test.csv"
    )

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"Skipping {symbol}: split files not found.")
        continue

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    # Keep observations in chronological order.

    if "datetime" in train.columns:
        train = train.sort_values("datetime").reset_index(drop=True)
        test = test.sort_values("datetime").reset_index(drop=True)

    required_columns = FEATURES + [TARGET]

    missing_train = set(required_columns) - set(train.columns)
    missing_test = set(required_columns) - set(test.columns)

    if missing_train or missing_test:
        print("Missing columns in training data:", missing_train)
        print("Missing columns in test data:", missing_test)
        continue

    # REMOVE rows with missing target values.
    for col in FEATURES + [TARGET]:

        train[col] = pd.to_numeric(
            train[col],
            errors="coerce"
        )

        test[col] = pd.to_numeric(
            test[col],
            errors="coerce"
        )

    train[FEATURES + [TARGET]] = train[
        FEATURES + [TARGET]
    ].replace([np.inf, -np.inf], np.nan)

    test[FEATURES + [TARGET]] = test[
        FEATURES + [TARGET]
    ].replace([np.inf, -np.inf], np.nan)


    train = train.dropna(subset=[TARGET]).copy()
    test = test.dropna(subset=[TARGET]).copy()

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    if len(train) < 30:
        print(f"Skipping {symbol}: not enough training observations.")
        continue

    # Use up to five chronological validation folds

    n_splits = min(5, max(2, len(train) // 50))
    cv = TimeSeriesSplit(n_splits=n_splits, gap=1)

    # Zero-return baseline.
    baseline_predictions = np.zeros(len(y_test))

    baseline_mae, baseline_rmse, _ = calculate_metrics(
    y_test, baseline_predictions
    )

    baseline_direction = np.nan

    results.append({
        "Symbol": symbol,
        "Model": "Zero-return baseline",
        "Best_Parameters": "None",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "Directional_Accuracy": baseline_direction
    })

    print(
        f"Baseline | MAE: {baseline_mae:.6f}"
        f"| RMSE: {baseline_rmse:.6f}"
    )

    # Tune each canditate model.
    for model_name, config in MODEL_CONFIGS.items():

        print(f"\nTuning {model_name}...")

        search = RandomizedSearchCV(
            estimator=config["pipeline"],
            param_distributions=config["params"],
            n_iter=config["n_iter"],
            scoring="neg_mean_absolute_error",
            cv=cv,
            random_state=42,
            n_jobs=1,
            error_score="raise",
        )

        search.fit(X_train, y_train)

        # Predict only after selecting parameters using training data
        best_model = search.best_estimator_
        predictions = best_model.predict(X_test)

        mae, rmse, direction_accuracy = calculate_metrics(
            y_test, predictions
        )

        results.append({
            "Symbol": symbol,
            "Model": model_name,
            "Best_Parameters": str(search.best_params_),
            "CV_MAE": -search.best_score_,
            "MAE": mae,
            "RMSE": rmse,
            "Directional_Accuracy": direction_accuracy
        })

        print(f"Best parameters: {search.best_params_}")
        print(f"Validation MAE: {-search.best_score_:.6f}")
        print(f"Test MAE: {mae:.6f}")
        print(f"Test RMSE: {rmse:.6f}")
        print(f"Directional accuracy: {direction_accuracy:.2f}%")

# 5. Save and display results

results_df = pd.DataFrame(results)

output_path = os.path.join(
    REPORT_DIR, "tuned_models_comparison_12_features.csv"
)

results_df.to_csv(output_path, index=False)

print("\n\nFINAL RESULTS")
print(
    results_df.sort_values(
        ["Symbol", "MAE"]
    ).to_string(index=False)
)

print(f"\nResults saved to: {output_path}")
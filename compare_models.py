import os
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import mean_absolute_error, mean_squared_error

from config import FEATURES, TARGET


# ==================================================
# 1. PROJECT PATHS
# ==================================================

SPLIT_DIR = "data/splits"
REPORT_DIR = "reports"

RANDOM_STATE = 42

os.makedirs(REPORT_DIR, exist_ok=True)


# ==================================================
# 2. IMPORT OPTIONAL BOOSTING LIBRARIES
# ==================================================

try:
    from xgboost import XGBRegressor

    xgboost_available = True

except ImportError:
    xgboost_available = False
    print("XGBoost unavailable. Install using: pip install xgboost")


try:
    from lightgbm import LGBMRegressor

    lightgbm_available = True

except ImportError:
    lightgbm_available = False
    print("LightGBM unavailable. Install using: pip install lightgbm")


# ==================================================
# 3. DEFINE MACHINE LEARNING MODELS
# ==================================================

models = {
    "Linear Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Ridge Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ]),

    "KNN Regressor": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(n_neighbors=5))
    ]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeRegressor(
            max_depth=5,
            random_state=RANDOM_STATE
        ))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=1
        ))
    ]),

    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE
        ))
    ])
}


# XGBoost
if xgboost_available:
    models["XGBoost"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=1
        ))
    ])


# LightGBM
if lightgbm_available:
    models["LightGBM"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", LGBMRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.05,
            verbosity=-1,
            random_state=RANDOM_STATE,
            n_jobs=1
        ))
    ])


# ==================================================
# 4. EVALUATE MODEL PERFORMANCE
# ==================================================

def evaluate_model(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    # Ignore actual zero returns when calculating direction
    nonzero = y_true != 0

    if nonzero.any():
        direction_accuracy = np.mean(
            np.sign(y_true[nonzero]) ==
            np.sign(y_pred[nonzero])
        ) * 100

    else:
        direction_accuracy = np.nan

    return mae, rmse, direction_accuracy


# ==================================================
# 5. LOAD AND VALIDATE DATA
# ==================================================

def load_dataset(train_path, test_path, symbol):

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    required_columns = ["datetime"] + FEATURES + [TARGET]

    missing_train = set(required_columns) - set(train.columns)
    missing_test = set(required_columns) - set(test.columns)

    if missing_train or missing_test:
        raise ValueError(
            f"Missing columns for {symbol}.\n"
            f"Training: {sorted(missing_train)}\n"
            f"Testing: {sorted(missing_test)}"
        )

    if train.empty or test.empty:
        raise ValueError(f"Empty dataset found for {symbol}.")

    # Convert dates
    train["datetime"] = pd.to_datetime(
        train["datetime"],
        errors="coerce"
    )

    test["datetime"] = pd.to_datetime(
        test["datetime"],
        errors="coerce"
    )

    if train["datetime"].isna().any():
        raise ValueError(f"Invalid training dates for {symbol}.")

    if test["datetime"].isna().any():
        raise ValueError(f"Invalid testing dates for {symbol}.")

    # Sort chronologically
    train = train.sort_values("datetime").reset_index(drop=True)
    test = test.sort_values("datetime").reset_index(drop=True)

    # Check duplicate dates
    if train["datetime"].duplicated().any():
        raise ValueError(f"Duplicate training dates for {symbol}.")

    if test["datetime"].duplicated().any():
        raise ValueError(f"Duplicate testing dates for {symbol}.")

    # Check training and testing separation
    if train["datetime"].max() >= test["datetime"].min():
        raise ValueError(f"Training and testing periods overlap for {symbol}.")

    # Convert features to numeric
    train[FEATURES] = train[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    test[FEATURES] = test[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Replace infinite feature values with missing values
    train[FEATURES] = train[FEATURES].replace(
        [np.inf, -np.inf],
        np.nan
    )

    test[FEATURES] = test[FEATURES].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Convert target to numeric
    train[TARGET] = pd.to_numeric(
        train[TARGET],
        errors="coerce"
    )

    test[TARGET] = pd.to_numeric(
        test[TARGET],
        errors="coerce"
    )

    # Remove rows with missing target values
    train = train.dropna(subset=[TARGET]).copy()
    test = test.dropna(subset=[TARGET]).copy()

    if train.empty or test.empty:
        raise ValueError(f"No valid target values for {symbol}.")

    # Check target values
    if not np.isfinite(train[TARGET].to_numpy()).all():
        raise ValueError(f"Invalid training target values for {symbol}.")

    if not np.isfinite(test[TARGET].to_numpy()).all():
        raise ValueError(f"Invalid testing target values for {symbol}.")

    # Separate features and target after preparation
    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    return X_train, X_test, y_train, y_test


# ==================================================
# 6. RUN MODEL COMPARISON
# ==================================================

results = []

files = [
    file for file in os.listdir(SPLIT_DIR)
    if file.endswith("_train.csv")
]

if not files:
    raise FileNotFoundError(
        f"No training CSV files found in {SPLIT_DIR}"
    )


for train_file in sorted(files):

    symbol = train_file.replace("_train.csv", "")

    test_file = f"{symbol}_test.csv"

    train_path = os.path.join(SPLIT_DIR, train_file)
    test_path = os.path.join(SPLIT_DIR, test_file)

    if not os.path.exists(test_path):
        print(f"Skipping {symbol}: test file not found.")
        continue

    print("\n" + "=" * 60)
    print(f"PROCESSING: {symbol}")
    print("=" * 60)

    try:

        # Load and prepare dataset
        X_train, X_test, y_train, y_test = load_dataset(
            train_path,
            test_path,
            symbol
        )

        print(f"Training rows: {len(X_train)}")
        print(f"Testing rows: {len(X_test)}")

        # ------------------------------------------
        # Zero-return baseline
        # ------------------------------------------

        baseline_predictions = np.zeros(len(y_test))

        baseline_mae, baseline_rmse, baseline_direction = (
            evaluate_model(
                y_test,
                baseline_predictions
            )
        )

        results.append({
            "Instrument": symbol,
            "Model": "Zero-Return Baseline",
            "MAE": baseline_mae,
            "RMSE": baseline_rmse,
            "Direction_Accuracy_%": baseline_direction
        })

        print(
            f"Zero-Return Baseline: "
            f"MAE={baseline_mae:.6f}, "
            f"RMSE={baseline_rmse:.6f}, "
            f"Direction={baseline_direction:.2f}%"
        )

        # ------------------------------------------
        # Train machine learning models
        # ------------------------------------------

        for model_name, model in models.items():

            try:

                print(f"\nTraining {model_name}...")

                # Train model
                model.fit(X_train, y_train)

                # Predict on test data
                predictions = model.predict(X_test)

                # Evaluate predictions
                mae, rmse, direction_accuracy = evaluate_model(
                    y_test,
                    predictions
                )

                results.append({
                    "Instrument": symbol,
                    "Model": model_name,
                    "MAE": mae,
                    "RMSE": rmse,
                    "Direction_Accuracy_%": direction_accuracy
                })

                print(
                    f"{model_name}: "
                    f"MAE={mae:.6f}, "
                    f"RMSE={rmse:.6f}, "
                    f"Direction={direction_accuracy:.2f}%"
                )

            except Exception as error:

                print(
                    f"{model_name} failed for {symbol}: {error}"
                )

    except Exception as error:

        print(f"Failed to process {symbol}: {error}")


# ==================================================
# 7. SAVE RESULTS
# ==================================================

if not results:
    raise RuntimeError("No model evaluation results were generated.")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["Instrument", "MAE"]
).reset_index(drop=True)

output_path = os.path.join(
    REPORT_DIR,
    "all_models_comparison.csv"
)

results_df.to_csv(output_path, index=False)


# ==================================================
# 8. DISPLAY BEST MODEL PER INSTRUMENT
# ==================================================

best_models = results_df.loc[
    results_df.groupby("Instrument")["MAE"].idxmin()
]

print("\n" + "=" * 70)
print("BEST MODEL PER INSTRUMENT (BASED ON MAE)")
print("=" * 70)

print(
    best_models[
        [
            "Instrument",
            "Model",
            "MAE",
            "RMSE",
            "Direction_Accuracy_%"
        ]
    ].to_string(index=False)
)


# ==================================================
# 9. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 70)
print("MODEL COMPARISON RESULTS")
print("=" * 70)

print(results_df.to_string(index=False))

print("\n" + "=" * 70)
print("MODEL COMPARISON COMPLETED")
print("=" * 70)

print(f"Total instruments evaluated: {results_df['Instrument'].nunique()}")
print(f"Total model evaluations: {len(results_df)}")

print(f"\nResults saved to: {output_path}")
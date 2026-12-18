import os
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)
from config import FEATURES, TARGET

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data", "features")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)

INSTRUMENTS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "BTC_USD",
    "ETH_USD",
    "EUR_USD",
    "GBP_USD",
    "XAU_USD"
]


# --------------------------------------------------
# 2. FEATURES AND TARGET
# --------------------------------------------------
# check config.py for the list of features and target variable


# --------------------------------------------------
# 3. MODEL CONFIGURATION
# --------------------------------------------------

# These are example parameters from our earlier
# configuration. Replace them with the actual
# best parameters from your tuning results.

MODEL_CONFIGS = {

    "Ridge": {
        "model": Ridge(
            alpha=1.0
        ),
        "scaling": True
    },

    "Random Forest": {
        "model": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),
        "scaling": False
    },

    "Gradient Boosting": {
        "model": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ),
        "scaling": False
    }
}


# --------------------------------------------------
# 4. MODEL EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_predictions(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    nonzero = y_true != 0

    if nonzero.any():

        direction_accuracy = np.mean(
            np.sign(y_true[nonzero]) ==
            np.sign(y_pred[nonzero])
        ) * 100

    else:
        direction_accuracy = np.nan

    return mae, rmse, direction_accuracy


# --------------------------------------------------
# 5. CREATE MODEL PIPELINE
# --------------------------------------------------

def create_pipeline(model, scaling):

    steps = [

        ("imputer", SimpleImputer(
            strategy="median"
        ))

    ]

    if scaling:

        steps.append(
            ("scaler", StandardScaler())
        )

    steps.append(
        ("model", clone(model))
    )

    return Pipeline(steps)


# --------------------------------------------------
# 6. WALK-FORWARD VALIDATION
# --------------------------------------------------

all_results = []

tscv = TimeSeriesSplit(
    n_splits=4,
    gap=1
)


for instrument in INSTRUMENTS:

    print("\n" + "=" * 60)
    print(f"Processing: {instrument}")
    print("=" * 60)

    # ----------------------------------------------
    # Load dataset
    # ----------------------------------------------

    file_path = os.path.join(
        DATA_DIR,
        f"{instrument}.csv"
    )

    if not os.path.exists(file_path):

        print(f"File not found: {file_path}")
        continue

    df = pd.read_csv(file_path)

    # ----------------------------------------------
    # Validate columns
    # ----------------------------------------------

    required_columns = [
        "datetime"
    ] + FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        print(
            f"Missing columns in {instrument}: "
            f"{missing_columns}"
        )

        continue

    # ----------------------------------------------
    # Sort chronologically
    # ----------------------------------------------

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["datetime"]
    )

    df = df.sort_values(
        "datetime"
    ).reset_index(drop=True)

    # ----------------------------------------------
    # Select required columns
    # ----------------------------------------------

    df = df[FEATURES + [TARGET]].copy()

    # Ensure numeric values
    for col in FEATURES + [TARGET]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df[FEATURES + [TARGET]] = df[FEATURES + [TARGET]].replace(
    [np.inf, -np.inf],
    np.nan
)

    # Remove rows with missing target
    df = df.dropna(
        subset=[TARGET]
    ).reset_index(drop=True)

    # ----------------------------------------------
    # Prepare X and y
    # ----------------------------------------------

    X = df[FEATURES]
    y = df[TARGET]

    if len(df) < 10:

        print("Not enough observations.")
        continue

    if X.shape[1] == 0:

        print("No features available.")
        continue

    print(f"Dataset shape: {df.shape}")
    print(f"Features: {X.shape[1]}")
    print(f"Observations: {len(df)}")

    # ----------------------------------------------
    # Walk-forward splits
    # ----------------------------------------------

    for fold, (train_idx, test_idx) in enumerate(
        tscv.split(X),
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        print(f"\nFold {fold}")

        # ------------------------------------------
        # Zero-return baseline
        # ------------------------------------------

        baseline_predictions = np.zeros(
            len(y_test)
        )

        baseline_mae, baseline_rmse, _ = (
            evaluate_predictions(
                y_test.to_numpy(),
                baseline_predictions
            )
        )

        all_results.append({

            "Instrument": instrument,
            "Fold": fold,
            "Model": "Zero Baseline",
            "MAE": baseline_mae,
            "RMSE": baseline_rmse,
            "Direction_Accuracy": np.nan

        })

        # ------------------------------------------
        # Train and evaluate models
        # ------------------------------------------

        for model_name, config in MODEL_CONFIGS.items():

            model = create_pipeline(
                config["model"],
                config["scaling"]
            )

            # Train
            model.fit(
                X_train,
                y_train
            )

            # Predict
            predictions = model.predict(
                X_test
            )

            # Evaluate
            mae, rmse, direction_accuracy = (
                evaluate_predictions(
                    y_test.to_numpy(),
                    predictions
                )
            )

            all_results.append({

                "Instrument": instrument,
                "Fold": fold,
                "Model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "Direction_Accuracy": direction_accuracy

            })

            print(
                f"{model_name}: "
                f"MAE={mae:.6f}, "
                f"RMSE={rmse:.6f}, "
                f"Direction={direction_accuracy:.2f}%"
            )


# --------------------------------------------------
# 7. SAVE FOLD RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

if results_df.empty:

    print("\nNo results generated.")
    print("Check the file paths and feature columns.")

    raise SystemExit(1)


results_path = os.path.join(
    REPORT_DIR,
    "walk_forward_results_final.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print("\nWalk-forward results saved!")
print(results_path)


# --------------------------------------------------
# 8. CREATE SUMMARY
# --------------------------------------------------

summary = (

    results_df
    .groupby(
        ["Instrument", "Model"]
    )
    .agg({

        "MAE": "mean",
        "RMSE": "mean",
        "Direction_Accuracy": "mean"

    })
    .reset_index()

)


# --------------------------------------------------
# 9. COMPARE AGAINST BASELINE
# --------------------------------------------------

baseline = (

    summary[
        summary["Model"] == "Zero Baseline"
    ][
        ["Instrument", "MAE"]
    ]

    .rename(
        columns={
            "MAE": "Baseline_MAE"
        }
    )

)

summary = summary.merge(
    baseline,
    on="Instrument",
    how="left"
)

summary["Beats_Baseline"] = (
    summary["MAE"] < summary["Baseline_MAE"]
)

summary["MAE_Improvement"] = (
    summary["Baseline_MAE"] - summary["MAE"]
)


# --------------------------------------------------
# 10. SAVE SUMMARY
# --------------------------------------------------

summary_path = os.path.join(
    REPORT_DIR,
    "walk_forward_summary_final.csv"
)

summary.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 70)
print("WALK-FORWARD VALIDATION SUMMARY")
print("=" * 70)

print(
    summary.to_string(
        index=False
    )
)

print("\nSummary saved!")
print(summary_path)

print("\nWalk-forward validation completed!")
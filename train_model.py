import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from config import FEATURES, TARGET


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SPLIT_FOLDER = os.path.join(
    BASE_DIR, "data", "splits"
)

REPORT_FOLDER = os.path.join(
    BASE_DIR, "reports"
)

os.makedirs(REPORT_FOLDER, exist_ok=True)


# --------------------------------------------------
# 2. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_predictions(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = mean_absolute_error(
        y_true, y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    # Directional accuracy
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
# 3. CREATE RANDOM FOREST PIPELINE
# --------------------------------------------------

model = Pipeline([

    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "regressor",
        RandomForestRegressor(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        )
    )

])


# --------------------------------------------------
# 4. TRAIN AND EVALUATE EACH INSTRUMENT
# --------------------------------------------------

results = []

for filename in sorted(os.listdir(SPLIT_FOLDER)):

    if not filename.endswith("_train.csv"):
        continue

    symbol = filename.replace("_train.csv", "")

    print("\n" + "=" * 60)
    print(f"Processing: {symbol}")
    print("=" * 60)

    train_path = os.path.join(
        SPLIT_FOLDER, filename
    )

    test_path = os.path.join(
        SPLIT_FOLDER, f"{symbol}_test.csv"
    )

    if not os.path.exists(test_path):

        print("Test file not found. Skipping.")
        continue

    # ----------------------------------------------
    # Load datasets
    # ----------------------------------------------

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # ----------------------------------------------
    # Validate required columns
    # ----------------------------------------------

    required_columns = FEATURES + [TARGET]

    missing_train = [
        col for col in required_columns
        if col not in train_df.columns
    ]

    missing_test = [
        col for col in required_columns
        if col not in test_df.columns
    ]

    if missing_train or missing_test:

        print("Missing training columns:", missing_train)
        print("Missing testing columns:", missing_test)

        continue

    # ----------------------------------------------
    # Ensure chronological order
    # ----------------------------------------------

    if "datetime" in train_df.columns:

        train_df["datetime"] = pd.to_datetime(
            train_df["datetime"],
            errors="coerce"
        )

        test_df["datetime"] = pd.to_datetime(
            test_df["datetime"],
            errors="coerce"
        )

        train_df = train_df.sort_values(
            "datetime"
        ).reset_index(drop=True)

        test_df = test_df.sort_values(
            "datetime"
        ).reset_index(drop=True)

    # ----------------------------------------------
    # Convert columns to numeric
    # ----------------------------------------------

    for col in FEATURES + [TARGET]:

        train_df[col] = pd.to_numeric(
            train_df[col],
            errors="coerce"
        )

        test_df[col] = pd.to_numeric(
            test_df[col],
            errors="coerce"
        )

    # Replace infinite values
    train_df[FEATURES + [TARGET]] = train_df[
        FEATURES + [TARGET]
    ].replace([np.inf, -np.inf], np.nan)

    test_df[FEATURES + [TARGET]] = test_df[
        FEATURES + [TARGET]
    ].replace([np.inf, -np.inf], np.nan)

    # Remove rows with missing target
    train_df = train_df.dropna(
        subset=[TARGET]
    ).copy()

    test_df = test_df.dropna(
        subset=[TARGET]
    ).copy()

    if len(train_df) < 30 or len(test_df) == 0:

        print("Insufficient training or testing data.")
        continue

    # ----------------------------------------------
    # Separate features and target
    # ----------------------------------------------

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    print("Training observations:", len(X_train))
    print("Testing observations:", len(X_test))

    # ----------------------------------------------
    # Zero-return baseline
    # ----------------------------------------------

    baseline_predictions = np.zeros(
        len(y_test)
    )

    baseline_mae, baseline_rmse, _ = (
        evaluate_predictions(
            y_test,
            baseline_predictions
        )
    )

    baseline_direction = np.nan

    # ----------------------------------------------
    # Train Random Forest
    # ----------------------------------------------

    model.fit(
        X_train,
        y_train
    )

    # ----------------------------------------------
    # Make predictions
    # ----------------------------------------------

    predictions = model.predict(
        X_test
    )

    # ----------------------------------------------
    # Evaluate Random Forest
    # ----------------------------------------------

    model_mae, model_rmse, model_direction = (
        evaluate_predictions(
            y_test,
            predictions
        )
    )

    # ----------------------------------------------
    # Store results
    # ----------------------------------------------

    results.append({

        "Instrument": symbol,

        "Baseline_MAE": baseline_mae,
        "RandomForest_MAE": model_mae,

        "Baseline_RMSE": baseline_rmse,
        "RandomForest_RMSE": model_rmse,

        "Baseline_Direction_%": baseline_direction,
        "RandomForest_Direction_%": model_direction,

        "Beats_Baseline": model_mae < baseline_mae

    })

    print(f"\nRandom Forest Results for {symbol}")

    print(f"Baseline MAE: {baseline_mae:.6f}")
    print(f"Random Forest MAE: {model_mae:.6f}")

    print(f"Baseline RMSE: {baseline_rmse:.6f}")
    print(f"Random Forest RMSE: {model_rmse:.6f}")

    print(f"Directional Accuracy: {model_direction:.2f}%")

    print(
        "Beats Baseline:",
        model_mae < baseline_mae
    )


# --------------------------------------------------
# 5. SAVE AND DISPLAY RESULTS
# --------------------------------------------------

if results:

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "RandomForest_MAE"
    )

    output_path = os.path.join(
        REPORT_FOLDER,
        "random_forest_experiment.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("RANDOM FOREST MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df.round(6).to_string(index=False)
    )

    print(f"\nResults saved to: {output_path}")

else:

    print("\nNo results generated.")
    print("Check your data/splits folder and CSV files.")

print("\nTraining and evaluation completed!")
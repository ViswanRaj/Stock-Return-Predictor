from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error

from config import FEATURES, TARGET


# ==================================================
# 1. PROJECT PATHS AND SETTINGS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FOLDER = BASE_DIR / "data" / "splits"
REPORT_FOLDER = BASE_DIR / "reports"

REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

N_SPLITS = 4
N_REPEATS = 10
RANDOM_STATE = 42

CORRELATION_THRESHOLD = 0.90


# ==================================================
# 2. LOAD AND VALIDATE TRAINING DATA
# ==================================================

def load_training_data(file_path):

    df = pd.read_csv(file_path)

    # Check required columns
    required_columns = FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Sort chronologically when datetime is available
    if "datetime" in df.columns:

        df["datetime"] = pd.to_datetime(
            df["datetime"],
            errors="coerce"
        )

        df = df.dropna(
            subset=["datetime"]
        )

        df = df.sort_values(
            "datetime"
        )

    # Keep only the model features and target
    df = df[FEATURES + [TARGET]].copy()

    # Convert all columns to numeric
    for col in FEATURES + [TARGET]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Replace infinite values
    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove rows with missing target
    df = df.dropna(
        subset=[TARGET]
    )

    # Reset index
    df = df.reset_index(drop=True)

    if len(df) < 50:
        raise ValueError(
            "Not enough valid training observations."
        )

    return df


# ==================================================
# 3. CORRELATION ANALYSIS
# ==================================================

def analyze_correlations(df, instrument):

    X = df[FEATURES]
    y = df[TARGET]

    pearson_values = X.corrwith(
        y,
        method="pearson"
    )

    spearman_values = X.corrwith(
        y,
        method="spearman"
    )

    correlation_df = pd.DataFrame({
        "Instrument": instrument,
        "Feature": FEATURES,
        "Pearson_Correlation": [
            pearson_values.get(feature, np.nan)
            for feature in FEATURES
        ],
        "Spearman_Correlation": [
            spearman_values.get(feature, np.nan)
            for feature in FEATURES
        ]
    })

    correlation_df["Absolute_Pearson"] = (
        correlation_df["Pearson_Correlation"].abs()
    )

    correlation_df["Absolute_Spearman"] = (
        correlation_df["Spearman_Correlation"].abs()
    )

    return correlation_df


# ==================================================
# 4. FEATURE REDUNDANCY ANALYSIS
# ==================================================

def analyze_feature_redundancy(df, instrument):

    correlation_matrix = df[FEATURES].corr()

    redundancy_results = []

    for i in range(len(FEATURES)):

        for j in range(i + 1, len(FEATURES)):

            feature_1 = FEATURES[i]
            feature_2 = FEATURES[j]

            correlation = correlation_matrix.loc[
                feature_1,
                feature_2
            ]

            if pd.notna(correlation):

                if abs(correlation) >= CORRELATION_THRESHOLD:

                    redundancy_results.append({
                        "Instrument": instrument,
                        "Feature_1": feature_1,
                        "Feature_2": feature_2,
                        "Correlation": correlation,
                        "Absolute_Correlation": abs(correlation)
                    })

    return redundancy_results


# ==================================================
# 5. CREATE MODEL PIPELINE
# ==================================================

def create_model():

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "model",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=5,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])

    return model


# ==================================================
# 6. TIME-AWARE PERMUTATION IMPORTANCE
# ==================================================

def analyze_feature_importance(df, instrument):

    X = df[FEATURES]
    y = df[TARGET]

    time_split = TimeSeriesSplit(
        n_splits=N_SPLITS
    )

    fold_results = []

    for fold, (train_index, validation_index) in enumerate(
        time_split.split(X),
        start=1
    ):

        X_train = X.iloc[train_index]
        X_validation = X.iloc[validation_index]

        y_train = y.iloc[train_index]
        y_validation = y.iloc[validation_index]

        # Create a fresh model for each fold
        model = create_model()

        # Train using earlier observations
        model.fit(
            X_train,
            y_train
        )

        # Predict later observations
        predictions = model.predict(
            X_validation
        )

        model_mae = mean_absolute_error(
            y_validation,
            predictions
        )

        # Zero-return baseline
        baseline_predictions = np.zeros(
            len(y_validation)
        )

        baseline_mae = mean_absolute_error(
            y_validation,
            baseline_predictions
        )

        # Calculate permutation importance
        importance = permutation_importance(
            estimator=model,
            X=X_validation,
            y=y_validation,
            scoring="neg_mean_absolute_error",
            n_repeats=N_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        for index, feature in enumerate(FEATURES):

            fold_results.append({
                "Instrument": instrument,
                "Fold": fold,
                "Feature": feature,
                "Importance_Mean": importance.importances_mean[index],
                "Importance_Std": importance.importances_std[index],
                "Model_MAE": model_mae,
                "Baseline_MAE": baseline_mae
            })

        print(
            f"Fold {fold}: "
            f"Model MAE = {model_mae:.6f}, "
            f"Baseline MAE = {baseline_mae:.6f}"
        )

    fold_df = pd.DataFrame(fold_results)

    # Aggregate feature importance across folds
    summary_df = (
        fold_df
        .groupby(
            ["Instrument", "Feature"],
            as_index=False
        )
        .agg(
            Mean_Importance=(
                "Importance_Mean",
                "mean"
            ),
            Importance_Std=(
                "Importance_Mean",
                "std"
            ),
            Mean_Importance_Uncertainty=(
                "Importance_Std",
                "mean"
            )
        )
    )

    # Rank features within each instrument
    summary_df["Importance_Rank"] = (
        summary_df
        .groupby("Instrument")["Mean_Importance"]
        .rank(
            ascending=False,
            method="min"
        )
    )

    return fold_df, summary_df


# ==================================================
# 7. PROCESS ALL TRAINING DATASETS
# ==================================================

def main():

    if not INPUT_FOLDER.exists():

        raise FileNotFoundError(
            f"Training data folder not found: {INPUT_FOLDER}"
        )

    training_files = sorted(
        INPUT_FOLDER.glob("*_train.csv")
    )

    if not training_files:

        print("No training CSV files found.")

        return

    all_correlations = []
    all_redundancy = []
    all_fold_importance = []
    all_importance_summary = []

    successful_files = 0
    failed_files = 0

    print("\n" + "=" * 65)
    print("FEATURE ANALYSIS STARTED")
    print("=" * 65)

    print("Training datasets found:", len(training_files))
    print("Features:", FEATURES)
    print("Target:", TARGET)

    # --------------------------------------------------
    # Process each instrument
    # --------------------------------------------------

    for file_path in training_files:

        instrument = file_path.stem.replace(
            "_train",
            ""
        )

        print("\n" + "=" * 65)
        print(f"Analyzing: {instrument}")
        print("=" * 65)

        try:

            # Load training data only
            df = load_training_data(
                file_path
            )

            print("Training observations:", len(df))

            # 1. Correlation analysis
            correlation_df = analyze_correlations(
                df,
                instrument
            )

            all_correlations.append(
                correlation_df
            )

            # 2. Feature redundancy analysis
            redundancy_results = analyze_feature_redundancy(
                df,
                instrument
            )

            all_redundancy.extend(
                redundancy_results
            )

            # 3. Time-aware feature importance
            fold_df, importance_summary = analyze_feature_importance(
                df,
                instrument
            )

            all_fold_importance.append(
                fold_df
            )

            all_importance_summary.append(
                importance_summary
            )

            successful_files += 1

            print("\nTop features by permutation importance:")

            print(
                importance_summary
                .sort_values(
                    "Mean_Importance",
                    ascending=False
                )
                .head(5)
                .to_string(index=False)
            )

        except Exception as error:

            failed_files += 1

            print(
                f"ERROR analyzing {instrument}: {error}"
            )

    # ==================================================
    # 8. SAVE ANALYSIS REPORTS
    # ==================================================

    if successful_files == 0:

        print("\nNo datasets were successfully analyzed.")
        return

    # Correlation report
    correlations_output = pd.concat(
        all_correlations,
        ignore_index=True
    )

    correlations_output.to_csv(
        REPORT_FOLDER / "feature_correlations.csv",
        index=False
    )

    # Feature redundancy report
    if all_redundancy:

        redundancy_output = pd.DataFrame(
            all_redundancy
        )

    else:

        redundancy_output = pd.DataFrame(
            columns=[
                "Instrument",
                "Feature_1",
                "Feature_2",
                "Correlation",
                "Absolute_Correlation"
            ]
        )

    redundancy_output.to_csv(
        REPORT_FOLDER / "feature_redundancy.csv",
        index=False
    )

    # Feature importance by fold
    fold_importance_output = pd.concat(
        all_fold_importance,
        ignore_index=True
    )

    fold_importance_output.to_csv(
        REPORT_FOLDER / "feature_importance_by_fold.csv",
        index=False
    )

    # Aggregated feature importance
    importance_output = pd.concat(
        all_importance_summary,
        ignore_index=True
    )

    importance_output.to_csv(
        REPORT_FOLDER / "feature_importance_summary.csv",
        index=False
    )

    # ==================================================
    # 9. FINAL SUMMARY
    # ==================================================

    print("\n" + "=" * 65)
    print("FEATURE ANALYSIS COMPLETED")
    print("=" * 65)

    print("Successful datasets:", successful_files)
    print("Failed datasets:", failed_files)

    print("\nReports saved in:")

    print(
        REPORT_FOLDER / "feature_correlations.csv"
    )

    print(
        REPORT_FOLDER / "feature_redundancy.csv"
    )

    print(
        REPORT_FOLDER / "feature_importance_by_fold.csv"
    )

    print(
        REPORT_FOLDER / "feature_importance_summary.csv"
    )

    print("\n" + "=" * 65)


# ==================================================
# 10. RUN SCRIPT
# ==================================================

if __name__ == "__main__":
    main()
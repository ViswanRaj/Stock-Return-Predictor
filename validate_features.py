from pathlib import Path

import numpy as np
import pandas as pd

from config import FEATURES, TARGET


# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
FEATURE_FOLDER = BASE_DIR / "data" / "features"


# ==================================================
# 2. VALIDATE A SINGLE DATASET
# ==================================================

def validate_dataset(file_path):

    print("\n" + "=" * 60)
    print(f"INSTRUMENT: {file_path.stem}")
    print("=" * 60)

    try:
        # Load dataset
        df = pd.read_csv(file_path)

        print(f"Dataset shape: {df.shape}")

        # ------------------------------------------
        # Check whether the dataset is empty
        # ------------------------------------------

        if df.empty:
            print("ERROR: Dataset is empty.")
            return False

        # ------------------------------------------
        # Check required columns
        # ------------------------------------------

        required_columns = [
            "datetime",
            "close",
            *FEATURES,
            TARGET
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            print("Missing columns:", missing_columns)
            return False

        # ------------------------------------------
        # Check missing values
        # ------------------------------------------

        missing_values = df.isnull().sum().sum()

        print(f"Missing values: {missing_values}")

        # ------------------------------------------
        # Check numeric columns
        # ------------------------------------------

        numeric_columns = ["close", *FEATURES, TARGET]

        numeric_data = df[numeric_columns].apply(
            pd.to_numeric,
            errors="coerce"
        )

        non_numeric_values = (
            numeric_data.isnull().sum().sum()
            - df[numeric_columns].isnull().sum().sum()
        )

        print(f"Non-numeric values: {non_numeric_values}")

        # ------------------------------------------
        # Check infinite values
        # ------------------------------------------

        infinite_values = np.isinf(
            numeric_data.to_numpy(dtype=float)
        ).sum()

        print(f"Infinite values: {infinite_values}")

        # ------------------------------------------
        # Check datetime values
        # ------------------------------------------

        dates = pd.to_datetime(
            df["datetime"],
            errors="coerce"
        )

        invalid_dates = dates.isnull().sum()
        duplicate_dates = dates.duplicated().sum()
        chronological_order = dates.is_monotonic_increasing

        print(f"Invalid dates: {invalid_dates}")
        print(f"Duplicate timestamps: {duplicate_dates}")
        print(f"Chronological order: {chronological_order}")

        # ------------------------------------------
        # Check closing prices
        # ------------------------------------------

        close_prices = pd.to_numeric(
            df["close"],
            errors="coerce"
        )

        invalid_close_prices = (
            close_prices.isna() | (close_prices <= 0)
        ).sum()

        print(f"Invalid closing prices: {invalid_close_prices}")

        # ------------------------------------------
        # Target statistics
        # ------------------------------------------

        print("\nTarget statistics:")

        print(
            numeric_data[TARGET].describe().round(6)
        )

        # ------------------------------------------
        # Feature statistics
        # ------------------------------------------

        print("\nFeature statistics:")

        print(
            numeric_data[FEATURES].describe().round(6)
        )

        # ------------------------------------------
        # Display sample records
        # ------------------------------------------

        print("\nSample records:")

        sample_data = df[
            [
                "datetime",
                "close",
                "Daily_Return",
                TARGET
            ]
        ].head(3)

        print(sample_data.to_string(index=False))

        # ------------------------------------------
        # Final validation
        # ------------------------------------------

        validation_passed = (
            missing_values == 0
            and non_numeric_values == 0
            and infinite_values == 0
            and invalid_dates == 0
            and duplicate_dates == 0
            and chronological_order
            and invalid_close_prices == 0
        )

        if validation_passed:
            print("\nRESULT: PASSED")
        else:
            print("\nRESULT: FAILED")

        return validation_passed

    except Exception as error:
        print(f"\nERROR validating {file_path.name}: {error}")
        return False


# ==================================================
# 3. VALIDATE ALL FEATURE DATASETS
# ==================================================

def main():

    print("\n" + "=" * 60)
    print("STOCK RETURN PREDICTOR")
    print("FEATURE DATA VALIDATION")
    print("=" * 60)

    # Check feature folder
    if not FEATURE_FOLDER.exists():
        print(f"\nERROR: Feature folder not found: {FEATURE_FOLDER}")
        return

    # Find CSV files
    csv_files = sorted(FEATURE_FOLDER.glob("*.csv"))

    if not csv_files:
        print("\nERROR: No CSV files found in data/features.")
        return

    passed_count = 0
    failed_count = 0

    # Validate each dataset
    for file_path in csv_files:

        result = validate_dataset(file_path)

        if result:
            passed_count += 1
        else:
            failed_count += 1

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 60)

    print(f"Total datasets: {len(csv_files)}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {failed_count}")

    print("\nValidation completed.")


# ==================================================
# 4. EXECUTION
# ==================================================

if __name__ == "__main__":
    main()
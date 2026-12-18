from pathlib import Path

import numpy as np
import pandas as pd

from config import FEATURES, TARGET


# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FOLDER = BASE_DIR / "data" / "processed"
OUTPUT_FOLDER = BASE_DIR / "data" / "features"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. CREATE FEATURES
# ==================================================

def create_features(df):

    # Work on a copy of the original dataset
    df = df.copy()

    # --------------------------------------------------
    # A. Validate required columns
    # --------------------------------------------------

    required_columns = [
        "datetime",
        "high",
        "low",
        "close"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # --------------------------------------------------
    # B. Clean and sort the data
    # --------------------------------------------------

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        errors="coerce"
    )

    df = df.dropna(subset=["datetime"])

    df = df.sort_values(
        "datetime"
    ).reset_index(drop=True)

    # Remove duplicate timestamps
    df = df.drop_duplicates(
        subset=["datetime"],
        keep="last"
    ).reset_index(drop=True)

    # Convert price columns to numeric
    price_columns = ["high", "low", "close"]

    for col in price_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Replace infinite values
    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Invalid or zero closing prices cannot be used
    df.loc[df["close"] <= 0, "close"] = np.nan

    # Remove rows without valid prices
    df = df.dropna(
        subset=["high", "low", "close"]
    ).reset_index(drop=True)

    if len(df) < 25:
        raise ValueError(
            "Not enough valid observations to calculate features."
        )

    # --------------------------------------------------
    # C. Daily return
    # --------------------------------------------------

    df["Daily_Return"] = (
        df["close"].pct_change(fill_method=None)
    )

    # --------------------------------------------------
    # D. Previous-period returns
    # --------------------------------------------------

    df["Return_Lag_1"] = (
        df["Daily_Return"].shift(1)
    )

    df["Return_Lag_2"] = (
        df["Daily_Return"].shift(2)
    )

    df["Return_Lag_5"] = (
        df["Daily_Return"].shift(5)
    )

    # --------------------------------------------------
    # E. Moving average ratios
    # --------------------------------------------------

    for window in [5, 10, 20]:

        moving_average = (
            df["close"]
            .rolling(window=window)
            .mean()
        )

        df[f"MA_{window}_Ratio"] = (
            df["close"] / moving_average
        ) - 1

    # --------------------------------------------------
    # F. Rolling volatility
    # --------------------------------------------------

    for window in [5, 10]:

        df[f"Volatility_{window}"] = (
            df["Daily_Return"]
            .rolling(window=window)
            .std()
        )

    # --------------------------------------------------
    # G. Momentum
    # --------------------------------------------------

    for window in [5, 10]:

        df[f"Momentum_{window}"] = (
            df["close"].pct_change(
                periods=window,
                fill_method=None
            )
        )

    # --------------------------------------------------
    # H. Intraperiod price range
    # --------------------------------------------------

    df["Daily_Range"] = (
        (df["high"] - df["low"]) / df["close"]
    )

    # --------------------------------------------------
    # I. Optional volume features
    # --------------------------------------------------

    if "volume" in df.columns:

        df["volume"] = pd.to_numeric(
            df["volume"],
            errors="coerce"
        )

        df["Volume_Change"] = (
            df["volume"].pct_change(
                fill_method=None
            )
        )

        volume_average = (
            df["volume"]
            .rolling(window=5)
            .mean()
        )

        df["Volume_Ratio"] = (
            df["volume"] / volume_average
        ) - 1

    # --------------------------------------------------
    # J. Target variable
    # --------------------------------------------------

    # Predict the return of the next observation
    df[TARGET] = (
        df["close"].shift(-1) / df["close"]
    ) - 1

    # --------------------------------------------------
    # K. Handle invalid values
    # --------------------------------------------------

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Keep only rows with valid model features and target
    df = df.dropna(
        subset=FEATURES + [TARGET]
    ).reset_index(drop=True)

    return df


# ==================================================
# 3. PROCESS ALL INSTRUMENT DATASETS
# ==================================================

def main():

    if not INPUT_FOLDER.exists():

        raise FileNotFoundError(
            f"Input folder not found: {INPUT_FOLDER}"
        )

    csv_files = sorted(
        INPUT_FOLDER.glob("*.csv")
    )

    if not csv_files:

        print("No CSV files found in the processed folder.")

        return

    successful_files = 0
    failed_files = 0

    for file_path in csv_files:

        print("\n" + "=" * 55)
        print(f"Processing: {file_path.name}")
        print("=" * 55)

        try:

            # Load processed dataset
            df = pd.read_csv(file_path)

            original_rows = len(df)

            # Generate features
            featured_df = create_features(df)

            if featured_df.empty:

                print("No valid rows remaining. Skipping.")

                failed_files += 1
                continue

            # Verify expected model columns
            missing_features = [
                col for col in FEATURES + [TARGET]
                if col not in featured_df.columns
            ]

            if missing_features:

                raise ValueError(
                    f"Missing generated columns: {missing_features}"
                )

            # Save engineered dataset
            output_path = (
                OUTPUT_FOLDER / file_path.name
            )

            featured_df.to_csv(
                output_path,
                index=False
            )

            successful_files += 1

            # Display processing summary
            print("Original rows:", original_rows)

            print(
                "Rows after feature engineering:",
                len(featured_df)
            )

            print(
                "Rows removed:",
                original_rows - len(featured_df)
            )

            print(
                "Model features:",
                FEATURES
            )

            print("Target:", TARGET)

            print("Saved to:", output_path)

        except Exception as error:

            failed_files += 1

            print(
                f"ERROR processing {file_path.name}: {error}"
            )

    # --------------------------------------------------
    # Final summary
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 55)

    print("Successful files:", successful_files)
    print("Failed files:", failed_files)

    print("Output folder:", OUTPUT_FOLDER)


# ==================================================
# 4. RUN SCRIPT
# ==================================================

if __name__ == "__main__":
    main()
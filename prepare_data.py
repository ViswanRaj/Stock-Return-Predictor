from pathlib import Path
import pandas as pd
from config import FEATURES, TARGET

# 1. Define folders
BASE_DIR = Path(__file__).resolve().parent

FEATURE_FOLDER = BASE_DIR / "data" / "features"
OUTPUT_FOLDER = BASE_DIR / "data" / "splits"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# 2. Define input features
# removed it

# 3. Process every instrument
for file_path in sorted(FEATURE_FOLDER.glob("*.csv")):

    print(f"\nProcessing {file_path.stem}")

    df = pd.read_csv(file_path)

    required_columns = ["datetime"] + FEATURES + [TARGET]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        print(f"Skipping {file_path.stem}: missing columns {missing}")
        continue

    # Ensure observations are ordered by time
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    # Add volume features for instruments that have volume
    features = FEATURES.copy()

    #if "volume" in df.columns:
     #   features.extend([
       #     "Volume_Change",
        #    "Volume_Ratio"
        #])

    # 4. Separate inputs and target
    X = df[FEATURES]
    y = df[TARGET]

    # 5. Split chronologically (80% train, 20% test)
    split_index = int(len(df) * 0.80)

    X_train = X.iloc[:split_index - 1]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index - 1]
    y_test = y.iloc[split_index:]

    # 6. Save training data
    train_df = pd.concat(
        [
            df.iloc[:split_index - 1][["datetime"]],
            X_train,
            y_train.rename(TARGET)
        ],
        axis=1
    )

    # 7. Save testing data
    test_df = pd.concat(
        [
            df.iloc[split_index:][["datetime"]],
            X_test,
            y_test.rename(TARGET)
        ],
        axis=1
    )

    train_df.to_csv(
        OUTPUT_FOLDER / f"{file_path.stem}_train.csv",
        index=False
    )

    test_df.to_csv(
        OUTPUT_FOLDER / f"{file_path.stem}_test.csv",
        index=False
    )

    # 8. Report the split
    print("Total observations:", len(df))
    print("Training rows:", len(train_df))
    print("Testing rows:", len(test_df))

    print(
        "Training dates:",
        train_df["datetime"].min(),
        "to",
        train_df["datetime"].max()
    )

print("\nAll datasets prepared successfully!")
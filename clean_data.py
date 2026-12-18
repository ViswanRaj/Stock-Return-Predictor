from pathlib import Path
import pandas as pd

RAW_FOLDER = Path("data/raw")
PROCESSED_FOLDER = Path("data/processed")

PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)

for file_path in sorted(RAW_FOLDER.glob("*.csv")):

    print(f"\nProcessing {file_path.name}")

    df = pd.read_csv(file_path)

    # Convert datas into datetime format
    df["datetime"] = pd.to_datetime(
        df["datetime"], errors="coerce"
    )

    # Remove invalid dates
    df = df.dropna(subset=["datetime"])

    # Sort observations chronologically
    df = df.sort_values("datetime")

    # Count duplicate dates before removing them
    duplicates = df.duplicated(
        subset=["datetime"], keep="last"
    ).sum()

    # Keep the last observation for each date
    df = df.drop_duplicates(
        subset=["datetime"], keep="last"
    )

    # Save cleaned data
    output_path = PROCESSED_FOLDER / file_path.name
    df.to_csv(output_path, index=False)

    print("Rows after cleaning:", len(df))
    print("Duplicate dates removed:", duplicates)
    print("Saved to:", output_path)
from pathlib import Path
import pandas as pd

DATA_FOLDER = Path("data/raw")

for file_path in sorted(DATA_FOLDER.glob("*.csv")):
    print("\n" + "=" * 60)
    print(f"FILE: {file_path.name}")
    print("=" * 60)

    df = pd.read_csv(file_path)

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(
            df["datetime"], errors="coerce"
        )

        print("Date range:",
              df["datetime"].min(),
              "to",
              df["datetime"].max())

        print("Invalid dates:", df["datetime"].isna().sum())
        print("Duplicate dates:", df["datetime"].duplicated().sum())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))
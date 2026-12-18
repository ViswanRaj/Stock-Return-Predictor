import pandas as pd

file_path = "data/splits/AAPL_train.csv"

df = pd.read_csv(file_path)

print("Columns in CSV:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nData shape:", df.shape)

print("\nTarget column check:")
print("Next_Period_Return" in df.columns)

if "Next_Period_Return" in df.columns:
    print("\nTarget shape:", df["Next_Period_Return"].shape)
    print(df["Next_Period_Return"].head())
    
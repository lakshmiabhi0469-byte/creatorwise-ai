import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
file_path = BASE_DIR / "data" / "raw" / "influencer_profiles.xlsx"

df = pd.read_excel(file_path, engine="openpyxl")

print("=" * 55)
print("CREATORWISE AI - INFLUENCER DATASET SUMMARY")
print("=" * 55)

print("\nTotal Rows:", len(df))
print("Total Columns:", len(df.columns))

print("\nCOLUMN NAMES:")
for i, col in enumerate(df.columns, 1):
    print(f"{i}. {col}")

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nDUPLICATE ROWS:", df.duplicated().sum())

print("\nInspection completed successfully!")
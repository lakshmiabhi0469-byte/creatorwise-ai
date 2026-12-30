import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = BASE_DIR / "data/raw/products.csv"

df = pd.read_csv(input_path)

print("=" * 55)
print("CREATORWISE AI - PRODUCT DATASET")
print("=" * 55)

print("Total Products:", len(df))
print("Total Columns:", len(df.columns))
print("Missing Values:", df.isna().sum().sum())
print("Duplicate IDs:", df["product_id"].duplicated().sum())

print("\nPRODUCT DETAILS")
print("-" * 55)
print(df.to_string(index=False))

print("\nProduct inspection completed!")
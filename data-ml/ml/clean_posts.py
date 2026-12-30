import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = BASE_DIR / "data" / "processed" / "posts_extracted.csv"
output_path = BASE_DIR / "data" / "processed" / "posts_cleaned.csv"

df = pd.read_csv(input_path)

print("=" * 55)
print("CREATORWISE AI - POST DATA CLEANING")
print("=" * 55)

original = len(df)

# Convert numerical columns
for col in ["likes", "comments", "followers"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove missing numerical values
df = df.dropna(subset=["likes", "comments", "followers"])

# Remove invalid values
df = df[
    (df["likes"] >= 0) &
    (df["comments"] >= 0) &
    (df["followers"] > 0)
]

# Remove duplicate post IDs where available
has_id = df["post_id"].notna()
df = pd.concat([
    df[has_id].drop_duplicates(subset=["post_id"]),
    df[~has_id]
])

# Clean captions
df["caption"] = df["caption"].fillna("")

# Convert timestamps
df["datetime"] = pd.to_datetime(
    df["datetime"], errors="coerce", utc=True
)

df.to_csv(output_path, index=False)

print("\nOriginal Posts:", original)
print("Cleaned Posts:", len(df))
print("Removed Posts:", original - len(df))

print("\nMissing Values:")
print(df.isna().sum())

print("\nSaved:", output_path.name)
print("\nPost cleaning completed!")
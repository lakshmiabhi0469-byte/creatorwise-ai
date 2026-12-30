import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = BASE_DIR / "data/raw/skincare_influencers.csv"
output_path = BASE_DIR / "data/processed/skincare_influencers_cleaned.csv"

df = pd.read_csv(input_path)

print("=" * 55)
print("CREATORWISE AI - SKINCARE DATA CLEANING")
print("=" * 55)

print("Original Rows:", len(df))

# Remove duplicate usernames
df = df.drop_duplicates(subset=["username"])

# Convert numerical columns
df["followers"] = pd.to_numeric(
    df["followers"], errors="coerce"
)

df["engagement_rate"] = pd.to_numeric(
    df["engagement_rate"], errors="coerce"
)

# Remove unnecessary spaces
df["username"] = df["username"].str.strip()
df["category"] = df["category"].str.strip()
df["specialization"] = df["specialization"].str.strip()

# Flag unusually high engagement rates
df["review_required"] = df["engagement_rate"] > 20

# Save cleaned dataset
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print("\nCLEANING SUMMARY")
print("-" * 55)
print("Cleaned Rows:", len(df))
print("Total Columns:", len(df.columns))
print("Missing Values:", df.isna().sum().sum())
print("High Engagement Flags:", df["review_required"].sum())
print("\nSaved:", output_path.name)
print("=" * 55)
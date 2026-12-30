import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "raw"
    / "influencer_profiles.xlsx"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("CREATORWISE AI - INFLUENCER DATA CLEANING")
print("=" * 55)

df = pd.read_excel(INPUT_FILE, engine="openpyxl")

print("\nOriginal Rows:", len(df))

# Select relevant columns
columns = [
    "id",
    "followers",
    "following",
    "posts_count",
    "is_business_account",
    "is_professional_account",
    "is_verified",
    "category_name",
    "business_category_name",
    "country_code",
    "avg_engagement",
    "post_hashtags",
    "posts",
    "is_private"
]

df = df[columns].copy()

# Convert numeric columns
numeric_columns = [
    "followers",
    "following",
    "posts_count",
    "avg_engagement"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

# Remove duplicate influencer IDs
before = len(df)
df = df.drop_duplicates(subset=["id"])
print("Duplicate IDs removed:", before - len(df))

# Remove invalid follower counts
before = len(df)
df = df[df["followers"] > 0]
print("Invalid followers removed:", before - len(df))

# Remove invalid following and post counts
df = df[
    (df["following"] >= 0) &
    (df["posts_count"] >= 0)
]

# Save profiles with valid engagement
# Do not invent missing engagement values
model_df = df[
    df["avg_engagement"].notna() &
    (df["avg_engagement"] >= 0)
].copy()

# Fill missing category information
for col in [
    "category_name",
    "business_category_name",
    "country_code"
]:
    model_df[col] = model_df[col].fillna("Unknown")

# Save cleaned dataset
output_file = OUTPUT_DIR / "influencers_cleaned.csv"

model_df.to_csv(output_file, index=False)

print("\nCLEANING RESULTS")
print("-" * 55)

print("Cleaned Rows:", len(model_df))
print("Removed Rows:", 2180 - len(model_df))

print("\nEngagement Statistics:")
print(model_df["avg_engagement"].describe())

print("\nSaved:", output_file.name)

print("\nCleaning completed successfully!")
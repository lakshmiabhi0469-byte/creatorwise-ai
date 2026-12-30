import pandas as pd

print("=" * 55)
print("CREATORWISE AI - FEATURE QUALITY CHECK")
print("=" * 55)

df = pd.read_csv("data/training/train_data.csv")

print("\nTotal Posts:", len(df))

columns = [
    "followers",
    "category",
    "country_code",
    "caption_length",
    "word_count",
    "hashtag_count",
    "mention_count",
    "post_hour_utc",
    "post_day",
    "is_weekend",
    "engagement_rate_pct"
]

print("\nFEATURE QUALITY REPORT")
print("-" * 55)

for col in columns:
    if col in df.columns:
        print(f"\nFeature: {col}")
        print("Missing values:", df[col].isna().sum())
        print("Unique values:", df[col].nunique())
        print("Data type:", df[col].dtype)

        if col in ["post_hour_utc", "post_day", "is_weekend"]:
            print("Value distribution:")
            print(df[col].value_counts(dropna=False).head(10))

print("\nCATEGORY QUALITY")
print("-" * 55)

unknown = (
    df["category"]
    .fillna("Unknown")
    .str.strip()
    .str.lower()
    .eq("unknown")
    .sum()
)

print("Unknown categories:", unknown)
print("Unknown percentage:", round(unknown / len(df) * 100, 2))

print("\nFEATURE QUALITY CHECK COMPLETED!")
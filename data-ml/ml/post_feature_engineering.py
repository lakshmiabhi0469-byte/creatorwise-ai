import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = (
    BASE_DIR / "data" / "processed"
    / "posts_engagement.csv"
)

output_path = (
    BASE_DIR / "data" / "processed"
    / "post_ml_features.csv"
)

df = pd.read_csv(input_path)

print("=" * 55)
print("CREATORWISE AI - POST FEATURE ENGINEERING")
print("=" * 55)

# Prepare captions
caption = df["caption"].fillna("").astype(str)

# Caption features
df["caption_length"] = caption.str.len()
df["word_count"] = caption.str.split().str.len()

df["hashtag_count"] = caption.str.count(r"#\w+")
df["mention_count"] = caption.str.count(r"@\w+")

# Date and time features (UTC)
dt = pd.to_datetime(
    df["datetime"], errors="coerce", utc=True
)

df["post_hour_utc"] = dt.dt.hour
df["post_day"] = dt.dt.dayofweek
df["is_weekend"] = dt.dt.dayofweek.isin([5, 6]).astype(int)

# Flag unusual engagement rates
df["high_engagement_flag"] = (
    df["engagement_rate_pct"] >= 100
).astype(int)

# Select model features and target
features = [
    "influencer_id",
    "post_id",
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
    "engagement_rate_pct",
    "high_engagement_flag"
]

result = df[features].copy()

result.to_csv(output_path, index=False)

print("\nTotal Posts:", len(result))
print("Total Columns:", len(result.columns))

print("\nHigh Engagement Flags:",
      result["high_engagement_flag"].sum())

print("\nFeature Columns:")
print(result.columns.tolist())

print("\nSaved:", output_path.name)
print("\nFeature engineering completed!")
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = BASE_DIR / "data/training/train_data.csv"

df = pd.read_csv(input_path)

target = "engagement_rate_pct"

features = [
    "followers",
    "caption_length",
    "word_count",
    "hashtag_count",
    "mention_count",
    "post_hour_utc",
    "post_day",
    "is_weekend"
]

print("=" * 55)
print("CREATORWISE AI - FEATURE ANALYSIS")
print("=" * 55)

print("\nTotal Training Posts:", len(df))

print("\nFEATURE CORRELATION")
print("-" * 55)

correlations = df[features + [target]].corr(
    method="spearman"
)[target].drop(target)

correlations = correlations.sort_values(
    key=abs, ascending=False
)

print(correlations.to_string())

print("\nENGAGEMENT BY CATEGORY")
print("-" * 55)

category_stats = df.groupby("category")[target].agg(
    ["count", "mean", "median"]
)

category_stats = category_stats.sort_values(
    "count", ascending=False
)

print(category_stats.head(10).to_string())

print("\nENGAGEMENT BY POSTING HOUR (UTC)")
print("-" * 55)

hour_stats = df.groupby("post_hour_utc")[target].agg(
    ["count", "mean", "median"]
)

print(hour_stats.to_string())

print("\nTARGET DISTRIBUTION")
print("-" * 55)

print(
    df[target].quantile(
        [0.50, 0.75, 0.90, 0.95, 0.99]
    ).to_string()
)

print("\nFeature analysis completed!")
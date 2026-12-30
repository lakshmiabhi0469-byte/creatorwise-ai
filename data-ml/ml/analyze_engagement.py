import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = (
    BASE_DIR / "data" / "processed"
    / "posts_engagement.csv"
)

df = pd.read_csv(input_path)

rates = df["engagement_rate_pct"]

print("=" * 55)
print("CREATORWISE AI - ENGAGEMENT ANALYSIS")
print("=" * 55)

print("\nTotal Posts:", len(df))

print("\nENGAGEMENT DISTRIBUTION")
print("-" * 55)

print("0% to below 1%:", ((rates >= 0) & (rates < 1)).sum())
print("1% to below 5%:", ((rates >= 1) & (rates < 5)).sum())
print("5% to below 10%:", ((rates >= 5) & (rates < 10)).sum())
print("10% to below 20%:", ((rates >= 10) & (rates < 20)).sum())
print("20% to below 50%:", ((rates >= 20) & (rates < 50)).sum())
print("50% to below 100%:", ((rates >= 50) & (rates < 100)).sum())
print("100% and above:", (rates >= 100).sum())

print("\nTOP 5 HIGHEST ENGAGEMENT POSTS")
print("-" * 55)

columns = [
    "followers",
    "likes",
    "comments",
    "engagement_rate_pct"
]

print(
    df.nlargest(5, "engagement_rate_pct")[columns]
    .to_string(index=False)
)

print("\nAnalysis completed!")
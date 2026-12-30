import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
input_path = BASE_DIR / "data" / "processed" / "posts_cleaned.csv"
output_path = BASE_DIR / "data" / "processed" / "posts_engagement.csv"

df = pd.read_csv(input_path)

df["total_engagement"] = df["likes"] + df["comments"]
df["engagement_rate_pct"] = (
    df["total_engagement"] / df["followers"] * 100
)

df.to_csv(output_path, index=False)

rates = df["engagement_rate_pct"]

print("=" * 55)
print("CREATORWISE AI - ENGAGEMENT CALCULATION")
print("=" * 55)
print("\nTotal Posts:", len(df))
print(f"Mean Rate: {rates.mean():.2f}%")
print(f"Median Rate: {rates.median():.2f}%")
print(f"Minimum Rate: {rates.min():.2f}%")
print(f"Maximum Rate: {rates.max():.2f}%")
print("\nSaved:", output_path.name)
print("Engagement calculation completed!")
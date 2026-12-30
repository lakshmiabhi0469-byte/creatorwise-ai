import pandas as pd
from pathlib import Path

print("=" * 55)
print("CREATORWISE AI - FEATURE OPTIMIZATION")
print("=" * 55)

input_dir = Path("data/training")
output_dir = Path("data/optimized")
output_dir.mkdir(parents=True, exist_ok=True)

for dataset in ["train", "test"]:

    file_path = input_dir / f"{dataset}_data.csv"

    df = pd.read_csv(file_path)

    print(f"\nProcessing: {dataset.upper()}")
    print("Original rows:", len(df))

    # Standardize category names
    df["category"] = (
        df["category"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace("", "unknown")
    )

    # Standardize country codes
    df["country_code"] = (
        df["country_code"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace("", "UNKNOWN")
    )

    # Remove constant posting-time features
    time_columns = [
        "post_hour_utc",
        "post_day",
        "is_weekend"
    ]

    removed = []

    for col in time_columns:
        if col in df.columns:
            if df[col].nunique(dropna=False) <= 1:
                df = df.drop(columns=[col])
                removed.append(col)

    # Remove target-derived flag to prevent leakage
    if "high_engagement_flag" in df.columns:
        df = df.drop(columns=["high_engagement_flag"])
        removed.append("high_engagement_flag")

    output_file = output_dir / f"{dataset}_optimized.csv"

    df.to_csv(output_file, index=False)

    print("Removed columns:", removed)
    print("Unique categories:", df["category"].nunique())
    print("Unknown categories:",
          df["category"].eq("unknown").sum())
    print("Remaining columns:", len(df.columns))
    print("Saved:", output_file)

print("\nFEATURE OPTIMIZATION COMPLETED!")
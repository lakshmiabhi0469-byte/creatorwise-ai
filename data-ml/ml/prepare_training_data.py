import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = (
    BASE_DIR / "data" / "processed"
    / "post_ml_features.csv"
)

output_dir = BASE_DIR / "data" / "training"
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(input_path)

print("=" * 55)
print("CREATORWISE AI - TRAINING DATA PREPARATION")
print("=" * 55)

# Split by influencer to prevent data leakage
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(df, groups=df["influencer_id"])
)

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

# Save datasets
train_df.to_csv(
    output_dir / "train_data.csv", index=False
)

test_df.to_csv(
    output_dir / "test_data.csv", index=False
)

print("\nTotal Posts:", len(df))
print("Training Posts:", len(train_df))
print("Testing Posts:", len(test_df))

print("\nTraining Influencers:",
      train_df["influencer_id"].nunique())

print("Testing Influencers:",
      test_df["influencer_id"].nunique())

overlap = set(train_df["influencer_id"]) & set(
    test_df["influencer_id"]
)

print("Influencer Overlap:", len(overlap))

print("\nSaved: train_data.csv")
print("Saved: test_data.csv")

print("\nTraining data preparation completed!")
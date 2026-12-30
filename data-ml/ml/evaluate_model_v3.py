import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

train = pd.read_csv(
    BASE_DIR / "data/optimized/train_optimized.csv"
)

test = pd.read_csv(
    BASE_DIR / "data/optimized/test_optimized.csv"
)

model = joblib.load(
    BASE_DIR / "models/engagement_model_v3.joblib"
)

features = [
    "followers",
    "caption_length",
    "word_count",
    "hashtag_count",
    "mention_count",
    "category",
    "country_code"
]

target = "engagement_rate_pct"

X_test = test[features]
y_test = test[target]

print("=" * 55)
print("CREATORWISE AI - MODEL V3 FINAL EVALUATION")
print("=" * 55)

# Verify influencer separation
overlap = set(train["influencer_id"]) & set(
    test["influencer_id"]
)

print("\nTraining Posts:", len(train))
print("Testing Posts:", len(test))
print("Overlapping Influencers:", len(overlap))

if overlap:
    raise ValueError("Influencer overlap detected!")

# Model predictions
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

# Median baseline
baseline = np.full(
    len(y_test),
    train[target].median()
)

baseline_mae = mean_absolute_error(
    y_test, baseline
)

improvement = (
    (baseline_mae - mae) / baseline_mae
) * 100

print("\nFINAL TEST RESULTS")
print("-" * 55)

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

print(f"\nMedian Baseline MAE: {baseline_mae:.2f}")
print(f"Baseline Improvement: {improvement:.2f}%")

print("\nSample Predictions")
print("-" * 55)

for i in range(min(5, len(y_test))):
    print(
        f"Actual: {y_test.iloc[i]:.2f}% | "
        f"Predicted: {predictions[i]:.2f}%"
    )

print("\nFINAL EVALUATION COMPLETED!")
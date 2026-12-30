import pandas as pd
from pathlib import Path
import joblib

from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

train = pd.read_csv(
    BASE_DIR / "data/training/train_data.csv"
)

test = pd.read_csv(
    BASE_DIR / "data/training/test_data.csv"
)

target = "engagement_rate_pct"

features = [
    "followers",
    "caption_length",
    "word_count",
    "hashtag_count",
    "mention_count",
    "post_hour_utc",
    "post_day",
    "is_weekend",
    "category",
    "country_code"
]

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

print("=" * 55)
print("CREATORWISE AI - BASELINE EVALUATION")
print("=" * 55)

# Load existing Random Forest model
model = joblib.load(
    BASE_DIR / "models/engagement_model.joblib"
)

rf_predictions = model.predict(X_test)

# Baseline models
mean_model = DummyRegressor(strategy="mean")
median_model = DummyRegressor(strategy="median")

mean_model.fit(X_train, y_train)
median_model.fit(X_train, y_train)

models = {
    "Random Forest": rf_predictions,
    "Mean Baseline": mean_model.predict(X_test),
    "Median Baseline": median_model.predict(X_test)
}

for name, predictions in models.items():

    mae = mean_absolute_error(y_test, predictions)

    rmse = mean_squared_error(
        y_test, predictions
    ) ** 0.5

    r2 = r2_score(y_test, predictions)

    print("\n" + name)
    print("-" * 35)
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.4f}")

print("\nBaseline evaluation completed!")
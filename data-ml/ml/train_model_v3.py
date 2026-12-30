import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

train_path = BASE_DIR / "data/optimized/train_optimized.csv"

model_dir = BASE_DIR / "models"
model_dir.mkdir(exist_ok=True)

print("=" * 55)
print("CREATORWISE AI - MODEL V3 TRAINING")
print("=" * 55)

df = pd.read_csv(train_path)

numeric_features = [
    "followers",
    "caption_length",
    "word_count",
    "hashtag_count",
    "mention_count"
]

categorical_features = [
    "category",
    "country_code"
]

features = numeric_features + categorical_features

target = "engagement_rate_pct"

# Split by influencer to prevent data leakage
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(
        df,
        groups=df["influencer_id"]
    )
)

train = df.iloc[train_idx]
val = df.iloc[val_idx]

X_train = train[features]
y_train = train[target]

X_val = val[features]
y_val = val[target]

# Data preprocessing
preprocessor = ColumnTransformer([
    (
        "numeric",
        SimpleImputer(strategy="median"),
        numeric_features
    ),
    (
        "categorical",
        Pipeline([
            ("missing", SimpleImputer(
                strategy="constant",
                fill_value="unknown"
            )),
            ("encode", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ]),
        categorical_features
    )
])

# Random Forest Model V3
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    ))
])

# Log transformation for skewed engagement rates
model = TransformedTargetRegressor(
    regressor=pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)

print("\nTraining Model V3...")

model.fit(X_train, y_train)

print("Training completed!")

# Validation predictions
predictions = model.predict(X_val)

mae = mean_absolute_error(y_val, predictions)

rmse = np.sqrt(
    mean_squared_error(y_val, predictions)
)

r2 = r2_score(y_val, predictions)

# Median baseline
baseline = np.full(
    len(y_val),
    y_train.median()
)

baseline_mae = mean_absolute_error(
    y_val, baseline
)

improvement = (
    (baseline_mae - mae) / baseline_mae
) * 100

print("\nMODEL V3 VALIDATION")
print("-" * 55)

print("Training Posts:", len(train))
print("Validation Posts:", len(val))

print(f"\nMAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

print(f"\nMedian Baseline MAE: {baseline_mae:.2f}")
print(f"Baseline Improvement: {improvement:.2f}%")

# Refit on all training data after validation
print("\nRefitting on complete training dataset...")

model.fit(df[features], df[target])

model_path = model_dir / "engagement_model_v3.joblib"

joblib.dump(model, model_path)

print("\nModel saved:", model_path.name)
print("Model V3 training completed!")
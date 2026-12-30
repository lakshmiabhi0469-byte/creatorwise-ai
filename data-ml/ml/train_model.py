import pandas as pd
from pathlib import Path
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

train_path = BASE_DIR / "data" / "training" / "train_data.csv"
test_path = BASE_DIR / "data" / "training" / "test_data.csv"

model_dir = BASE_DIR / "models"
model_dir.mkdir(exist_ok=True)

print("=" * 55)
print("CREATORWISE AI - RANDOM FOREST TRAINING")
print("=" * 55)

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

numeric_features = [
    "followers",
    "caption_length",
    "word_count",
    "hashtag_count",
    "mention_count",
    "post_hour_utc",
    "post_day",
    "is_weekend"
]

categorical_features = [
    "category",
    "country_code"
]

features = numeric_features + categorical_features
target = "engagement_rate_pct"

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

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
                fill_value="Unknown"
            )),
            ("encode", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ]),
        categorical_features
    )
])

model = Pipeline([
    ("preprocessing", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(
    y_test, predictions
) ** 0.5

r2 = r2_score(y_test, predictions)

print("\nMODEL EVALUATION")
print("-" * 55)

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

model_path = model_dir / "engagement_model.joblib"

joblib.dump(model, model_path)

print("\nModel saved:", model_path.name)
print("ML training completed successfully!")
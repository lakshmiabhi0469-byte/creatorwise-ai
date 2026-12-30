import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

model_path = BASE_DIR / "models/engagement_model_v3.joblib"

model = joblib.load(model_path)

sample = pd.DataFrame([{
    "followers": 50000,
    "caption_length": 150,
    "word_count": 25,
    "hashtag_count": 5,
    "mention_count": 2,
    "category": "Skincare",
    "country_code": "IN"
}])

prediction = model.predict(sample)

print("=" * 50)
print("CREATORWISE AI - ML PREDICTION")
print("=" * 50)

print("Followers:", sample.iloc[0]["followers"])
print("Predicted Engagement:", round(prediction[0], 2))
import pandas as pd
import json
import ast
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

file_path = (
    BASE_DIR / "data" / "processed"
    / "influencers_cleaned.csv"
)

df = pd.read_csv(file_path)

print("=" * 55)
print("CREATORWISE AI - POST DATA INSPECTION")
print("=" * 55)

print("\nTotal Influencer Profiles:", len(df))

for value in df["posts"].dropna():
    try:
        posts = json.loads(value)
    except (ValueError, TypeError):
        try:
            posts = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            continue

    if isinstance(posts, list) and len(posts) > 0:
        print("\nPost Type:", type(posts[0]))

        if isinstance(posts[0], dict):
            print("\nPOST FIELD NAMES:")

            for i, key in enumerate(posts[0], 1):
                print(f"{i}. {key}")

        print("\nPosts in First Profile:", len(posts))
        break

print("\nPost inspection completed!")
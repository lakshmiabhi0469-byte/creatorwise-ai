import pandas as pd
import json
import ast
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = (
    BASE_DIR / "data" / "processed"
    / "influencers_cleaned.csv"
)

output_path = (
    BASE_DIR / "data" / "processed"
    / "posts_extracted.csv"
)

df = pd.read_csv(input_path)

records = []
skipped = 0

print("=" * 55)
print("CREATORWISE AI - POST EXTRACTION")
print("=" * 55)

for _, row in df.iterrows():

    try:
        posts = json.loads(row["posts"])
    except (ValueError, TypeError):
        try:
            posts = ast.literal_eval(row["posts"])
        except (ValueError, SyntaxError, TypeError):
            skipped += 1
            continue

    if not isinstance(posts, list):
        continue

    for post in posts:

        if not isinstance(post, dict):
            continue

        records.append({
            "influencer_id": row["id"],
            "followers": row["followers"],
            "category": row["category_name"],
            "country_code": row["country_code"],
            "post_id": post.get("id"),
            "caption": post.get("caption"),
            "likes": post.get("likes"),
            "comments": post.get("comments"),
            "datetime": post.get("datetime")
        })

posts_df = pd.DataFrame(records)

posts_df.to_csv(output_path, index=False)

print("\nTotal Profiles:", len(df))
print("Total Posts Extracted:", len(posts_df))
print("Unparsed Profiles:", skipped)

print("\nExtracted Columns:")
print(posts_df.columns.tolist())

print("\nSaved:", output_path.name)
print("\nPost extraction completed!")
from pathlib import Path
import csv
import math

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "reports" / "keywords"
OUTPUT_DIR = BASE_DIR / "data" / "features"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("CREATORWISE AI - FEATURE ENGINEERING")
print("=" * 55)

for file in sorted(INPUT_DIR.glob("*_keywords.csv")):

    with file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        continue

    total_frequency = sum(int(r["Frequency"]) for r in rows)

    category = file.name.split("_")[0]
    features = []

    for row in rows:

        keyword = row["Keyword"]
        frequency = int(row["Frequency"])
        avg_likes = float(row["Average_Likes"])

        frequency_share = frequency / total_frequency

        score = math.log1p(frequency) * math.log1p(avg_likes)

        features.append([
            category,
            keyword,
            frequency,
            round(frequency_share, 8),
            avg_likes,
            round(score, 4)
        ])

    features.sort(key=lambda x: (-x[5], x[1]))

    output_file = OUTPUT_DIR / f"{category}_features.csv"

    with output_file.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Category",
            "Keyword",
            "Frequency",
            "Frequency_Share",
            "Average_Likes",
            "Keyword_Score"
        ])

        writer.writerows(features)

    print(f"\nCategory: {category}")
    print(f"Features generated: {len(features)}")
    print("Top 5 ranked keywords:")

    for rank, item in enumerate(features[:5], 1):
        print(
            f"{rank}. {item[1]} | "
            f"Score: {item[5]}"
        )

    print(f"Saved: {output_file.name}")

print("\nFeature engineering completed.")